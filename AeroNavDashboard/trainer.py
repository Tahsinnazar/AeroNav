"""Training / watching in a separate process, so the dashboard never freezes."""

import json
import multiprocessing as mp
import os
import queue
import shutil
import time
import traceback
from datetime import datetime
from functools import partial
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def make_solo(layout, curriculum, level, seed, adapt, slot):
    from engine import Solo

    return Solo(layout, curriculum, level, seed, adapt, slot)


def fly(cfg, commands, out, policy, runs):
    """Watch or search for a route. Learning is off; one process runs all drones."""
    import csv

    import numpy as np
    from stable_baselines3 import PPO

    from engine import Arena
    from route import Navigator, length, signature

    model = PPO.load(policy, device="cpu")
    layout, n, search = cfg["layout"], cfg["drones"], cfg["mode"] == "search"
    saved = runs / "route.json"
    route = None
    if not search and cfg["use_route"]:
        if saved.exists():
            data = json.loads(saved.read_text())
            route = data["route"] if data["map"] == signature(layout) else None
        out.put(("log", "Following the saved route." if route else
                 "No saved route for this map: flying straight to the goal."))
    mode = "search" if search else "route" if route else "direct"
    nav = Navigator(layout, n, mode, cfg["share"], route, seed=cfg.get("seed", 0))
    if cfg["world"] == "shared":
        arenas = [Arena(layout, n, curriculum=False, slot=(0, n))]
    else:
        arenas = [Arena(layout, 1, curriculum=False, seed=i, slot=(i, n)) for i in range(n)]
    observations = []
    for k, arena in enumerate(arenas):
        arena.guide, arena.first = nav, k if len(arenas) > 1 else 0
        observations.append(arena.reset())
    if search:
        out.put(("log", f"Searching for a route. Sharing is {'ON' if cfg['share'] else 'OFF'}."))
        out.put(("route", None))
    elif route:
        out.put(("route", route))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = runs / f"{stamp}-{mode}-share{int(cfg['share'])}.csv"
    with log.open("w", newline="") as f:
        csv.writer(f).writerow(["steps", "drone", "result", "best_route_m"])
    state = dict(paused=False, stop=False, realtime=cfg["realtime"])
    parent = mp.parent_process()
    steps, goals, attempts, first = 0, 0, 0, None
    scores, found = [0.0] * n, set()
    sent, mark, mark_steps, sps = 0.0, time.monotonic(), 0, 0.0
    while not state["stop"] and (not search or steps < cfg["steps"]):
        tick = time.monotonic()
        while True:
            try:
                cmd, value = commands.get_nowait()
            except queue.Empty:
                break
            if cmd == "layout":
                layout = value
                nav.set_layout(value)
                if nav.mode == "route":
                    nav.mode = "direct"
                for a in arenas:
                    a.set_layout(value)
                observations = [a.reset() for a in arenas]
                found.clear()
                saved.unlink(missing_ok=True)
                out.put(("route", None))
                out.put(("log", "Map changed: the old route was cleared."))
            else:
                state[cmd] = value
        if parent is not None and not parent.is_alive():
            break
        if state["paused"]:
            time.sleep(0.05)
            continue
        infos = []
        for k, arena in enumerate(arenas):
            actions, _ = model.predict(observations[k], deterministic=not search)
            observations[k], rewards, dones, got = arena.step(actions)
            for j, info in enumerate(got):
                i = len(infos)
                infos.append(info)
                steps += 1
                scores[i] += float(rewards[j])
                if not dones[j]:
                    continue
                attempts += 1
                if info["is_success"]:
                    goals += 1
                    found.add(i)
                    first = first or steps
                    if info["better"]:
                        best = nav.best_route()
                        data = dict(map=signature(layout), route=[p.tolist() for p in best])
                        if search:
                            saved.write_text(json.dumps(data))
                        out.put(("route", data["route"]))
                        out.put(("log", f"Drone {i + 1} found a route: {length(best):.0f} m"))
                best = nav.best_route()
                size = round(length(best), 1) if best else ""
                out.put(("episode", dict(drone=i, reason=info["reason"], score=scores[i],
                                         level=info["level"], steps=steps)))
                print(f"Step {steps} | drone {i + 1} | {info['reason']:<9} | goals {goals}/{attempts} | "
                      f"first goal at step {first or '-'} | drones with a goal {len(found)}/{n} | "
                      f"best route {size or '-'} m", flush=True)
                with log.open("a", newline="") as f:
                    csv.writer(f).writerow([steps, i + 1, info["reason"], size])
                scores[i] = 0.0
        now = time.monotonic()
        if now - mark > 1:
            sps, mark, mark_steps = (steps - mark_steps) / (now - mark), now, steps
        if now - sent > 0.08:
            sent = now
            drones = [{k: x[k] for k in ("pos", "quat", "target", "distance")} for x in infos]
            goal_distance = float(np.linalg.norm(np.subtract(layout["goal"], layout["start"])))
            out.put(("frame", dict(drones=drones, steps=steps, updates=0, sps=sps, level=goal_distance)))
        if state["realtime"]:
            time.sleep(max(0.0, 0.125 - (time.monotonic() - tick)))
    out.put(("log", f"Result: {goals}/{attempts} goals, first goal at step {first or 'none'}, "
                    f"{len(found)}/{n} drones reached it."))
    for arena in arenas:
        arena.close()


def work(cfg, commands, out):
    venv = None
    try:
        import csv

        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv

        from engine import Shared

        torch.set_num_threads(1)
        runs = Path(cfg["runs"])
        runs.mkdir(parents=True, exist_ok=True)
        policy = runs / "native_ppo.zip"
        watch = cfg["mode"] in ("watch", "search")
        n = cfg["drones"]
        curriculum = cfg["curriculum"]
        progress = runs / "curriculum.json"
        level = 3.0
        if progress.exists() and not cfg["fresh"]:
            level = max(2.5, float(json.loads(progress.read_text())["level"]))
        levels = [level] * n
        if watch and not policy.exists():
            raise RuntimeError("No saved model yet. Train first.")
        if watch:
            fly(cfg, commands, out, policy, runs)
            return
        out.put(("log", f"Starting {n} drone(s), {cfg['world']} world..."))
        if cfg["world"] == "shared":
            venv = Shared(cfg["layout"], n, curriculum, level, adapt=not watch)
        else:
            venv = SubprocVecEnv([partial(make_solo, cfg["layout"], curriculum, level, 42 + i, not watch, (i, n))
                                  for i in range(n)])

        state = dict(paused=False, stop=False, realtime=cfg["realtime"])
        parent = mp.parent_process()

        def listen():
            while True:
                try:
                    cmd, value = commands.get_nowait()
                except queue.Empty:
                    break
                if cmd == "layout":
                    venv.env_method("set_layout", value)
                    out.put(("log", "Map change sent to the drones."))
                else:
                    state[cmd] = value
            if parent is not None and not parent.is_alive():
                state["stop"] = True

        def wait_if_paused():
            listen()
            while state["paused"] and not state["stop"]:
                time.sleep(0.05)
                listen()

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log = runs / f"{stamp}-dashboard-{cfg['mode']}.csv"
        with log.open("w", newline="") as f:
            csv.writer(f).writerow(["steps", "drone", "result", "reward", "distance_m"])
        scores = [0.0] * n
        tally = dict(goals=0, attempts=0)
        clock = dict(sent=0.0, mark=time.monotonic(), steps=0, sps=0.0, tick=time.monotonic())

        def publish(steps, updates, rewards, dones, infos):
            for i in range(n):
                scores[i] += float(rewards[i])
                levels[i] = infos[i]["learned"]
                if dones[i]:
                    info = infos[i]
                    if info["reason"] != "map changed":
                        out.put(("episode", dict(drone=i, reason=info["reason"], score=scores[i],
                                                 level=info["level"], steps=steps)))
                        tally["attempts"] += 1
                        tally["goals"] += int(info["is_success"])
                        print(f"Step {steps} | updates {updates} | drone {i + 1} | {info['reason']:<9} | "
                              f"{info['distance']:.2f} m left | target {info['level']:.1f} m | "
                              f"reward {scores[i]:.1f} | goals {tally['goals']}/{tally['attempts']}", flush=True)
                        with log.open("a", newline="") as f:
                            csv.writer(f).writerow([steps, i + 1, info["reason"], round(scores[i], 2),
                                                    round(info["distance"], 2)])
                    scores[i] = 0.0
            now = time.monotonic()
            if now - clock["mark"] > 1:
                clock["sps"] = (steps - clock["steps"]) / (now - clock["mark"])
                clock["mark"], clock["steps"] = now, steps
            if now - clock["sent"] > 0.08:
                clock["sent"] = now
                drones = [{k: x[k] for k in ("pos", "quat", "target", "distance")} for x in infos]
                out.put(("frame", dict(drones=drones, steps=steps, updates=updates,
                                       sps=clock["sps"], level=max(x["level"] for x in infos))))
            if state["realtime"]:
                time.sleep(max(0.0, 0.125 - (time.monotonic() - clock["tick"])))
            clock["tick"] = time.monotonic()

        n_steps = max(64, 1024 // n)
        if policy.exists() and not cfg["fresh"]:
            model = PPO.load(policy, env=venv, device="cpu", n_steps=n_steps, batch_size=64,
                             gamma=cfg["gamma"])
            out.put(("log", f"Resuming saved model at step {model.num_timesteps}."))
        else:
            model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=64, n_epochs=10, gamma=cfg["gamma"],
                        device="cpu", seed=42, policy_kwargs={"net_arch": [128, 128]})
            out.put(("log", "Training a new model."))
        backed_up = False

        def save():
            nonlocal backed_up
            if policy.exists() and not backed_up:
                copy = runs / f"{stamp}-backup.zip"
                shutil.copy2(policy, copy)
                out.put(("log", f"Old model backed up as {copy.name}"))
            backed_up = True
            tmp = runs / "writing.zip"
            model.save(tmp)
            os.replace(tmp, policy)
            if curriculum:
                progress.write_text(json.dumps(dict(level=sorted(levels)[len(levels) // 2])))
            out.put(("saved", model.num_timesteps))
            print(f"Saved {policy} at step {model.num_timesteps}", flush=True)

        class Live(BaseCallback):
            last_save = 0

            def _on_training_start(self):
                self.last_save = self.num_timesteps

            def _on_step(self):
                wait_if_paused()
                publish(self.num_timesteps, self.model._n_updates // self.model.n_epochs,
                        self.locals["rewards"], self.locals["dones"], self.locals["infos"])
                if self.num_timesteps - self.last_save >= 5000:
                    self.last_save = self.num_timesteps
                    save()
                return not state["stop"]

        model.learn(cfg["steps"], callback=Live(), reset_num_timesteps=False)
        save()
    except Exception:
        out.put(("error", traceback.format_exc()))
    finally:
        if venv is not None:
            try:
                venv.close()
            except Exception:
                pass
        out.put(("done", None))
