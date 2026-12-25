"""Native controls for the original AeroNav Course, using its own Aviary."""

import argparse, csv, json, math, os, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pybullet as p

root = Path(__file__).resolve().parent
saved = root / "native_world.json"
runs = root / "runs"
kinds = {
    "Building": [6, 6, 9],
    "Tree": [3, 3, 5],
    "Wall": [0.5, 6, 4],
    "Crate": [2, 2, 2],
}


def preset(level):
    # Keep the first attempts short. The outer city is the same in all lessons.
    items = []
    for sign in [-1, 1]:
        for i in range(-4, 5):
            items.extend(
                [
                    ["Building", i * 12, sign * 30, 6, 8, 8 + (i * 7) % 12],
                    ["Tree", i * 12 + 4, sign * 21, 4, 4, 7],
                ]
            )
        for y in [-12, 0, 12]:
            items.append(["Building", sign * 42, y, 8, 7, 13])
    if level == "city":
        items.extend(
            [
                ["Wall", 0, 0, 0.5, 5, 5],
                ["Tree", -4, 4, 3, 3, 5],
                ["Tree", 4, -4, 3, 3, 5],
                ["Building", 7, 9, 6, 7, 10],
                ["Building", -7, -9, 6, 7, 10],
            ]
        )
    d = {"easy": 1.25, "open": 5, "city": 9}[level]
    return dict(width=120, depth=100, start=[-d, 0, 2], goal=[d, 0, 2], objects=items)


def validate(layout):
    w, h = layout["width"], layout["depth"]
    if not (40 <= w <= 500 and 40 <= h <= 500):
        raise ValueError("Width and depth must be 40 to 500 m")
    pts = layout["start"], layout["goal"]
    for x, y, z in pts:
        if not (abs(x) <= w / 2 - 0.5 and abs(y) <= h / 2 - 0.5 and 1 <= z <= 24):
            raise ValueError("Start/goal outside course")
    if math.dist(*pts) < 1.25:
        raise ValueError("Separate start and goal")
    if len(layout["objects"]) > 200:
        raise ValueError("200 obstacles maximum")
    for k, x, y, a, b, c in layout["objects"]:
        if (
            k not in kinds
            or not all(0.3 <= u <= 50 for u in (a, b, c))
            or (k == "Tree" and a != b)
        ):
            raise ValueError("Invalid object type or dimensions")
        if abs(x) + a / 2 > w / 2 or abs(y) + b / 2 > h / 2:
            raise ValueError("Obstacle outside course")
        for u, v, z in pts:
            if abs(u - x) < a / 2 + 0.5 and abs(v - y) < b / 2 + 0.5 and z <= c + 0.5:
                raise ValueError("Clear the start and goal")


def extend(Course):
    class Flight(Course):
        def __init__(self, layout, gui):
            super().__init__(gui=gui, randomize=False)
            self.layout = layout
            self.camera = 1
            self.free = None
            self.frames = 0
            self.labels = {}
            self.configure()

        def configure(self):
            d = self.layout
            self.launch = np.array(d["start"], float)
            self.goal = np.array(d["goal"], float)
            self.bounds = (d["width"] / 2, d["depth"] / 2, 25)
            self.limit = max(
                160, math.ceil(18 * np.linalg.norm(self.goal - self.launch))
            )
            if self.world is not None:
                self.world.start_pos = self.launch[None, :].copy()

        def scene(self):
            w = self.world
            # Keep GUI connected but pace it ourselves, including fast mode.
            w.render = False
            self.labels = {}
            self.frames = 0
            w.changeVisualShape(w.planeId, -1, rgbaColor=[0.54, 0.65, 0.6, 1])
            a, b, _ = self.bounds
            if max(a, b) > 95:
                self.box([0, 0, -0.11], [2 * a, 2 * b, 0.2], [0.45, 0.58, 0.48])
            for k, x, y, l, d, h in self.layout["objects"]:
                if k == "Tree":
                    r = min(l / 2, h * 0.42)
                    self.body(
                        [x, y, (h - r) / 2],
                        [0.36, 0.19, 0.09],
                        shapeType=p.GEOM_CYLINDER,
                        radius=r * 0.19,
                        height=h - r,
                    )
                    self.body(
                        [x, y, h - r],
                        [0.14, 0.53, 0.28],
                        shapeType=p.GEOM_SPHERE,
                        radius=r,
                    )
                else:
                    self.box(
                        [x, y, h / 2],
                        [l, d, h],
                        {
                            "Building": [0.22, 0.38, 0.53],
                            "Wall": [0.89, 0.35, 0.16],
                            "Crate": [0.94, 0.63, 0.18],
                        }[k],
                    )
                    if self.gui and k == "Building":
                        self.box([x, y, h], [l, d, 0.04], [0.74, 0.83, 0.89], False)
                        for z in np.arange(1, h - 0.4, 3):
                            for side in [-1, 1]:
                                self.box(
                                    [x, y + side * d / 2, z],
                                    [l * 0.85, 0.02, 0.58],
                                    [0.52, 0.78, 0.9],
                                    False,
                                )
            if self.gui:
                for pt, col, name in [
                    (self.launch, [0.12, 0.42, 1], "START"),
                    (self.goal, [0.01, 0.95, 0.34], "GOAL"),
                ]:
                    self.body(
                        [*pt[:2], 0.02],
                        col,
                        False,
                        shapeType=p.GEOM_CYLINDER,
                        radius=0.65,
                        height=0.04,
                    )
                    w.addUserDebugText(
                        name, [*pt[:2], 0.2], textColorRGB=col, textSize=1.3
                    )
                self.body(
                    self.goal,
                    [0.02, 1, 0.24],
                    False,
                    shapeType=p.GEOM_SPHERE,
                    radius=0.32,
                )
                w.addUserDebugLine([*self.goal[:2], 0], self.goal, [0.03, 0.8, 0.21], 2)
                for i in [-1, 1]:
                    w.addUserDebugLine(
                        [-a, i * b, 0.03], [a, i * b, 0.03], [1, 0.55, 0.1], 3
                    )
                    w.addUserDebugLine(
                        [i * a, -b, 0.03], [i * a, b, 0.03], [1, 0.55, 0.1], 3
                    )
            if self.gui:
                w.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)
                # Visibility marker for the 9 cm quad. Collision model is unchanged.
                parts = [([0, 0, 0], [0.115, 0.068, 0.043], [1, 0.35, 0.03, 1], 0)]
                for side in [-1, 1]:
                    parts.append(
                        (
                            [0, 0, 0.002],
                            [0.209, 0.014, 0.014],
                            [0.05, 0.09, 0.17, 1],
                            side * 0.7854,
                        )
                    )
                    for edge in [-1, 1]:
                        parts.append(
                            (
                                [edge * 0.14, side * 0.14, 0.025],
                                [0.09, 0.065, 0.012],
                                [0.04, 0.09, 0.14, 1],
                                0,
                            )
                        )
                        parts.append(
                            (
                                [edge * 0.14, side * 0.14, 0.045],
                                [0.032, 0.032, 0.016],
                                [0.04, 0.9, 0.9, 1] if edge < 0 else [1, 0.2, 0.03, 1],
                                0,
                            )
                        )
                shape = w.createVisualShapeArray(
                    shapeTypes=[p.GEOM_BOX] * len(parts),
                    halfExtents=[a[1] for a in parts],
                    rgbaColors=[a[2] for a in parts],
                    visualFramePositions=[a[0] for a in parts],
                    visualFrameOrientations=[
                        p.getQuaternionFromEuler([0, 0, a[3]]) for a in parts
                    ],
                )
                self.marker = w.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=shape,
                    basePosition=self.launch,
                )
            w.register_all_new_bodies()

        def step(self, action):
            result = super().step(action)
            if self.gui:
                self.world.resetBasePositionAndOrientation(
                    self.marker, *self.world.getBasePositionAndOrientation(self.drone)
                )
            return result

        def reset(self, **kw):
            self.configure()
            res = super().reset(**kw)
            if self.gui:
                self.look()
            return res

        def look(self):
            w = self.world
            v = self.pos
            yaw = -90 + math.degrees(
                w.getEulerFromQuaternion(
                    w.getBasePositionAndOrientation(self.drone)[1]
                )[2]
            )
            if self.camera == 1:
                w.resetDebugVisualizerCamera(3.3, yaw + 22, -19, v)
            elif self.camera == 2:
                q = w.getBasePositionAndOrientation(self.drone)[1]
                axis = np.array(w.getMatrixFromQuaternion(q)).reshape(3, 3)[:, 0]
                w.resetDebugVisualizerCamera(
                    0.15,
                    yaw,
                    math.degrees(math.asin(np.clip(axis[2], -1, 1))),
                    v + 0.45 * axis,
                )
            elif self.camera == 3:
                w.resetDebugVisualizerCamera(14, 0, -89.9, v)
            elif self.camera == 4:
                w.resetDebugVisualizerCamera(
                    max(self.bounds[:2]) * 1.85, 0, -89.9, [0, 0, 0]
                )
            elif self.free:
                w.resetDebugVisualizerCamera(*self.free)

        def project(self):
            c = self.world.getDebugVisualizerCamera()
            mat = lambda a: np.array(a).reshape((4, 4), order="F")
            inv = np.linalg.inv(mat(c[3]) @ mat(c[2]))

            def pos(x, y, z=0):
                pt = inv @ [x, y, z, 1]
                return pt[:3] / pt[3]

            return c, pos

        def hud(self, lines, history=()):
            c, pt = self.project()
            # Camera-facing debug labels stay in the native simulation window.
            for i, line in enumerate(lines):
                key = "line" + str(i)
                self.labels[key] = self.world.addUserDebugText(
                    line,
                    pt(-0.94, 0.77 - 0.095 * i, 0.95),
                    textColorRGB=[0.02, 0.08, 0.17],
                    textSize=1.2,
                    replaceItemUniqueId=self.labels.get(key, -1),
                )
            if len(history) > 1:
                vals = history[-21:]
                lo, hi = min(vals), max(vals)

                def vertex(i):
                    return pt(
                        -0.9 + i * 0.027,
                        -0.89 + 0.16 * (vals[i] - lo) / max(1, hi - lo),
                        0.95,
                    )

                for i in range(len(vals) - 1):
                    self.labels[i] = self.world.addUserDebugLine(
                        vertex(i),
                        vertex(i + 1),
                        [0.05, 0.3, 1],
                        3,
                        replaceItemUniqueId=self.labels.get(i, -1),
                    )

    return Flight


def hit(keys, k):
    return bool(keys.get(ord(k), 0) & p.KEY_WAS_TRIGGERED)


def edit(e):
    d = e.layout
    e.camera = 4
    e.reset()
    w = e.world
    print("Editor ready", flush=True)
    selected = 0
    tool = "Move"
    dragging = False
    message = "Select a tool, then click the ground"

    def refs():
        return [d["start"], d["goal"], *d["objects"]]

    def data():
        row = refs()[selected]
        off = int(selected >= 2)
        return row, off

    def rebuild():
        e.reset()

    while w.isConnected():
        keys = w.getKeyboardEvents()
        if hit(keys, "q"):
            return None
        if hit(keys, "4"):
            e.look()
        for k, kind in zip("mbtwc", ["Move", *kinds]):
            if hit(keys, k):
                tool = kind
        if hit(keys, "s") or hit(keys, "r"):
            try:
                validate(d)
            except ValueError as ex:
                message = str(ex)
            else:
                tmp = saved.with_suffix(".tmp")
                tmp.write_text(json.dumps(d, indent=2))
                tmp.replace(saved)
                message = "Saved native_world.json"
                if hit(keys, "r"):
                    return "train"
        if hit(keys, "x") and selected >= 2:
            d["objects"].pop(selected - 2)
            selected = 0
            rebuild()
        if hit(keys, "o") and selected >= 2:
            row, _ = data()
            row[3], row[4] = row[4], row[3]
            rebuild()
        for k, delta in [("i", 1), ("k", -1)]:
            if hit(keys, k):
                row, j = data()
                row[-1] = np.clip(row[-1] + delta * 0.5, 1, 24).item()
                rebuild()
        for k, delta in [("u", 1), ("j", -1)]:
            if hit(keys, k) and selected >= 2:
                row, _ = data()
                row[3] = max(0.3, min(50, row[3] + delta * 0.5))
                if row[0] == "Tree":
                    row[4] = row[3]
                rebuild()
        for ev, mx, my, button, flags in w.getMouseEvents():
            if ev == 2 and button == 0 and flags & p.KEY_WAS_RELEASED:
                if dragging:
                    rebuild()
                dragging = False
                continue
            down = ev == 2 and button == 0 and flags & p.KEY_WAS_TRIGGERED
            if not (down or (dragging and ev == 1)):
                continue
            c, pt = e.project()
            nx, ny = 2 * mx / c[0] - 1, 1 - 2 * my / c[1]
            a, b = pt(nx, ny), pt(nx, ny, 0.9)
            if abs(b[2] - a[2]) < 1e-8:
                continue
            x, y = (a - a[2] * (b - a) / (b[2] - a[2]))[:2].round(1).tolist()
            if down:
                if tool != "Move":
                    if len(d["objects"]) >= 200:
                        continue
                    d["objects"].append([tool, x, y, *kinds[tool]])
                    selected = len(refs()) - 1
                    tool = "Move"
                    rebuild()
                else:

                    def dist(i):
                        v = refs()[i]
                        j = int(i >= 2)
                        return math.hypot(v[j] - x, v[j + 1] - y)

                    selected = min(range(len(refs())), key=dist)
                dragging = True
            elif dragging:
                row, j = data()
                row[j : j + 2] = [x, y]
        row, j = data()
        pos = [row[j], row[j + 1], row[-1] + 0.6]
        name = row[0] if j else ["START", "GOAL"][selected]
        e.labels["sel"] = w.addUserDebugText(
            " + " + name,
            pos,
            textColorRGB=[1, 0.1, 0.06],
            textSize=1.4,
            replaceItemUniqueId=e.labels.get("sel", -1),
        )
        e.hud(
            [
                "EDIT | " + tool + " | B building  T tree  W wall  C crate  M move",
                "Drag then release | X delete  O rotate  I/K height  U/J width",
                "S save  R train  Q quit | " + name + " " + str(row[j:]),
                message,
            ]
        )
        time.sleep(0.025)
    return None


def run(Course, argv):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["train", "resume", "watch", "manual", "edit"],
        default="train",
    )
    ap.add_argument("--map", choices=["easy", "open", "city", "saved"], default="easy")
    ap.add_argument(
        "--world", type=Path, help="Load a Studio world.json or native_world.json"
    )
    ap.add_argument("--size", type=float, nargs=2)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument(
        "--original",
        action="store_true",
        help="Read original runs/navigation.zip for resume or watch",
    )
    args = ap.parse_args(argv)
    if args.steps < 1 or (args.headless and args.mode in ("edit", "manual")):
        ap.error("Invalid mode or steps")
    if args.original and args.mode not in ("resume", "watch"):
        ap.error("--original requires resume or watch")
    path = args.world or (saved if args.map == "saved" else None)
    layout = (
        json.loads(path.read_text(encoding="utf-8-sig")) if path else preset(args.map)
    )
    if args.size:
        layout["width"], layout["depth"] = args.size
    validate(layout)
    runs.mkdir(exist_ok=True)
    policy = runs / "native_ppo.zip"
    source = runs / "navigation.zip" if args.original else policy
    if args.mode in ("resume", "watch") and not source.exists():
        ap.error(f"Missing {source}. Train first.")
    print(
        "Loading original PyFlyt Course. First launch can take time for compilation.",
        flush=True,
    )
    if args.mode != "manual":
        import torch

        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
    e = extend(Course)(layout, not args.headless)
    try:
        mode = args.mode
        if mode == "edit":
            mode = edit(e)
            if not mode:
                return
            e.camera = 1
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        log = runs / (stamp + "-" + mode + ".csv")
        log.write_text("steps,result,reward,distance_m\n")
        log.with_suffix(".json").write_text(json.dumps(layout))
        fast = args.fast or args.headless
        count = wins = crashes = 0
        score = 0.0
        hist = []
        last = "none"
        updates = 0
        paused = False

        def screen(n):
            nonlocal paused, fast
            if not e.gui:
                return True
            w = e.world
            while w.isConnected():
                keys = w.getKeyboardEvents()
                if mode == "manual":
                    for key, flags in keys.items():
                        if flags & p.KEY_WAS_RELEASED:
                            held.discard(key)
                        elif flags & p.KEY_IS_DOWN:
                            held.add(key)
                if hit(keys, "q"):
                    return False
                if hit(keys, "p"):
                    paused = not paused
                    print("Paused" if paused else "Continuing", flush=True)
                if hit(keys, "f"):
                    fast = not fast
                for i in range(1, 6):
                    if hit(keys, str(i)):
                        e.camera = i
                        print("Camera", i, flush=True)
                        e.free = None
                        e.look()
                if e.camera in [1, 2, 3]:
                    e.look()
                else:
                    e.free = (
                        w.getDebugVisualizerCamera()[10],
                        *w.getDebugVisualizerCamera()[8:10],
                        w.getDebugVisualizerCamera()[11],
                    )
                label = "PAUSED" if paused else ("FAST" if fast else "LIVE")
                e.hud(
                    [
                        f"{mode.upper()} {label}   Step {n}   PPO updates {updates}   Episode {count + 1}",
                        f"Goals {wins}/{count}   Hits {crashes}   Score {score:.1f}   Goal {e.distance:.1f} m",
                        f"Last: {last}   1 chase  2 nose  3 top  4 map  5 orbit",
                        "P pause   F speed   Q stop"
                        + ("   WASD move  E/Z up/down" if mode == "manual" else ""),
                    ],
                    hist,
                )
                if not paused:
                    return True
                time.sleep(0.04)
            return False

        def tick(n, r, done, info, t0):
            nonlocal score, count, wins, crashes, last
            score += float(r)
            if done:
                last = info["reason"]
                count += 1
                wins += int(info["is_success"])
                crashes += int(last == "collision")
                hist.append(score)
                with log.open("a", newline="") as f:
                    csv.writer(f).writerow(
                        [n, last, round(score, 3), round(info["distance"], 3)]
                    )
            if n == 1 or n % 25 == 0 or done:
                print(
                    f"Step {n} | updates {updates} | {info['reason']} | {info['distance']:.2f} m | score {score:.2f} | goals {wins}/{count}",
                    flush=True,
                )
            if done:
                score = 0.0
            ok = screen(n)
            if not fast:
                time.sleep(max(0, 0.125 - (time.monotonic() - t0)))
            return ok

        if mode in ["watch", "manual"]:
            if mode == "watch":
                model = PPO.load(source, device="cpu")
            n = 0
            while mode == "manual" or count < 5:
                obs, _ = e.reset(seed=42 + count)
                held = set()
                while True:
                    start = time.monotonic()
                    if mode == "watch":
                        action = model.predict(obs, deterministic=True)[0]
                    else:
                        # The same keyboard sample drives movement and view controls.
                        def axis(a, b):
                            return int(ord(a) in held) - int(ord(b) in held)

                        action = np.array(
                            [axis("w", "s"), axis("a", "d"), axis("e", "z")], float
                        )
                    obs, r, end, tr, info = e.step(action)
                    n += 1
                    if not tick(n, r, end or tr, info, start):
                        return
                    if end or tr:
                        break
            return
        old = True
        if mode == "resume":
            model = PPO.load(source, env=e, device="cpu")
        else:
            model = PPO(
                "MlpPolicy",
                e,
                n_steps=256,
                batch_size=64,
                n_epochs=10,
                device="cpu",
                seed=42,
                policy_kwargs={"net_arch": [128, 128]},
            )

        def checkpoint():
            nonlocal old
            tmp = runs / (stamp + ".zip")
            model.save(tmp)
            if old and policy.exists() and (mode == "train" or args.original):
                policy.replace(runs / (stamp + "-previous.zip"))
            old = False
            os.replace(tmp, policy)
            print("Saved", policy, flush=True)

        class Live(BaseCallback):
            def _on_rollout_start(self):
                nonlocal updates
                updates = self.model._n_updates // self.model.n_epochs
                print(
                    f"Collecting {self.model.n_steps} training actions | completed PPO updates: {updates}",
                    flush=True,
                )
                self.start = time.monotonic()

            def _on_step(self):
                ok = tick(
                    self.num_timesteps,
                    self.locals["rewards"][0],
                    self.locals["dones"][0],
                    self.locals["infos"][0],
                    self.start,
                )
                if self.num_timesteps % 5000 == 0:
                    checkpoint()
                self.start = time.monotonic()
                return ok

        print(
            f"PPO {mode} | starting step {model.num_timesteps} | log {log}", flush=True
        )
        try:
            model.learn(args.steps, callback=Live(), reset_num_timesteps=False)
        except (KeyboardInterrupt, p.error) as ex:
            print("Interrupted:", ex, flush=True)
        checkpoint()
        print(
            f"Completed PPO updates: {model._n_updates // model.n_epochs}", flush=True
        )
    finally:
        e.close()
