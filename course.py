"""AeroNav: local PyFlyt 0.30 simulator, waypoint course and PPO training."""

import argparse
import csv
from pathlib import Path
import time
import numpy as np
import gymnasium as gym
import pybullet as pb
from PyFlyt.core import Aviary

OUT = Path(__file__).resolve().parent / "runs"
START = np.array([-5.0, 0.0, 1.55])
RADIUS = 0.65
HORIZON = 220


class Course(gym.Env):
    """3-D velocity navigation. PyFlyt controls attitude and motor stabilization."""

    def __init__(self, gui=False, randomize=True):
        self.gui, self.randomize = gui, randomize
        self.world = None
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        angles = np.arange(16) * np.pi / 8
        self.rays = np.vstack(
            [
                np.column_stack([np.cos(angles), np.sin(angles), np.zeros(16)]),
                [0, 0, 1],
                [0, 0, -1],
            ]
        )
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (30,), dtype=np.float32
        )

    def body(self, pos, color, solid=True, **shape):
        w = self.world
        col = w.createCollisionShape(**shape) if solid else -1
        visual = -1
        if self.gui:
            vis = dict(shape)
            if "height" in vis:
                vis["length"] = vis.pop("height")
            visual = w.createVisualShape(**vis, rgbaColor=[*color, 1])
        if solid or self.gui:
            w.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=visual,
                basePosition=pos,
            )

    def box(self, pos, dims, color, solid=True):
        self.body(
            pos, color, solid, shapeType=pb.GEOM_BOX, halfExtents=np.array(dims) / 2
        )

    def scene(self):
        w = self.world
        jitter = lambda: self.np_random.uniform(-0.45, 0.45) if self.randomize else 0.0
        self.goal = np.array([5.0, 2 * jitter(), 1.55 + jitter() * 0.5])
        w.changeVisualShape(w.planeId, -1, rgbaColor=[0.45, 0.55, 0.5, 1])
        # A central wall blocks the direct route. Both side corridors are open.
        self.wall_y = jitter()
        for x, y, l, b, h in [
            (0, self.wall_y, 0.32, 2.9, 3.9),
            (-3, 3.75, 2, 0.26, 1.8),
            (3, -3.75, 2, 0.26, 1.8),
        ]:
            self.box([x, y, h / 2], [l, b, h], [0.81, 0.37, 0.21])
        for i, (x, y, h) in enumerate(
            [
                (-3, -3.7, 3.3),
                (-0.2, 4, 4.6),
                (2.9, 3.8, 3.4),
                (1, -4.1, 2.9),
                (-5, 4.3, 2.4),
                (5, -4.4, 4.1),
            ]
        ):
            x += jitter()
            self.box([x, y, h / 2], [1.55, 1.48, h], [0.18, 0.30 + 0.03 * i, 0.48])
            if self.gui:
                self.box(
                    [x, y, h + 0.035], [1.56, 1.49, 0.07], [0.76, 0.83, 0.87], False
                )
                for z in np.arange(0.52, h - 0.15, 0.68):
                    for sign in [-1, 1]:
                        self.box(
                            [x, y + 0.746 * sign, z],
                            [1.24, 0.012, 0.26],
                            [0.55, 0.86, 0.95],
                            False,
                        )
                        self.box(
                            [x + 0.78 * sign, y, z],
                            [0.012, 1.22, 0.26],
                            [0.55, 0.86, 0.95],
                            False,
                        )
        for x, y in [
            (-4.8, -2.5),
            (-2.2, 1.1),
            (2.2, -1.15),
            (4.9, 2.85),
            (-1.3, -4.4),
            (4, 4.55),
        ]:
            x += jitter()
            self.body(
                [x, y, 0.8],
                [0.36, 0.19, 0.09],
                shapeType=pb.GEOM_CYLINDER,
                radius=0.16,
                height=1.6,
            )
            self.body(
                [x, y, 1.88], [0.11, 0.49, 0.22], shapeType=pb.GEOM_SPHERE, radius=0.75
            )
        if self.gui:
            for pt, c, label in [
                (START, [0.13, 0.48, 1.0], "START"),
                (self.goal, [0.05, 0.94, 0.32], "GOAL"),
            ]:
                x, y, z = pt
                self.body(
                    [x, y, 0.015],
                    c,
                    False,
                    shapeType=pb.GEOM_CYLINDER,
                    radius=RADIUS,
                    height=0.03,
                )
                w.addUserDebugText(
                    label, [x, y, z + 0.85], textColorRGB=c, textSize=1.45
                )
            self.body(
                self.goal,
                [0.04, 1.0, 0.25],
                False,
                shapeType=pb.GEOM_SPHERE,
                radius=0.25,
            )
            for k in range(4):
                corners = [
                    [-6.5, -5.5, 0.03],
                    [6.5, -5.5, 0.03],
                    [6.5, 5.5, 0.03],
                    [-6.5, 5.5, 0.03],
                ]
                w.addUserDebugLine(corners[k], corners[(k + 1) % 4], [1, 0.78, 0.22], 2)
            w.resetDebugVisualizerCamera(12.5, 0, -58, [0, 0, 1])
        w.register_all_new_bodies()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.world is None:
            self.world = Aviary(
                start_pos=getattr(self, "launch", START)[None, :].copy(),
                start_orn=np.zeros((1, 3)),
                drone_type="quadx",
                render=self.gui,
                np_random=self.np_random,
            )
        else:
            self.world.np_random = self.np_random
            self.world.reset()
        w = self.world
        if self.gui:
            w.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0)
            w.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 0)
        self.scene()
        if self.gui:
            w.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 1)
        self.drone = w.drones[0].Id
        w.set_mode(6)
        self.t = 0
        self.previous = np.zeros(3)
        self.label = -1
        return self.observe(), {}

    def observe(self):
        w = self.world
        self.pos = np.asarray(w.state(0)[-1]).copy()
        delta = self.goal - self.pos
        self.distance = float(np.linalg.norm(delta))
        vel = np.asarray(w.getBaseVelocity(self.drone)[0])
        start = self.pos + self.rays * 0.22
        hits = w.rayTestBatch(start.tolist(), (start + self.rays * 5).tolist())
        self.scan = np.array([h[2] for h in hits])
        return np.r_[
            delta / [12, 10, 4], vel / 2, w.state(0)[1], self.previous, self.scan
        ].astype(np.float32)

    def step(self, action):
        w = self.world
        prior = self.distance
        old = self.pos.copy()
        u = np.clip(action, -1, 1)
        w.set_setpoint(0, np.array([1.7 * u[0], 1.7 * u[1], 0.0, 0.85 * u[2]]))
        collision = False
        for _ in range(max(1, round(0.125 / w.step_period))):
            w.step()
            if w.contact_array[self.drone].any():
                collision = True
                break
        self.t += 1
        jerk = float(np.square(u - self.previous).sum())
        self.previous = u.copy()
        obs = self.observe()
        x, y, z = self.pos
        bounds = getattr(self, "bounds", (6.5, 5.5, 3.5))
        outside = bool(
            abs(x) > bounds[0] or abs(y) > bounds[1] or z < 0.25 or z > bounds[2]
        )
        win = bool(not (collision or outside) and self.distance <= RADIUS)
        end = win or collision or outside
        timeout = self.t >= getattr(self, "limit", HORIZON) and not end
        reason = (
            "goal"
            if win
            else "collision"
            if collision
            else "boundary"
            if outside
            else "timeout"
            if timeout
            else "flight"
        )
        reward = (
            4 * (prior - self.distance)
            - 0.018
            - 0.008 * jerk
            - 0.12 * max(0.0, 1 - self.scan.min() / 0.18)
        )
        reward += 60 if win else -30 if end else -8 if timeout else 0
        if self.gui:
            w.addUserDebugLine(old, self.pos, [0.1, 0.55, 1], 2, lifeTime=6)
            self.label = w.addUserDebugText(
                f"DRONE | {reason} | {self.distance:.1f} m",
                self.pos + [0, 0, 0.53],
                textColorRGB=[0.05, 0.2, 0.42],
                textSize=1.1,
                replaceItemUniqueId=self.label,
            )
        return (
            obs,
            float(reward),
            end,
            timeout,
            dict(is_success=win, reason=reason, distance=self.distance),
        )

    def close(self):
        if self.world is not None and self.world.isConnected():
            self.world.disconnect()
        self.world = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preview", "test", "train", "watch", "eval"])
    parser.add_argument(
        "--steps", type=int, default=100000, help="Additional PPO steps"
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--live", action="store_true", help="Display training at simulation speed"
    )
    args = parser.parse_args()
    if min(args.steps, args.episodes) < 1:
        parser.error("Use positive counts")
    env = Course(
        args.mode in ("preview", "watch") or (args.mode == "train" and args.live),
        args.mode not in ("preview", "test"),
    )
    try:
        if args.mode in ("preview", "test"):
            env.reset(seed=42)
            print("Blue start | green goal | orange walls. Ctrl+C exits.", flush=True)
            # Hover is for inspecting the scene. No demonstration enters PPO.
            while True:
                act = np.array([0, 0, np.clip((1.55 - env.pos[2]) * 2, -1, 1)])
                _, _, done, trunc, info = env.step(act)
                if args.mode == "test" and (done or trunc):
                    raise RuntimeError(f"Hover failed: {info}")
                if args.mode == "test" and env.t == 12:
                    assert env.distance > 9 and not done and env.scan[0] < 1
                    print("PASS: simulation, hover and forward obstacle sensor.")
                    break
                if done or trunc:
                    env.reset(seed=42)
            return
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback

        torch.set_num_threads(1)
        OUT.mkdir(exist_ok=True)
        path = OUT / "navigation.zip"
        if args.mode == "train":

            class Metrics(BaseCallback):
                wins = 0
                count = 0
                score = 0.0

                def _on_step(self):
                    self.score += float(self.locals["rewards"][0])
                    if self.locals["dones"][0]:
                        info = self.locals["infos"][0]
                        self.count += 1
                        self.wins += int(info["is_success"])
                        print(
                            f"{self.num_timesteps} | {info['reason']} | reward {self.score:.1f} | session {self.wins}/{self.count}",
                            flush=True,
                        )
                        with (OUT / "episodes.csv").open("a", newline="") as f:
                            if f.tell() == 0:
                                f.write("step,result,reward,remaining_m\n")
                            csv.writer(f).writerow(
                                [
                                    self.num_timesteps,
                                    info["reason"],
                                    round(self.score, 3),
                                    round(info["distance"], 3),
                                ]
                            )
                        self.score = 0.0
                    if self.num_timesteps % 5000 == 0:
                        save()
                    return True

            model = (
                PPO.load(path, env=env, device="cpu")
                if path.exists()
                else PPO(
                    "MlpPolicy",
                    env,
                    device="cpu",
                    n_steps=1024,
                    batch_size=64,
                    learning_rate=0.0003,
                    seed=42,
                    policy_kwargs={"net_arch": [128, 128]},
                )
            )
            model.get_env().seed(42 + model.num_timesteps)
            print(f"Starting at {model.num_timesteps} steps", flush=True)

            def save():
                tmp = OUT / "writing.zip"
                model.save(tmp)
                tmp.replace(path)
                print("Saved", path, flush=True)

            try:
                model.learn(args.steps, callback=Metrics(), reset_num_timesteps=False)
            except KeyboardInterrupt:
                print("Stopping.")
            save()
        else:
            if not path.exists():
                raise SystemExit("Run train first.")
            model = PPO.load(path, device="cpu")
            wins = 0
            for i in range(args.episodes):
                obs, _ = env.reset(seed=1000000 + i)
                while True:
                    u, _ = model.predict(obs, deterministic=True)
                    obs, _, end, timeout, info = env.step(u)
                    if end or timeout:
                        break
                wins += int(info["is_success"])
                print(f"Attempt {i + 1}: {info['reason']}", flush=True)
                if env.gui:
                    time.sleep(0.65)
            print(f"Success: {wins}/{args.episodes}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["live"]:
        from aero_controls import run

        run(Course, sys.argv[2:])
    else:
        main()
