"""AeroNav engine: PyFlyt drones, big editable world, several drones at once.

Observations (30), actions (3) and reward match the original course.py, so the
existing runs/native_ppo.zip keeps working. One change: the goal offset seen by
the policy is capped at 10 m (direction kept), so far goals stay in range.
"""

import math
import random
from collections import deque

import gymnasium as gym
import numpy as np
import pybullet as pb
from PyFlyt.core import Aviary
from stable_baselines3.common.vec_env import VecEnv

RADIUS = 0.65
CEILING = 25.0
MAX_OBJECTS = 600
KINDS = {"Building": [6, 6, 9], "Tree": [3, 3, 5], "Wall": [0.5, 6, 4], "Crate": [2, 2, 2]}

ANGLES = np.arange(16) * np.pi / 8
RAYS = np.vstack([np.column_stack([np.cos(ANGLES), np.sin(ANGLES), np.zeros(16)]),
                  [0, 0, 1], [0, 0, -1]])


def blocked(layout, x, y, z, margin=0.6):
    """True when a point is inside (or too near) an obstacle."""
    return any(abs(x - ox) < a / 2 + margin and abs(y - oy) < b / 2 + margin and z <= c + 0.5
               for _, ox, oy, a, b, c in layout["objects"])


def free_spot(layout, x, y, z, margin=0.8, taken=()):
    """Nearest clear point, searching outward in rings."""
    half_w, half_d = layout["width"] / 2 - 1, layout["depth"] / 2 - 1
    for ring in range(80):
        r = ring * 0.6
        for k in range(1 if ring == 0 else 16):
            a = k * math.pi / 8
            u = float(np.clip(x + r * math.cos(a), -half_w, half_w))
            v = float(np.clip(y + r * math.sin(a), -half_d, half_d))
            if not blocked(layout, u, v, z, margin) and all(math.hypot(u - p, v - q) > 1.2 for p, q in taken):
                return u, v
    return x, y


def validate(layout):
    w, d = layout["width"], layout["depth"]
    if not (40 <= w <= 1000 and 40 <= d <= 1000):
        raise ValueError("World size must be 40 to 1000 m")
    if len(layout["objects"]) > MAX_OBJECTS:
        raise ValueError(f"{MAX_OBJECTS} obstacles maximum")
    for name in ("start", "goal"):
        x, y, z = layout[name]
        if abs(x) > w / 2 - 0.5 or abs(y) > d / 2 - 0.5 or not 1 <= z <= 24:
            raise ValueError(f"{name.title()} is outside the world")
        if blocked(layout, x, y, z, 0.5):
            raise ValueError(f"{name.title()} is inside an obstacle")
    if math.dist(layout["start"], layout["goal"]) < 1.25:
        raise ValueError("Start and goal are too close")
    for k, x, y, a, b, c in layout["objects"]:
        if k not in KINDS or not all(0.3 <= u <= 50 for u in (a, b, c)):
            raise ValueError("Bad object type or size")
        if abs(x) + a / 2 > w / 2 or abs(y) + b / 2 > d / 2:
            raise ValueError("An obstacle is outside the world")


def city(width=300.0, depth=300.0, count=220, distance=60.0, seed=None):
    rng = random.Random(seed)
    d = dict(width=width, depth=depth, start=[-distance / 2, 0.0, 2.0],
             goal=[distance / 2, 0.0, 2.0], objects=[])
    tries = 0
    while len(d["objects"]) < min(count, MAX_OBJECTS) and tries < count * 30:
        tries += 1
        kind = rng.choices(list(KINDS), weights=[4, 4, 1, 2])[0]
        a, b, c = KINDS[kind]
        scale = rng.uniform(0.7, 1.4)
        a, b, c = round(a * scale, 1), round(b * scale, 1), round(c * scale, 1)
        if kind == "Wall":
            a = 0.5
            if rng.random() < 0.5:
                a, b = b, a
        if kind == "Tree":
            b = a
        # Put more obstacles near the flight corridor than in the far corners.
        if rng.random() < 0.18:
            x, y = rng.uniform(-distance / 2, distance / 2), rng.uniform(-18, 18)
        else:
            x = rng.uniform(-width / 2 + a, width / 2 - a)
            y = rng.uniform(-depth / 2 + b, depth / 2 - b)
        x, y = round(x, 1), round(y, 1)
        if abs(x) + a / 2 > width / 2 or abs(y) + b / 2 > depth / 2:
            continue
        if any(abs(x - p[0]) < a / 2 + 4 and abs(y - p[1]) < b / 2 + 4 for p in (d["start"], d["goal"])):
            continue
        d["objects"].append([kind, x, y, a, b, c])
    return d


class Arena:
    """One PyBullet world holding `count` drones."""

    def __init__(self, layout, count=1, curriculum=True, level=3.0, seed=0, adapt=True, slot=(0, 1)):
        self.slot = slot  # (first drone number, drones in the whole fleet)
        self.adapting = adapt
        self.limit = {}
        self.layout, self.count = layout, count
        self.curriculum, self.level = curriculum, level
        self.rng = np.random.default_rng(seed)
        self.world = None
        self.results = deque(maxlen=20)
        self.first = 0  # this arena's first drone number
        self.guide = None  # set by the route navigator (route.py)
        self.dirty = True

    # ---------- world ----------
    def set_layout(self, layout):
        self.layout, self.dirty = layout, True

    def _body(self, pos, **shape):
        shape_id = self.world.createCollisionShape(**shape)
        self.world.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape_id, basePosition=pos)

    def _build(self):
        self.close()
        lay = self.layout
        sx, sy, sz = lay["start"]
        self.spawns = []
        for i in range(self.count):
            # Every drone gets its own start spot, even in separate copies.
            first, fleet = self.slot
            a = 2 * math.pi * (first + i) / fleet
            r = 0 if fleet == 1 else max(1.3, fleet * 0.25)
            u, v = free_spot(lay, sx + r * math.cos(a), sy + r * math.sin(a), sz,
                             taken=[s[:2] for s in self.spawns])
            self.spawns.append(np.array([u, v, sz], float))
        self.world = Aviary(start_pos=np.array(self.spawns), start_orn=np.zeros((self.count, 3)),
                            drone_type="quadx", render=False, np_random=self.rng)
        for kind, x, y, a, b, c in lay["objects"]:
            if kind == "Tree":
                r = min(a / 2, c * 0.42)
                self._body([x, y, (c - r) / 2], shapeType=pb.GEOM_CYLINDER, radius=r * 0.19, height=c - r)
                self._body([x, y, c - r], shapeType=pb.GEOM_SPHERE, radius=r)
            else:
                self._body([x, y, c / 2], shapeType=pb.GEOM_BOX, halfExtents=[a / 2, b / 2, c / 2])
        self.world.register_all_new_bodies()
        self.world.set_mode(6)
        self.dirty = False

    def reset(self):
        self._build()
        self.t = [0] * self.count
        self.previous = np.zeros((self.count, 3))
        self.target = [None] * self.count
        self.scan = np.ones((self.count, 18))
        return np.array([self._new_episode(i, respawn=False) for i in range(self.count)])

    def _pick_target(self, i):
        start, goal = self.spawns[i], np.array(self.layout["goal"], float)
        full = float(np.linalg.norm(goal - start))
        if not self.curriculum:
            return goal
        reach = min(self.level, full)
        # Watching aims at your goal. Training mostly uses random directions, so the
        # network learns to steer anywhere instead of memorising one heading.
        if not self.adapting or self.rng.random() < 0.3:
            return goal if reach >= full else self._clear(start + (goal - start) * (reach / full))
        half = np.array([self.layout["width"], self.layout["depth"]]) / 2 - 2
        angle = self.rng.uniform(0, 2 * math.pi)
        point = start.copy()
        point[:2] = np.clip(start[:2] + reach * np.array([math.cos(angle), math.sin(angle)]), -half, half)
        point[2] = np.clip(goal[2] + self.rng.uniform(-0.5, 0.5), 1.0, 24.0)
        return self._clear(point)

    def _clear(self, point):
        point[0], point[1] = free_spot(self.layout, point[0], point[1], point[2])
        return point

    def _new_episode(self, i, respawn=True):
        if respawn:
            drone = self.world.drones[i]
            drone.reset()
            drone.set_mode(6)
            drone.update_state()
        self.t[i] = 0
        self.previous[i] = 0
        if self.guide:
            self.guide.drone_ids = {d.Id for d in self.world.drones}
            self.guide.worlds[i + self.first] = self.world
            self.target[i], self.limit[i] = self.guide.begin(i + self.first, self.spawns[i])
        else:
            self.target[i] = self._pick_target(i)
            self.limit[i] = max(160, math.ceil(12 * float(np.linalg.norm(self.target[i] - self.spawns[i]))))
        obs, dist = self._observe(i)
        return obs

    # ---------- flight ----------
    def _observe(self, i):
        w = self.world
        drone = w.drones[i]
        pos = np.asarray(drone.state[-1]).copy()
        delta = self.target[i] - pos
        dist = float(np.linalg.norm(delta))
        seen = delta * min(1.0, 10.0 / max(dist, 1e-6))
        vel = np.asarray(w.getBaseVelocity(drone.Id)[0])
        start = pos + RAYS * 0.22
        hits = w.rayTestBatch(start.tolist(), (start + RAYS * 5).tolist())
        self.scan[i] = [h[2] for h in hits]
        obs = np.r_[seen / [12, 10, 4], vel / 2, drone.state[1], self.previous[i], self.scan[i]]
        return obs.astype(np.float32), dist

    def step(self, actions):
        w = self.world
        old = [np.asarray(d.state[-1]).copy() for d in w.drones]
        prior = [float(np.linalg.norm(self.target[i] - old[i])) for i in range(self.count)]
        u = np.clip(actions, -1, 1)
        for i in range(self.count):
            w.set_setpoint(i, np.array([1.7 * u[i][0], 1.7 * u[i][1], 0.0, 0.85 * u[i][2]]))
        crashed = [False] * self.count
        for _ in range(max(1, round(0.125 / w.step_period))):
            w.step()
            for i, d in enumerate(w.drones):
                crashed[i] = crashed[i] or bool(w.contact_array[d.Id].any())
            if self.count == 1 and crashed[0]:
                break
        obs, rewards, dones, infos = [], [], [], []
        half_w, half_d = self.layout["width"] / 2, self.layout["depth"] / 2
        for i, d in enumerate(w.drones):
            self.t[i] += 1
            jerk = float(np.square(u[i] - self.previous[i]).sum())
            self.previous[i] = u[i]
            o, dist = self._observe(i)
            x, y, z = d.state[-1]
            outside = bool(abs(x) > half_w or abs(y) > half_d or z < 0.25 or z > CEILING)
            win = (not (crashed[i] or outside) and dist <= RADIUS
                   and (self.guide is None or self.guide.is_final(i + self.first)))
            better = False
            if self.guide and win:
                better = self.guide.reached(i + self.first, w)
            end = win or crashed[i] or outside
            timeout = self.t[i] >= self.limit[i] and not end
            reason = ("goal" if win else "collision" if crashed[i] else "boundary" if outside
                      else "timeout" if timeout else "flight")
            reward = (4 * (prior[i] - dist) - 0.018 - 0.008 * jerk
                      - 0.12 * max(0.0, 1 - self.scan[i].min() / 0.18))
            reward += 60 if win else -30 if end else -8 if timeout else 0
            quat = w.getBasePositionAndOrientation(d.Id)[1]
            info = dict(reason=reason, is_success=win, distance=dist, pos=[float(x), float(y), float(z)],
                        quat=list(quat), target=self.target[i].tolist(),
                        level=min(self.level, math.dist(self.layout["start"], self.layout["goal"]))
                        if self.curriculum else math.dist(self.layout["start"], self.layout["goal"]))
            done = end or timeout
            info.update(learned=self.level, better=better)
            if self.guide and not done:
                nxt = self.guide.update(i + self.first, d.state[-1])
                if not np.allclose(nxt, self.target[i]):
                    self.target[i] = nxt
                    o, _ = self._observe(i)
                info["target"] = self.target[i].tolist()
            if done:
                info["terminal_observation"] = o
                info["TimeLimit.truncated"] = timeout
                self._adapt(win)
                o = self._new_episode(i)
            obs.append(o)
            rewards.append(float(reward))
            dones.append(done)
            infos.append(info)
        if self.dirty:  # the map was edited: end every attempt and rebuild
            for i in range(self.count):
                if not dones[i]:
                    infos[i]["terminal_observation"] = obs[i]
                    infos[i]["TimeLimit.truncated"] = True
                    infos[i]["reason"] = "map changed"
                    dones[i] = True
            obs = list(self.reset())
        return np.array(obs), np.array(rewards, np.float32), np.array(dones), infos

    def _adapt(self, win):
        if not (self.curriculum and self.adapting):
            return
        self.results.append(win)
        if len(self.results) >= 10:
            rate = sum(self.results) / len(self.results)
            full = math.dist(self.layout["start"], self.layout["goal"])
            if rate >= 0.7:
                # L_new = max(L, min(D, 1.25 L)): success never shrinks the learned distance
                self.level = max(self.level, min(full, self.level * 1.25))
                self.results.clear()
            elif rate <= 0.1 and len(self.results) == 20:
                self.level = max(2.5, self.level * 0.85)
                self.results.clear()

    def close(self):
        if self.world is not None and self.world.isConnected():
            self.world.disconnect()
        self.world = None


SPACE_OBS = gym.spaces.Box(-np.inf, np.inf, (30,), dtype=np.float32)
SPACE_ACT = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)


class Solo(gym.Env):
    """One drone in its own copy of the map (runs in its own process)."""

    observation_space, action_space = SPACE_OBS, SPACE_ACT

    def __init__(self, layout, curriculum, level, seed, adapt=True, slot=(0, 1)):
        self.arena = Arena(layout, 1, curriculum, level, seed, adapt, slot)

    def reset(self, *, seed=None, options=None):
        # Arena.step already restarts finished attempts in place.
        if self.arena.world is None or self.arena.dirty:
            self.obs = self.arena.reset()[0]
        return self.obs, {}

    def step(self, action):
        obs, r, done, infos = self.arena.step([action])
        info = infos[0]
        self.obs = obs[0]
        last = info.pop("terminal_observation", obs[0])
        truncated = bool(info.pop("TimeLimit.truncated", False))
        return last, float(r[0]), bool(done[0]) and not truncated, truncated, info

    def set_layout(self, layout):
        self.arena.set_layout(layout)

    def close(self):
        self.arena.close()


class Shared(VecEnv):
    """All drones fly in one world and can see (and hit) each other."""

    def __init__(self, layout, count, curriculum, level, seed=42, adapt=True):
        self.arena = Arena(layout, count, curriculum, level, seed, adapt, (0, count))
        super().__init__(count, SPACE_OBS, SPACE_ACT)

    def reset(self):
        return self.arena.reset()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        return self.arena.step(self.actions)

    def close(self):
        self.arena.close()

    def set_layout(self, layout):
        self.arena.set_layout(layout)

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.arena, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.arena, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
