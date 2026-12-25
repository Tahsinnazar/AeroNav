"""Shared route memory: Go-Explore style search, PRM-RL style waypoint following.

Learning is OFF here. The trained PPO network only flies short hops.
  Go-Explore (Ecoffet et al.): remember cells, return to a rarely visited one, explore.
      score(c) = (1 / (visits(c) + 0.001)) ** 0.5 + 0.00001        CellProb = score / sum
  PRM-RL (Faust et al.): a long route is a chain of hops the learned policy can fly.
      P(route) = p_1 * p_2 * ... * p_k   so fewer and safer hops are better
The goal-direction bias, the clear-line check and the 4 m hop spacing are our own choices.
"""

import hashlib
import json
import math

import numpy as np

CELL = 4.0      # m, archive cell size
HOP = 4.0       # m, waypoint spacing
REACH = 1.2     # m, a waypoint counts as passed
EXPLORE = 7.0   # m, length of one exploring hop


def signature(layout):
    """A saved route is only valid for the map it was found on."""
    key = json.dumps([layout[k] for k in ("width", "depth", "start", "goal", "objects")])
    return hashlib.sha1(key.encode()).hexdigest()


def length(path):
    return float(sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(path, path[1:])))


def resample(path, spacing=HOP):
    out = [np.array(path[0], float)]
    for a, b in zip(path, path[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, math.ceil(np.linalg.norm(b - a) / spacing))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def clear_line(world, drone_ids, a, b, width=1.3):
    """Five parallel rays: is a drone-wide corridor free between a and b?"""
    d = np.subtract(b, a)
    norm = np.linalg.norm(d[:2])
    side = np.array([-d[1], d[0], 0]) / norm * width if norm > 1e-6 else np.array([width, 0, 0])
    offsets = [np.zeros(3), side, -side, np.array([0, 0, 0.4]), np.array([0, 0, -0.4])]
    hits = world.rayTestBatch([list(a + o) for o in offsets], [list(b + o) for o in offsets])
    return all(h[0] < 0 or h[0] in drone_ids for h in hits)


def push_out(world, drone_ids, path, room=2.0):
    """Move waypoints away from obstacles, so corners are not clipped."""
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    around = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(16)])
    out = [np.array(p, float) for p in path]
    for p in out[1:-1]:
        for _ in range(4):
            hits = world.rayTestBatch([list(p)] * 16, [list(p + room * a) for a in around])
            push = [-a * room * (1 - h[2]) for a, h in zip(around, hits)
                    if h[0] >= 0 and h[0] not in drone_ids]
            if not push:
                break
            p += max(push, key=np.linalg.norm)
    return out


def shorten(path, clear):
    """Remove loops and detours: jump to the farthest later point with a clear line."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not clear(np.array(path[i]), np.array(path[j])):
            j -= 1
        out.append(path[j])
        i = j
    return out


class Memory:
    """What has been learned about one map. Shared by all drones, or one per drone."""

    def __init__(self):
        self.archive = {}   # cell -> (path length, path from the start)
        self.visits = {}    # cell -> times entered
        self.route = None   # shortest route to the goal

    def cell(self, p):
        return int(p[0] // CELL), int(p[1] // CELL)

    def see(self, path, dist_so_far):
        c = self.cell(path[-1])
        self.visits[c] = self.visits.get(c, 0) + 1
        if c not in self.archive or dist_so_far < self.archive[c][0] - 1.0:
            self.archive[c] = (dist_so_far, [p.copy() for p in path])

    def choose(self, goal, rng):
        cells = list(self.archive)
        if not cells:
            return None
        score = np.array([(1 / (self.visits[c] + 0.001)) ** 0.5 + 0.00001 for c in cells])
        # Our addition: cells nearer the goal are preferred.
        near = np.array([np.linalg.norm(self.archive[c][1][-1][:2] - goal[:2]) for c in cells])
        score *= np.exp(-(near - near.min()) / 15.0)
        return self.archive[cells[rng.choice(len(cells), p=score / score.sum())]][1]


class Navigator:
    """Tells each drone where to fly next. mode: 'search', 'route' or 'direct'."""

    def __init__(self, layout, count, mode, share, route=None, seed=0):
        self.mode, self.count, self.share = mode, count, share
        self.rng = np.random.default_rng(seed)
        self.drone_ids = set()
        self.worlds = {}
        self.set_layout(layout)
        if route:
            for m in self.memories:
                m.route = [np.array(p) for p in route]

    def set_layout(self, layout):
        self.layout = layout
        self.goal = np.array(layout["goal"], float)
        one = Memory()
        self.memories = [one if self.share else Memory() for _ in range(self.count)]
        self.state = [None] * self.count

    def begin(self, i, spawn):
        mem = self.memories[i]
        s = dict(plan=[], k=0, hops=0, trace=[np.array(spawn, float)], flown=0.0,
                 best=1e9, stuck=0, final=False, follow=False, cell=None)
        self.state[i] = s
        direct = float(np.linalg.norm(self.goal - spawn))
        if self.mode == "route" and mem.route:
            s["plan"], s["follow"] = resample(mem.route), True
        elif self.mode == "search" and mem.route:
            s["plan"], s["follow"] = resample(mem.route), True
        elif self.mode == "search":
            back = mem.choose(self.goal, self.rng)
            if back is not None:
                s["plan"] = resample(back)[1:]          # "first return ..."
            s["hops"] = 5                               # "... then explore"
        if s["follow"] or self.mode != "search":
            if not s["plan"]:
                s["plan"] = [self.goal.copy()]
            s["plan"][-1] = self.goal.copy()
            s["final"] = len(s["plan"]) == 1
        if not s["plan"]:
            s["plan"] = [self._explore(i, spawn)]
            s["final"] = np.allclose(s["plan"][0], self.goal)
        limit = max(160, int(12 * (length([spawn, *s["plan"]]) if s["follow"] else direct)))
        if self.mode == "search" and not s["follow"]:
            limit = int(12 * (length([spawn, *s["plan"]]) + 5 * EXPLORE)) + 80
        return s["plan"][0], limit

    def _explore(self, i, pos):
        """Pick the next exploring hop, preferring one with a clear straight line."""
        world, pos = self.worlds[i], np.array(pos, float)
        to_goal = self.goal - pos
        heading = math.atan2(to_goal[1], to_goal[0])
        half = np.array([self.layout["width"], self.layout["depth"]]) / 2 - 2
        if np.linalg.norm(to_goal[:2]) <= 1.5 * EXPLORE and clear_line(world, self.drone_ids, pos, self.goal):
            return self.goal.copy()
        for attempt in range(16):
            angle = (heading + self.rng.normal(0, 0.6) if self.rng.random() < 0.5
                     else self.rng.uniform(-math.pi, math.pi))
            reach = EXPLORE if attempt < 10 else EXPLORE / 2
            p = pos.copy()
            p[:2] = np.clip(p[:2] + reach * np.array([math.cos(angle), math.sin(angle)]), -half, half)
            p[2] = self.goal[2]
            if clear_line(world, self.drone_ids, pos, p):
                break
        return p

    def is_final(self, i):
        return self.state[i]["final"]

    def update(self, i, pos):
        """Called every step. Returns the point drone i should fly to now."""
        s, mem = self.state[i], self.memories[i]
        pos = np.array(pos, float)
        step = float(np.linalg.norm(pos - s["trace"][-1]))
        if step >= 0.5:
            s["flown"] += step
            s["trace"].append(pos)
            if mem.cell(pos) != s["cell"]:
                s["cell"] = mem.cell(pos)
                mem.see(s["trace"], s["flown"])
        target = s["plan"][s["k"]]
        dist = float(np.linalg.norm(target - pos))
        if dist < s["best"] - 0.3:
            s["best"], s["stuck"] = dist, 0
        else:
            s["stuck"] += 1
        passed = dist < REACH and not s["final"]
        blocked = s["stuck"] > 40 and self.mode == "search" and not s["follow"]
        if passed or blocked:
            if s["k"] + 1 < len(s["plan"]) and not blocked:
                s["k"] += 1
            elif s["hops"] > 0:
                s["hops"] -= 1
                s["plan"], s["k"] = [self._explore(i, pos)], 0
            elif blocked or s["k"] + 1 >= len(s["plan"]):
                s["plan"], s["k"] = [self._explore(i, pos)], 0
            target = s["plan"][s["k"]]
            s["final"] = bool(np.allclose(target, self.goal))
            s["best"], s["stuck"] = float(np.linalg.norm(target - pos)), 0
        return target

    def reached(self, i, world):
        """Drone i arrived at the goal: keep its route if it is the shortest yet."""
        s, mem = self.state[i], self.memories[i]
        path = [*s["trace"], self.goal.copy()]
        route = shorten(path, lambda a, b: clear_line(world, self.drone_ids, a, b))
        route = push_out(world, self.drone_ids, resample(route))
        if mem.route is None or length(route) < length(mem.route) - 0.5:
            mem.route = route
            return True
        return False

    def best_route(self):
        routes = [m.route for m in self.memories if m.route]
        return min(routes, key=length) if routes else None
