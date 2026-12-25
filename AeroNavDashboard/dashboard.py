"""AeroNav Dashboard: drones, cameras, map editor and training charts in one window."""

import json
import math
import multiprocessing as mp
import os
import queue
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pybullet as pb

from engine import KINDS, city, validate
from trainer import work

HERE = Path(__file__).resolve().parent
# Reuse the project's existing model when this folder sits inside AeroNav.
RUNS = (HERE.parent if (HERE.parent / "course.py").exists() else HERE) / "runs"
WORLD_FILE = HERE / "dashboard_world.json"

BG, PANEL, FG, DIM = "#10161f", "#19222f", "#e6edf5", "#8595a8"
COLORS = ["#ff8a1f", "#33c3ff", "#ff5cab", "#b6e33c", "#b48cff", "#ffd83d", "#3de0b0", "#ff6b5e",
          "#7aa2ff", "#ff9f7a", "#9be37a", "#e37ad6", "#7ad6e3", "#e3d27a", "#c0c7d1", "#ff4f8b"]
FILL = {"Building": "#3d5f86", "Tree": "#2f8a4c", "Wall": "#d9622f", "Crate": "#d9a033"}
RGB = {"Building": [0.24, 0.40, 0.58], "Tree": [0.16, 0.55, 0.30],
       "Wall": [0.86, 0.38, 0.18], "Crate": [0.92, 0.64, 0.20]}


def rgb(hex_color):
    return [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]


class Scene:
    """A picture-only copy of the world, used to draw the camera views."""

    def __init__(self):
        self.cid = pb.connect(pb.DIRECT)
        self.drones, self.goals = [], []

    def shape(self, color, pos, orn=(0, 0, 0, 1), **kw):
        vis = pb.createVisualShape(rgbaColor=[*color, 1], physicsClientId=self.cid, **kw)
        return pb.createMultiBody(0, -1, vis, pos, orn, physicsClientId=self.cid)

    def build(self, layout, count):
        c = self.cid
        pb.resetSimulation(physicsClientId=c)
        w, d = layout["width"], layout["depth"]
        # Ground tiles give a sense of speed and scale.
        step = max(10, max(w, d) / 20)
        for i in range(math.ceil(w / step)):
            for j in range(math.ceil(d / step)):
                x0, y0 = -w / 2 + i * step, -d / 2 + j * step
                sx, sy = min(step, w / 2 - x0), min(step, d / 2 - y0)
                col = [0.46, 0.56, 0.48] if (i + j) % 2 else [0.52, 0.62, 0.53]
                self.shape(col, [x0 + sx / 2, y0 + sy / 2, -0.1], shapeType=pb.GEOM_BOX,
                           halfExtents=[sx / 2, sy / 2, 0.1])
        for kind, x, y, a, b, h in layout["objects"]:
            if kind == "Tree":
                r = min(a / 2, h * 0.42)
                self.shape([0.36, 0.2, 0.1], [x, y, (h - r) / 2], shapeType=pb.GEOM_BOX,
                           halfExtents=[r * 0.17, r * 0.17, (h - r) / 2])
                for turn in (0, math.pi / 4):
                    self.shape(RGB[kind], [x, y, h - r], pb.getQuaternionFromEuler([0, 0, turn]),
                               shapeType=pb.GEOM_BOX, halfExtents=[r * 0.72, r * 0.72, r * 0.82])
            else:
                self.shape(RGB[kind], [x, y, h / 2], shapeType=pb.GEOM_BOX, halfExtents=[a / 2, b / 2, h / 2])
                if kind == "Building":
                    self.shape([0.75, 0.83, 0.9], [x, y, h + 0.05], shapeType=pb.GEOM_BOX,
                               halfExtents=[a / 2, b / 2, 0.05])
        x, y, _ = layout["start"]
        self.shape([0.15, 0.45, 1], [x, y, 0.03], shapeType=pb.GEOM_BOX, halfExtents=[0.7, 0.7, 0.03])
        self.drones, self.goals = [], []
        for i in range(count):
            boxes = [([0, 0, 0], [0.11, 0.07, 0.045], rgb(COLORS[i % 8]), 0),
                     ([0, 0, 0], [0.21, 0.014, 0.012], [0.05, 0.07, 0.12], 0.7854),
                     ([0, 0, 0], [0.21, 0.014, 0.012], [0.05, 0.07, 0.12], -0.7854)]
            boxes += [([sx * 0.15, sy * 0.15, 0.03], [0.075, 0.075, 0.006],
                       rgb(COLORS[i % 8]), 0) for sx in (-1, 1) for sy in (-1, 1)]
            vis = pb.createVisualShapeArray(
                shapeTypes=[pb.GEOM_BOX] * len(boxes), halfExtents=[b[1] for b in boxes],
                rgbaColors=[[*b[2], 1] for b in boxes], visualFramePositions=[b[0] for b in boxes],
                visualFrameOrientations=[pb.getQuaternionFromEuler([0, 0, b[3]]) for b in boxes],
                physicsClientId=c)
            self.drones.append(pb.createMultiBody(0, -1, vis, layout["start"], physicsClientId=c))
            self.goals.append(self.shape(rgb(COLORS[i % 8]), layout["goal"], shapeType=pb.GEOM_SPHERE, radius=0.18))
        x, y, z = layout["goal"]
        self.shape([0.05, 0.95, 0.3], [x, y, z], shapeType=pb.GEOM_SPHERE, radius=0.5)
        self.shape([0.05, 0.85, 0.3], [x, y, z + 5], shapeType=pb.GEOM_BOX, halfExtents=[0.07, 0.07, 4])

    def move(self, drones):
        for i, d in enumerate(drones[:len(self.drones)]):
            pb.resetBasePositionAndOrientation(self.drones[i], d["pos"], d["quat"], physicsClientId=self.cid)
            pb.resetBasePositionAndOrientation(self.goals[i], d["target"], [0, 0, 0, 1], physicsClientId=self.cid)

    def render(self, width, height, eye, look, up, fov, far):
        view = pb.computeViewMatrix(list(eye), list(look), list(up))
        proj = pb.computeProjectionMatrixFOV(fov, width / height, 0.1, far)
        px = pb.getCameraImage(width, height, view, proj, shadow=0, renderer=pb.ER_TINY_RENDERER,
                               flags=pb.ER_NO_SEGMENTATION_MASK, physicsClientId=self.cid)[2]
        img = np.asarray(px, np.uint8).reshape(height, width, 4)[:, :, :3]
        return b"P6 %d %d 255\n" % (width, height) + img.tobytes()


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("AeroNav Dashboard")
        root.geometry("1520x860")
        root.minsize(1280, 720)
        root.configure(bg=BG)
        try:
            self.layout = json.loads(WORLD_FILE.read_text())
            validate(self.layout)
        except (OSError, ValueError, KeyError):
            self.layout = city(seed=7)
        self.proc = None
        self.route = None
        self.fleet = None  # (drones, world) of the current run
        self.restart = None
        self.pending = None
        self.commands = self.out = None
        self.drones = []
        self.trails = []
        self.follow = 0
        self.rewards, self.success = deque(maxlen=400), deque(maxlen=400)
        self.counts = dict(goal=0, collision=0, boundary=0, timeout=0)
        self.info = dict(steps=0, updates=0, sps=0.0, level=0.0)
        self.cam = dict(chase=[3.5, 180.0, 18.0], orbit=[45.0, 225.0, 40.0])  # distance, yaw, pitch
        self.big = None
        self.cam_turn = 0
        self.zoom = None
        self.center = [0.0, 0.0]
        self.drag = None
        self.selected = "goal"
        self.style()
        self.build_ui()
        self.scene = Scene()
        self.rebuild_scene()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Delete>", lambda e: self.delete_selected())
        root.after(100, self.focus_route)
        root.after(200, self.fleet_changed)
        root.after(50, self.poll)
        root.after(150, self.draw_cameras)
        root.after(500, self.draw_charts)

    # ---------- layout ----------
    def style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=BG, font=("Segoe UI", 9))
        s.configure("TButton", padding=(9, 3), background="#27364a", borderwidth=0)
        s.map("TButton", background=[("active", "#35507a"), ("disabled", "#1d2836")],
              foreground=[("disabled", DIM)])
        s.configure("Go.TButton", background="#1f7a4d")
        s.configure("TCombobox", arrowcolor=FG)
        s.map("TCombobox", fieldbackground=[("readonly", BG)], foreground=[("readonly", FG)])
        s.configure("TSpinbox", arrowcolor=FG)
        s.configure("TRadiobutton", background=PANEL)
        s.map("TRadiobutton", background=[("active", PANEL)])
        s.map("TCheckbutton", background=[("active", PANEL)])

    def bar(self, parent):
        f = tk.Frame(parent, bg=PANEL, padx=6, pady=5)
        f.pack(fill="x")
        return f

    def label(self, parent, text, **kw):
        lab = tk.Label(parent, text=text, bg=PANEL, fg=kw.pop("fg", DIM), font=("Segoe UI", 9), **kw)
        lab.pack(side="left", padx=(8, 3))
        return lab

    def button(self, parent, text, command, **kw):
        b = ttk.Button(parent, text=text, command=command, **kw)
        b.pack(side="left", padx=2)
        return b

    def spin(self, parent, label, var, lo, hi, step=1, width=6):
        self.label(parent, label)
        s = ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var, width=width)
        s.pack(side="left")
        return s

    def build_ui(self):
        top = self.bar(self.root)
        self.world_mode = tk.StringVar(value="Separate copies")
        self.n = tk.StringVar(value="4")
        self.steps = tk.StringVar(value="200000")
        self.curriculum = tk.BooleanVar(value=True)
        self.realtime = tk.BooleanVar(value=False)
        self.fresh = tk.BooleanVar(value=False)
        self.label(top, "World")
        box = ttk.Combobox(top, textvariable=self.world_mode, values=["Separate copies", "Shared world"],
                           state="readonly", width=15)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.fleet_changed())
        drones = self.spin(top, "Drones", self.n, 1, 16, width=3)
        drones.configure(command=self.fleet_changed)
        drones.bind("<Return>", lambda e: self.fleet_changed())
        drones.bind("<FocusOut>", lambda e: self.fleet_changed())
        self.spin(top, "Training steps", self.steps, 1000, 5000000, 10000, 9)
        self.train_btn = self.button(top, "▶ Train", lambda: self.start("train"), style="Go.TButton")
        self.watch_btn = self.button(top, "👁 Watch", lambda: self.start("watch"))
        self.search_btn = self.button(top, "🔎 Find route", lambda: self.start("search"))
        self.pause_btn = self.button(top, "⏸ Pause", self.pause)
        self.stop_btn = self.button(top, "■ Stop and save", self.stop_pressed)
        row = self.bar(self.root)
        self.share = tk.BooleanVar(value=True)
        self.use_route = tk.BooleanVar(value=True)
        self.gamma = tk.StringVar(value="0.995")
        ttk.Checkbutton(row, text="Grow distance step by step", variable=self.curriculum).pack(side="left", padx=8)
        ttk.Checkbutton(row, text="Real time", variable=self.realtime,
                        command=lambda: self.send("realtime", self.realtime.get())).pack(side="left", padx=4)
        ttk.Checkbutton(row, text="New model", variable=self.fresh).pack(side="left", padx=4)
        ttk.Checkbutton(row, text="Share routes between drones", variable=self.share).pack(side="left", padx=8)
        ttk.Checkbutton(row, text="Watch uses saved route", variable=self.use_route).pack(side="left", padx=8)
        self.label(row, "Discount γ (training)")
        ttk.Combobox(row, textvariable=self.gamma, values=["0.99", "0.995"], state="readonly",
                     width=6).pack(side="left")
        self.status = tk.StringVar(value="Ready. Press Train, Find route or Watch.")
        tk.Label(self.root, textvariable=self.status, bg=BG, fg="#ffd27a", anchor="w",
                 font=("Segoe UI", 9)).pack(fill="x", padx=8)
        self.pause_btn.state(["disabled"])
        self.stop_btn.state(["disabled"])
        self.paused = False

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=4, pady=4)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=5, uniform="r")
        body.grid_rowconfigure(1, weight=6, uniform="r")

        cams = tk.Frame(body, bg=BG)
        cams.grid(row=0, column=0, sticky="nsew")
        cams.grid_rowconfigure(1, weight=1)
        self.views, self.cam_frames = {}, {}
        self.third = tk.StringVar(value="Overview (orbit)")
        titles = dict(chase="Chase: drag to rotate, wheel to zoom", nose="Inside drone (nose view)")
        for col, key in enumerate(["chase", "nose", "orbit"]):
            cams.grid_columnconfigure(col, weight=1, uniform="c")
            head = tk.Frame(cams, bg=PANEL)
            head.grid(row=0, column=col, sticky="ew", padx=2)
            if key == "orbit":
                ttk.Combobox(head, textvariable=self.third, state="readonly", width=17,
                             values=["Overview (orbit)", "Top above drone"]).pack(side="left", padx=4)
                tk.Label(head, text="drag / wheel", bg=PANEL, fg=DIM).pack(side="left")
            else:
                tk.Label(head, text=titles[key], bg=PANEL, fg=FG, pady=2).pack(side="left", padx=4)
            cv = tk.Canvas(cams, bg="#05080c", highlightthickness=0, width=100, height=100)
            cv.grid(row=1, column=col, sticky="nsew", padx=2)
            cv.bind("<ButtonPress-1>", lambda e: setattr(self, "drag", (e.x, e.y)))
            cv.bind("<B1-Motion>", lambda e, k=key: self.orbit(k, e))
            cv.bind("<Double-Button-1>", lambda e, k=key: self.enlarge(k))
            cv.bind("<MouseWheel>", lambda e, k=key: self.cam_zoom(k, -1 if e.delta > 0 else 1))
            cv.bind("<Button-4>", lambda e, k=key: self.cam_zoom(k, -1))
            cv.bind("<Button-5>", lambda e, k=key: self.cam_zoom(k, 1))
            self.views[key] = cv
            self.cam_frames[key] = (col, head, cv)
        self.cams = cams

        low = tk.Frame(body, bg=BG)
        low.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        low.grid_columnconfigure(0, weight=3, uniform="l")
        low.grid_columnconfigure(1, weight=2, uniform="l")
        low.grid_rowconfigure(0, weight=1)
        left = tk.Frame(low, bg=PANEL)
        left.grid(row=0, column=0, sticky="nsew", padx=2)
        tools = self.bar(left)
        self.tool = tk.StringVar(value="Move")
        for name in ["Move", *KINDS]:
            ttk.Radiobutton(tools, text=name, value=name, variable=self.tool).pack(side="left", padx=3)
        self.button(tools, "Delete", self.delete_selected)
        self.button(tools, "Fit map", self.fit)
        self.button(tools, "Save", self.save_map)
        self.button(tools, "Load", self.load_map)
        sizes = self.bar(left)
        self.ww = tk.StringVar(value=str(int(self.layout["width"])))
        self.wd = tk.StringVar(value=str(int(self.layout["depth"])))
        self.count = tk.StringVar(value="220")
        self.dist = tk.StringVar(value="60")
        self.spin(sizes, "World W", self.ww, 40, 1000, 20, 5)
        self.spin(sizes, "D", self.wd, 40, 1000, 20, 5)
        self.button(sizes, "Resize", self.resize)
        self.spin(sizes, "Obstacles", self.count, 0, 600, 20, 4)
        self.spin(sizes, "Goal m", self.dist, 5, 900, 5, 4)
        self.button(sizes, "New city", self.new_city)
        sel = self.bar(left)
        self.sel_text = tk.StringVar()
        tk.Label(sel, textvariable=self.sel_text, bg=PANEL, fg=FG, width=16, anchor="w").pack(side="left")
        self.sw, self.sd, self.sh = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.spin(sel, "Width", self.sw, 0.3, 50, 0.5, 5)
        self.spin(sel, "Depth", self.sd, 0.3, 50, 0.5, 5)
        self.spin(sel, "Height", self.sh, 0.3, 50, 0.5, 5)
        self.button(sel, "Apply size", self.apply_size)
        self.map = tk.Canvas(left, bg="#22303a", highlightthickness=0, width=100, height=100)
        self.map.pack(fill="both", expand=True)
        tk.Label(left, text="Drag goal, start or objects · wheel: zoom · right-drag: pan · click a drone to follow it",
                 bg=PANEL, fg=DIM).pack(fill="x")
        self.map.bind("<ButtonPress-1>", self.map_down)
        self.map.bind("<B1-Motion>", self.map_move)
        self.map.bind("<ButtonRelease-1>", self.map_up)
        for b in (2, 3):
            self.map.bind(f"<ButtonPress-{b}>", lambda e: setattr(self, "drag", (e.x, e.y)))
            self.map.bind(f"<B{b}-Motion>", self.pan)
        self.map.bind("<MouseWheel>", lambda e: self.map_zoom(e, 1.2 if e.delta > 0 else 1 / 1.2))
        self.map.bind("<Button-4>", lambda e: self.map_zoom(e, 1.2))
        self.map.bind("<Button-5>", lambda e: self.map_zoom(e, 1 / 1.2))
        self.map.bind("<Configure>", lambda e: self.draw_map())

        right = tk.Frame(low, bg=PANEL)
        right.grid(row=0, column=1, sticky="nsew", padx=2)
        self.stats = tk.StringVar()
        tk.Label(right, textvariable=self.stats, bg=PANEL, fg=FG, justify="left", anchor="w",
                 font=("Consolas", 10)).pack(fill="x", padx=8, pady=4)
        self.charts = []
        for title in ["Reward per attempt (average of 20)", "Success rate % (last 20)"]:
            tk.Label(right, text=title, bg=PANEL, fg=DIM, anchor="w").pack(fill="x", padx=8)
            cv = tk.Canvas(right, bg=BG, highlightthickness=0, width=100, height=60)
            cv.pack(fill="both", expand=True, padx=8, pady=(0, 4))
            self.charts.append(cv)
        self.events = tk.Text(right, height=5, bg=BG, fg=FG, bd=0, font=("Consolas", 9), state="disabled",
                              width=10)
        self.events.pack(fill="x", padx=8, pady=(0, 6))

    def say(self, text):
        self.events.configure(state="normal")
        self.events.insert("end", text + "\n")
        if int(self.events.index("end-1c").split(".")[0]) > 200:
            self.events.delete("1.0", "50.0")
        self.events.see("end")
        self.events.configure(state="disabled")

    # ---------- training process ----------
    def send(self, cmd, value):
        if self.proc is not None and self.proc.is_alive():
            self.commands.put((cmd, value))

    def limit(self):
        return 16 if self.world_mode.get() == "Shared world" else 8

    def fleet_changed(self):
        """Wait until the clicking stops, then apply the new drone count."""
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(900, self.apply_fleet)

    def apply_fleet(self):
        self.pending = None
        try:
            n = int(self.n.get())
        except ValueError:
            return
        if not 1 <= n <= self.limit():
            n = min(max(n, 1), self.limit())
            self.n.set(str(n))
            self.say(f"This world type allows 1 to {self.limit()} drones.")
        if self.proc is None:
            self.preview(n)
        elif (n, self.world_mode.get()) != self.fleet and not self.restart:
            self.restart = self.mode
            self.say(f"Restarting with {n} drone(s)...")
            self.stop()

    def preview(self, n):
        """Show the drones on their start spots before a run."""
        x, y, z = self.layout["start"]
        r = 0 if n == 1 else max(1.3, n * 0.25)
        self.drones = []
        for i in range(n):
            a = 2 * math.pi * i / n
            p = [x + r * math.cos(a), y + r * math.sin(a), z]
            self.drones.append(dict(pos=p, quat=[0, 0, 0, 1], target=self.layout["goal"], distance=0))
        self.trails, self.follow = [], 0
        self.rebuild_scene(n)
        self.draw_map()

    def start(self, mode):
        if self.proc is not None:
            return
        try:
            n, steps = int(self.n.get()), int(self.steps.get())
            if not (1 <= n <= self.limit() and steps > 0):
                raise ValueError(f"Drones: 1 to {self.limit()}. Steps must be positive.")
            validate(self.layout)
        except ValueError as ex:
            messagebox.showerror("Cannot start", str(ex))
            return
        cfg = dict(mode=mode, world="shared" if self.world_mode.get() == "Shared world" else "separate",
                   drones=n, steps=steps, curriculum=self.curriculum.get(),
                   realtime=True if mode == "watch" else self.realtime.get(),
                   fresh=self.fresh.get(), layout=self.layout, runs=str(RUNS),
                   share=self.share.get(), use_route=self.use_route.get(), gamma=float(self.gamma.get()))
        self.realtime_before = self.realtime.get()
        if mode == "watch":
            self.realtime.set(True)
        self.fleet = (n, self.world_mode.get())
        ctx = mp.get_context("spawn")
        self.commands, self.out = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=work, args=(cfg, self.commands, self.out))
        self.proc.start()
        self.rewards.clear()
        self.success.clear()
        self.window = deque(maxlen=20)
        self.counts = dict.fromkeys(self.counts, 0)
        self.drones, self.trails, self.follow = [], [], 0
        self.rebuild_scene(n)
        self.train_btn.state(["disabled"])
        self.watch_btn.state(["disabled"])
        self.search_btn.state(["disabled"])
        self.route = None
        self.pause_btn.state(["!disabled"])
        self.stop_btn.state(["!disabled"])
        self.mode = mode
        self.status.set("Starting... the first launch can take a minute while PyFlyt loads.")

    def pause(self):
        self.paused = not self.paused
        self.send("paused", self.paused)
        self.pause_btn.configure(text="▶ Continue" if self.paused else "⏸ Pause")

    def stop_pressed(self):
        self.restart = None
        self.stop()

    def stop(self):
        self.send("stop", True)
        self.status.set("Stopping and saving...")

    def finished(self):
        if self.proc is not None:
            self.proc.join(timeout=10)
        self.proc = None
        self.paused = False
        self.pause_btn.configure(text="⏸ Pause")
        self.train_btn.state(["!disabled"])
        self.watch_btn.state(["!disabled"])
        self.search_btn.state(["!disabled"])
        self.pause_btn.state(["disabled"])
        self.stop_btn.state(["disabled"])
        self.realtime.set(self.realtime_before)
        self.status.set("Stopped.")
        if self.restart:
            mode, self.restart = self.restart, None
            self.start(mode)

    def poll(self):
        frame = None
        done = False
        if self.proc is not None:
            alive = self.proc.is_alive()
            for _ in range(500):
                try:
                    kind, data = self.out.get_nowait()
                except queue.Empty:
                    if not alive:
                        done = True
                    break
                if kind == "frame":
                    frame = data
                elif kind == "episode":
                    self.episode(data)
                elif kind == "route":
                    self.route = data
                    self.draw_map()
                elif kind == "log":
                    self.say(data)
                elif kind == "saved":
                    self.say(f"Model saved at step {data}.")
                elif kind == "error":
                    self.say(data)
                    messagebox.showerror("Training stopped with an error", data[-1500:])
                elif kind == "done":
                    done = True
                    break
        if frame:
            self.info = frame
            self.drones = frame["drones"]
            while len(self.trails) < len(self.drones):
                self.trails.append(deque(maxlen=150))
            for trail, d in zip(self.trails, self.drones):
                p = d["pos"][:2]
                if trail and math.dist(trail[-1], p) > 3:
                    trail.clear()
                trail.append(p)
            self.scene.move(self.drones)
            self.status.set({"watch": "Watching (learning off).", "search": "Searching for a route (learning off).",
                             "train": "Training."}[self.mode]
                            + " Following drone %d." % (self.follow + 1))
            self.draw_map()
        if done:
            self.finished()
        c = self.counts
        total = sum(c.values())
        self.stats.set(
            f"Drones  {len(self.drones):<9} {self.world_mode.get()}\n"
            f"Steps   {self.info['steps']:<9} PPO updates {self.info['updates']}\n"
            f"Speed   {self.info['sps']:<9.0f} Target now  {self.info['level']:.1f} m\n"
            f"Attempts {total:<8} Goals       {c['goal']}\n"
            f"Crashes {c['collision']:<9} Timeouts    {c['timeout']}   Out {c['boundary']}")
        self.root.after(60, self.poll)

    def episode(self, e):
        self.counts[e["reason"]] = self.counts.get(e["reason"], 0) + 1
        self.window.append((e["score"], e["reason"] == "goal"))
        self.rewards.append(sum(s for s, _ in self.window) / len(self.window))
        self.success.append(100 * sum(w for _, w in self.window) / len(self.window))
        if e["drone"] < len(self.trails):
            self.trails[e["drone"]].clear()
        self.say(f"Drone {e['drone'] + 1}: {e['reason']:<9} reward {e['score']:.1f}")

    def draw_charts(self):
        for cv, data, color in zip(self.charts, [self.rewards, self.success], ["#33c3ff", "#3de08a"]):
            cv.delete("all")
            w, h = cv.winfo_width(), cv.winfo_height()
            if len(data) < 2:
                cv.create_text(w / 2, h / 2, text="Waiting for finished attempts", fill=DIM)
                continue
            lo, hi = (0, 100) if data is self.success else (min(data), max(data))
            if hi - lo < 1:
                hi = lo + 1
            pts = []
            for i, v in enumerate(data):
                pts += [34 + i * (w - 42) / (len(data) - 1), h - 6 - (v - lo) / (hi - lo) * (h - 14)]
            cv.create_text(4, 8, text=f"{hi:.0f}", fill=DIM, anchor="w")
            cv.create_text(4, h - 8, text=f"{lo:.0f}", fill=DIM, anchor="w")
            cv.create_line(*pts, fill=color, width=2)
            cv.create_text(w - 6, 10, text=f"now {data[-1]:.0f}", fill=FG, anchor="e")
        self.root.after(500, self.draw_charts)

    # ---------- cameras ----------
    def orbit(self, key, e):
        if key in self.cam and self.drag:
            c = self.cam[key]
            c[1] -= (e.x - self.drag[0]) * 0.6
            c[2] = float(np.clip(c[2] + (e.y - self.drag[1]) * 0.4, -10, 89))
            self.drag = (e.x, e.y)

    def cam_zoom(self, key, direction):
        if key in self.cam:
            hi = 60 if key == "chase" else max(self.layout["width"], self.layout["depth"]) * 1.2
            self.cam[key][0] = float(np.clip(self.cam[key][0] * (1.2 ** direction), 0.3, hi))

    def enlarge(self, key):
        self.big = None if self.big == key else key
        for k, (col, head, cv) in self.cam_frames.items():
            head.grid_remove()
            cv.grid_remove()
            self.cams.grid_columnconfigure(col, weight=1 if self.big in (None, k) else 0,
                                           uniform="c" if self.big is None else "")
        for k, (col, head, cv) in self.cam_frames.items():
            if self.big in (None, k):
                head.grid()
                cv.grid()

    def camera(self, key):
        d = (self.drones[min(self.follow, len(self.drones) - 1)] if self.drones
             else dict(pos=self.layout["start"], quat=[0, 0, 0, 1]))
        pos = np.array(d["pos"], float)
        rot = np.array(pb.getMatrixFromQuaternion(d["quat"])).reshape(3, 3)
        nose, up = rot[:, 0], rot[:, 2]
        yaw = math.degrees(math.atan2(nose[1], nose[0]))

        def around(target, dist, heading, pitch):
            a, p = math.radians(heading), math.radians(pitch)
            eye = target + dist * np.array([math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), math.sin(p)])
            eye[2] = max(eye[2], 0.15)
            return eye, target, (0, 0, 1)

        if key == "nose" or (key == "chase" and self.cam["chase"][0] <= 0.45):
            eye = pos + nose * 0.25 + up * 0.05
            return (eye, eye + nose * 5, up), 85, True
        if key == "chase":
            dist, offset, pitch = self.cam["chase"]
            return around(pos, dist, yaw + offset, pitch), 65, False
        if self.third.get() == "Top above drone":
            height = self.cam["orbit"][0]
            return (pos + [0, 0, height], pos, (0, 1, 0)), 60, False
        dist, heading, pitch = self.cam["orbit"]
        return around(pos, dist, heading, pitch), 60, False

    def draw_cameras(self):
        keys = [self.big] if self.big else ["chase", "nose", "orbit"]
        # One view per tick keeps the window responsive on an integrated GPU.
        key = keys[self.cam_turn % len(keys)]
        self.cam_turn += 1
        cv = self.views[key]
        w, h = cv.winfo_width(), cv.winfo_height()
        if w > 40 and h > 40:
            zoom = 2 if w >= 380 else 1
            rw, rh = w // zoom, h // zoom
            (eye, look, up), fov, hide = self.camera(key)
            own = None
            if hide and self.drones:
                i = min(self.follow, len(self.scene.drones) - 1)
                own = (self.scene.drones[i], self.drones[i])
                pb.resetBasePositionAndOrientation(own[0], [0, 0, -100], [0, 0, 0, 1],
                                                   physicsClientId=self.scene.cid)
            far = max(150.0, self.cam["orbit"][0] * 3) if key == "orbit" else 150.0
            photo = tk.PhotoImage(data=self.scene.render(rw, rh, eye, look, up, fov, far), format="PPM")
            if own:
                pb.resetBasePositionAndOrientation(own[0], own[1]["pos"], own[1]["quat"],
                                                   physicsClientId=self.scene.cid)
            if zoom > 1:
                photo = photo.zoom(zoom)
            cv.delete("all")
            cv.create_image(w // 2, h // 2, image=photo)
            cv.photo = photo
        self.root.after(30, self.draw_cameras)

    # ---------- map ----------
    def rebuild_scene(self, count=None):
        if count is None:
            count = len(self.scene.drones) if self.scene.drones else 1
        self.scene.build(self.layout, count)
        if self.drones:
            self.scene.move(self.drones)

    def changed(self):
        """The map was edited: redraw and tell the drones."""
        self.route = None
        self.rebuild_scene()
        self.draw_map()
        self.send("layout", self.layout)
        try:
            WORLD_FILE.write_text(json.dumps(self.layout))
        except OSError as ex:
            self.say(f"Could not save map: {ex}")

    def to_screen(self, x, y):
        return (self.map.winfo_width() / 2 + (x - self.center[0]) * self.zoom,
                self.map.winfo_height() / 2 - (y - self.center[1]) * self.zoom)

    def to_world(self, sx, sy):
        return (self.center[0] + (sx - self.map.winfo_width() / 2) / self.zoom,
                self.center[1] - (sy - self.map.winfo_height() / 2) / self.zoom)

    def fit(self):
        self.center = [0.0, 0.0]
        self.zoom = 0.95 * min(max(50, self.map.winfo_width()) / self.layout["width"],
                               max(50, self.map.winfo_height()) / self.layout["depth"])
        self.draw_map()

    def focus_route(self):
        """Open the map zoomed on the start and goal; "Fit map" shows the whole world."""
        (x1, y1, _), (x2, y2, _) = self.layout["start"], self.layout["goal"]
        self.center = [(x1 + x2) / 2, (y1 + y2) / 2]
        self.zoom = 0.6 * max(50, self.map.winfo_width()) / max(30, abs(x2 - x1), 2 * abs(y2 - y1))
        self.draw_map()

    def pan(self, e):
        self.center[0] -= (e.x - self.drag[0]) / self.zoom
        self.center[1] += (e.y - self.drag[1]) / self.zoom
        self.drag = (e.x, e.y)
        self.draw_map()

    def map_zoom(self, e, factor):
        before = self.to_world(e.x, e.y)
        self.zoom = float(np.clip(self.zoom * factor, 0.2, 80))
        after = self.to_world(e.x, e.y)
        self.center = [self.center[i] + before[i] - after[i] for i in range(2)]
        self.draw_map()

    def draw_map(self):
        if not self.zoom:
            return
        m, lay = self.map, self.layout
        m.delete("all")
        hw, hd = lay["width"] / 2, lay["depth"] / 2
        m.create_rectangle(*self.to_screen(-hw, hd), *self.to_screen(hw, -hd), fill="#31473c",
                           outline="#ffb347", width=2)
        for i, (kind, x, y, a, b, _) in enumerate(lay["objects"]):
            box = (*self.to_screen(x - a / 2, y + b / 2), *self.to_screen(x + a / 2, y - b / 2))
            draw = m.create_oval if kind == "Tree" else m.create_rectangle
            draw(*box, fill=FILL[kind], outline="white" if self.selected == i else "")
        if self.route and len(self.route) > 1:
            m.create_line(*[v for p in self.route for v in self.to_screen(*p[:2])], fill="#ffffff",
                          width=3, dash=(6, 3))
        for name, color in [("start", "#3b82ff"), ("goal", "#22e06b")]:
            x, y = self.to_screen(*lay[name][:2])
            r = 9 if self.selected == name else 7
            m.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="white", width=2)
            m.create_text(x, y - 16, text=name.upper(), fill="white", font=("Segoe UI", 8, "bold"))
        for i, d in enumerate(self.drones):
            color = COLORS[i % 8]
            if i < len(self.trails) and len(self.trails[i]) > 1:
                m.create_line(*[v for p in self.trails[i] for v in self.to_screen(*p)], fill=color)
            x, y = self.to_screen(*d["pos"][:2])
            tx, ty = self.to_screen(*d["target"][:2])
            m.create_oval(tx - 3, ty - 3, tx + 3, ty + 3, outline=color)
            m.create_oval(x - 5, y - 5, x + 5, y + 5, fill=color, outline="white" if i == self.follow else "black",
                          width=2)
            m.create_text(x + 10, y - 8, text=str(i + 1), fill=color)
        self.describe()

    def describe(self):
        if isinstance(self.selected, int) and self.selected < len(self.layout["objects"]):
            kind, x, y = self.layout["objects"][self.selected][:3]
            self.sel_text.set(f"{kind} ({x:.0f}, {y:.0f})")
        elif self.selected in ("start", "goal"):
            x, y, z = self.layout[self.selected]
            self.sel_text.set(f"{self.selected.title()} ({x:.0f}, {y:.0f})")
        else:
            self.sel_text.set("Nothing selected")

    def fill_size(self):
        if isinstance(self.selected, int):
            for var, v in zip((self.sw, self.sd, self.sh), self.layout["objects"][self.selected][3:]):
                var.set(str(v))
        elif self.selected in ("start", "goal"):
            self.sw.set("")
            self.sd.set("")
            self.sh.set(str(self.layout[self.selected][2]))

    def map_down(self, e):
        on_marker = any(math.dist(self.to_screen(*self.layout[k][:2]), (e.x, e.y)) < 8 for k in ("goal", "start"))
        for i, d in enumerate(self.drones):
            if not on_marker and math.dist(self.to_screen(*d["pos"][:2]), (e.x, e.y)) < 9:
                self.follow = i
                self.draw_map()
                return
        x, y = (round(v, 1) for v in self.to_world(e.x, e.y))
        self.before = json.dumps(self.layout)
        tool = self.tool.get()
        if tool != "Move":
            a, b, c = KINDS[tool]
            self.layout["objects"].append([tool, x, y, a, b, c])
            self.selected = len(self.layout["objects"]) - 1
            if not self.commit():
                self.selected = None
            self.fill_size()
            return
        self.selected = None
        for name in ("goal", "start"):
            if math.dist(self.to_screen(*self.layout[name][:2]), (e.x, e.y)) < 12:
                self.selected = name
                break
        if self.selected is None:
            for i in range(len(self.layout["objects"]) - 1, -1, -1):
                _, ox, oy, a, b, _ = self.layout["objects"][i]
                if abs(x - ox) <= max(a / 2, 6 / self.zoom) and abs(y - oy) <= max(b / 2, 6 / self.zoom):
                    self.selected = i
                    break
        if self.selected is not None:
            px, py = (self.layout[self.selected][:2] if isinstance(self.selected, str)
                      else self.layout["objects"][self.selected][1:3])
            self.drag = ("item", px - x, py - y, e.x, e.y)
        self.fill_size()
        self.draw_map()

    def map_move(self, e):
        if not (self.drag and self.drag[0] == "item"):
            return
        x, y = self.to_world(e.x, e.y)
        x, y = round(x + self.drag[1], 1), round(y + self.drag[2], 1)
        if isinstance(self.selected, str):
            self.layout[self.selected][:2] = [x, y]
        else:
            self.layout["objects"][self.selected][1:3] = [x, y]
        self.draw_map()

    def map_up(self, e):
        if self.drag and self.drag[0] == "item" and math.dist(self.drag[3:], (e.x, e.y)) > 2:
            self.commit()
        self.drag = None

    def commit(self):
        """Keep the edit only if the map is still valid."""
        try:
            validate(self.layout)
        except ValueError as ex:
            self.layout = json.loads(self.before)
            self.status.set(f"Change undone: {ex}")
            self.draw_map()
            return False
        self.changed()
        return True

    def delete_selected(self):
        if isinstance(self.selected, int) and self.selected < len(self.layout["objects"]):
            self.layout["objects"].pop(self.selected)
            self.selected = None
            self.changed()

    def apply_size(self):
        self.before = json.dumps(self.layout)
        try:
            if isinstance(self.selected, int):
                a, b, c = float(self.sw.get()), float(self.sd.get()), float(self.sh.get())
                self.layout["objects"][self.selected][3:] = [a, b, c]
            elif self.selected in ("start", "goal"):
                self.layout[self.selected][2] = float(self.sh.get())
            else:
                return
        except ValueError:
            self.status.set("Sizes must be numbers.")
            return
        self.commit()

    def resize(self):
        self.before = json.dumps(self.layout)
        try:
            self.layout["width"], self.layout["depth"] = float(self.ww.get()), float(self.wd.get())
        except ValueError:
            return
        if self.commit():
            self.fit()

    def new_city(self):
        if not messagebox.askyesno("New city", "Replace the current map with a random one?"):
            return
        try:
            w, d = float(self.ww.get()), float(self.wd.get())
            count, dist = int(self.count.get()), float(self.dist.get())
            layout = city(w, d, count, min(dist, w - 10))
            validate(layout)
        except ValueError as ex:
            messagebox.showerror("Cannot make that city", str(ex))
            return
        self.layout, self.selected = layout, "goal"
        self.changed()
        self.fit()

    def save_map(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialdir=HERE,
                                            filetypes=[("Map", "*.json")])
        if path:
            Path(path).write_text(json.dumps(self.layout, indent=2))

    def load_map(self):
        path = filedialog.askopenfilename(initialdir=HERE.parent, filetypes=[("Map", "*.json")])
        if not path:
            return
        try:
            layout = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            validate(layout)
        except (OSError, ValueError, KeyError, TypeError) as ex:
            messagebox.showerror("Cannot load map", str(ex))
            return
        self.layout, self.selected = layout, "goal"
        self.ww.set(str(int(layout["width"])))
        self.wd.set(str(int(layout["depth"])))
        self.changed()
        self.fit()

    def close(self):
        self.restart = None
        if self.proc is not None and self.proc.is_alive():
            self.stop()
            for _ in range(200):  # keep reading so the trainer can finish saving
                try:
                    if self.out.get(timeout=0.1)[0] == "done":
                        break
                except queue.Empty:
                    if not self.proc.is_alive():
                        break
            self.proc.join(timeout=10)
            if self.proc.is_alive():
                self.proc.terminate()
        self.root.destroy()


def main():
    mp.freeze_support()
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
