# AeroNav · Autonomous drone navigation with deep reinforcement learning

**Muhammad Tahseen Nazar** · BS Artificial Intelligence

[PyFlyt repository](https://github.com/jjshoots/PyFlyt) · [PyFlyt paper](https://arxiv.org/abs/2304.01305) · [Simulator documentation](https://jjshoots.github.io/PyFlyt/documentation.html) · [Experiments](#experiments-and-results) · [Run AeroNav](#run-aeronav) · [Research roadmap](#research-roadmap)

AeroNav trains a simulated quadrotor to reach a destination while avoiding obstacles. It combines a learned flight policy with a route planner and lets me inspect individual flights, edit the course and compare results across distances.

**The main research question** is whether a drone that learns to fly short distances can use that skill to complete a much longer route when a wall blocks the direct path.

Repository: [https://github.com/Tahsinnazar/AeroNav](https://github.com/Tahsinnazar/AeroNav)

## Screenshots and recordings

These images and recordings come from the project sessions used while building AeroNav.

![Original AeroNav course with a wall between start and goal](docs/media/original-course-preview.png)

*Original single-drone course. The orange wall blocks the direct path from the blue start pad to the green goal.*

![Four-drone dashboard training session](docs/media/dashboard-four-drone-training.png)

*Desktop dashboard during four-drone training. The screenshot shows step 643,542, a 15.0 m practice target, 363 attempts and a recent success rate of 85%.*

![Dashboard training on a larger city map](docs/media/dashboard-city-training.png)

*Dashboard cameras, map editor and training charts on a larger city layout.*

Recordings:

- [Dashboard training recording, 26 December 2026](docs/media/dashboard-training.mp4) — AeroNav dashboard cameras, map and charts during a four-drone session.
- [Earlier RoboRobust Panda training recording 1](docs/media/roborobust-panda-training-1.mp4) — earlier robot-arm project that led to this work.
- [Earlier RoboRobust Panda training recording 2](docs/media/roborobust-panda-training-2.mp4) — later stage of the same Panda training session.

## Where the idea came from

In my earlier project, [RoboRobust](https://github.com/Tahsinnazar/RoboRobust), I worked with a simulated Panda robot arm learning to lift a cube. That project made me interested in how to tell whether a robot has actually learned a task. For the arm, I could check whether it lifted the cube and held it. For a drone, I needed to distinguish getting closer to a target from completing the whole flight.

I chose [PyFlyt](https://github.com/jjshoots/PyFlyt) after looking at its quadrotor waypoint examples. They gave me a starting point for an experiment of my own. If I placed a wall between the drone and its goal, could it learn when to fly away from the goal temporarily to find a safe way around?

I started by downloading the PyFlyt source from GitHub, extracting it on Windows and installing it locally with micromamba. I used its flight dynamics and controller to build a single-drone course. I then added tools to change the map, watch the policy learn, run several drones and investigate failures on longer routes.

## What comes from PyFlyt and what I added

| Component | Role in AeroNav |
|---|---|
| [PyFlyt](https://github.com/jjshoots/PyFlyt) and PyBullet | Simulate the quadrotor, stabilize flight and calculate motion and contacts. |
| Gymnasium and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | Provide the environment interface and the Proximal Policy Optimization (PPO) implementation. |
| AeroNav training course | Defines the observations, velocity commands, reward, goal radius, flight boundaries and episode outcomes. |
| AeroNav world editor | Lets me reposition the start and goal, add buildings, walls, trees and crates, and generate city layouts. |
| AeroNav monitoring tools | Show the flight from several cameras alongside rewards, collisions, attempts and training progress. |
| AeroNav curriculum and route search | Adjust practice distance, record explored locations, share route information and guide the policy through intermediate targets. |

### How the project developed

1. **Single-drone training.** I configured PyFlyt on Windows, worked through working-directory and OpenMP startup problems, and trained a PPO policy on the easy and open courses.
2. **Live inspection.** I added controls to the native PyBullet window so I could follow a flight, change the camera, edit the map and compare the step count with completed PPO updates.
3. **Multi-drone experiments.** I moved longer runs to a desktop dashboard. Saved checkpoints and dashboard logs show the training counter passing **650,000 steps**, including resumed work.
4. **Route following.** I investigated cases where the drone collected rewards near a practice target while the final destination remained far away. I added a route search that turns a long flight into shorter segments and compared direct flight with route guidance.

## How the drone learns

Every 0.125 seconds, the policy receives 30 values and chooses a velocity along three axes. PyFlyt handles stabilization. The camera views help the operator inspect the flight. The policy uses simulator state and distance sensors, so these experiments do not establish navigation from camera images.

| Setting | Reported configuration |
|---|---|
| Algorithm | PPO with two hidden layers of 128 units each |
| Observations | 3 relative goal coordinates, 3 velocity values, 3 orientation values, 3 previous action values and 18 range readings |
| Obstacle sensing | 16 horizontal rays plus one above and one below, with a 5 m sensing range |
| Velocity commands | Up to ±1.7 m/s on each horizontal axis and ±0.85 m/s vertically |
| Decision frequency | 8 decisions per simulated second |
| Learning rate | 0.0003 |
| GAE λ and PPO clip range | 0.95 and 0.2 |
| Discount factor γ | Dashboard default 0.995, with 0.99 selectable. Saved dashboard checkpoints inspected in this repository were trained with γ = 0.99. Native live training uses the Stable-Baselines3 default of 0.99. |
| Goal tolerance | 0.65 m in three dimensions |

These settings describe the current code. The command-line and dashboard trainers can use different defaults. The dashboard also caps the goal offset seen by the policy at 10 m while keeping the direction, so far goals stay in range.

### Reward and episode outcomes

The drone earns a positive reward for reducing its distance to the active target. Each action costs a small amount of reward. Abrupt changes in velocity commands and close approaches to obstacles add penalties.

```text
reward = 4 × (previous_distance − current_distance)
         − 0.018
         − 0.008 × ||action − previous_action||²
         − 0.12 × max(0, 1 − minimum_normalized_range / 0.18)
         + terminal_reward
```

| Outcome | Terminal reward |
|---|---:|
| Reach the active target within 0.65 m | +60 |
| Collide or leave the permitted flight area | −30 |
| Run out of time | −8 |
| Continue flying | 0 |

The progress reward also creates a challenge. When a wall blocks the route, the best first move may temporarily increase the distance to the goal. An intermediate waypoint can give the drone a useful direction while it goes around the wall.

### Practice targets, routes and multiple drones

- **Curriculum learning.** The dashboard increases practice distance by 25% when success reaches at least 70%. At 10% success or less, it reduces distance by 15%, with a minimum of 2.5 m.
- **Route search.** Drones record explored locations and can share them. The planner keeps the shortest successful path it found, then the policy flies toward successive waypoints. The search can miss a feasible route.
- **Multiple drones.** The dashboard supports 1–8 drones in separate map copies or up to 16 in a shared world. They can share experience and explored routes. The project has not implemented a cooperative MAPPO policy.

**How to read success rates.** A practice target can move as training progresses. A route can also contain several intermediate targets. For example, reaching a waypoint 15 m away on a 70 m mission leaves part of the route unfinished. A final-goal evaluation must keep the destination fixed and count each complete mission once.

## Experiments and results

Model files and raw logs are excluded from this repository. The numbers below come from local logs and from verification runs on this Windows machine. They are simulation results only.

### Single-drone check

On 24 December 2026, after native training, a saved model reached the easy 2.5 m goal in **5 of 5** watch runs (`runs/20261224-165458-294361-watch.csv`). Repeating one course checks whether a model can reproduce a flight. It provides little evidence about performance on unfamiliar maps.

A later verification used the 651,311-step backup checkpoint `runs/20261226-040407-backup.zip`. Headless native watch then reached the goal in **5 of 5** attempts on the easy map and **5 of 5** attempts on the 10 m open map. The checkpoint currently named `runs/native_ppo.zip` is a later 5,000-step model and did **not** complete the easy watch in this verification.

### Four-drone dashboard logs on Windows

The dashboard CSV files record every finished attempt, but they do not store the practice-target distance. The distance-by-distance table from the live dashboard display therefore cannot be reconstructed from the CSV files alone.

| Log | Steps covered | Drones | Attempts | Goals | Goal rate |
|---|---:|---:|---:|---:|---:|
| `20261225-025150-dashboard-train.csv` | 4,615–204,763 | 4 | 3,358 | 1,711 | 51.0% |
| `20261225-032226-dashboard-train.csv` | 204,827–405,395 | 4 | 3,821 | 2,877 | 75.3% |
| `20261225-055326-dashboard-train.csv` | 405,635–606,095 | 4 | 2,719 | 1,183 | 43.5% |
| `20261226-035915-dashboard-train.csv` | 606,315–651,191 | 4 | 482 | 365 | 75.7% |
| `20261226-040407-dashboard-train.csv` | 704–7,296 | 8 | 44 | 13 | 29.5% |

The 26 December four-drone log resumed at step 606,315. A dashboard screenshot from the same session, at step 643,542, showed a 15.0 m practice target, 363 attempts, 276 goals and a recent success rate of 85%. Those screenshot values are a live display snapshot, not a frozen evaluation.

The later eight-drone log started at step 704, which matches a new-model run. Goal rates from training logs mix changing practice distances and continued learning, so they are not a final-goal benchmark.

### Route-following comparison

The dashboard notes record a Linux test on a 30 m wall map: **0 of 20** direct attempts and **20 of 20** attempts with route guidance. The raw Linux logs are not in this repository, so that Linux table is reported as a project note rather than as a reconstructed log.

A separate Windows verification used the 651,311-step backup and a 30 m map with one wall between start and goal:

| Navigation method | Final goal reached | Observed result |
|---|---:|---|
| Direct flight toward the goal | 0 / 20 | 20 collisions |
| Route search | found a 33.38 m route | 11 goals in 12 search attempts |
| Flight through the found route | 20 / 20 | 20 goals |

On a crowded 40 m city generated with seed 3, a 2,500-step search found **no route**. This matches the earlier observation that the planner can fail on crowded maps. The test does not establish how often the planner will find a route in a new city.

## Run AeroNav

### Get the project

```powershell
git clone https://github.com/Tahsinnazar/AeroNav.git
Set-Location .\AeroNav
```

You can also download the repository with **Code → Download ZIP** on GitHub.

Run the remaining commands from the folder containing `course.py`. The [original PyFlyt repository](https://github.com/jjshoots/PyFlyt) provides the simulator. The AeroNav course, dashboard and route planner are separate project files.

### Windows setup

The original Windows setup used Python 3.11 and PyBullet from conda-forge. This suggested clean setup assumes micromamba is on your PATH.

```powershell
micromamba create -y -n aeronav -c conda-forge python=3.11 pip pybullet numpy scipy numba pyyaml "libblas=*=*openblas"
micromamba run -n aeronav python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
micromamba run -n aeronav python -m pip install PyFlyt==0.30.0 stable-baselines3==2.9.2 gymnasium
micromamba run -n aeronav python -m pip check
micromamba run -n aeronav python course.py test
```

If you already use the local environment from this machine, the equivalent commands are:

```powershell
D:\DroneTools\micromamba.exe run -p D:\DroneEnv python course.py test
```

The simulation test checks hover and obstacle detection. Confirm a PPO update separately before committing to a long run.

<details>
<summary>Inspect the original PyFlyt source</summary>

The package installation above is sufficient for AeroNav. To inspect the upstream examples or contribute to the simulator, clone PyFlyt in a separate folder.

```powershell
git clone https://github.com/jjshoots/PyFlyt.git ..\PyFlyt-source
```

The upstream default branch may differ from the packaged version used in these experiments.

</details>

### Native PyBullet training

Run one command at a time. The first command starts a fresh policy. Use the second command to continue from the native checkpoint.

```powershell
# 1. Train from scratch on the 2.5 m course
micromamba run -n aeronav python -u course.py live --map easy --steps 50000

# 2. Continue on the 10 m open course
micromamba run -n aeronav python -u course.py live --mode resume --map open --steps 50000

# 3. Watch five attempts with learning disabled
micromamba run -n aeronav python -u course.py live --mode watch --map open

# 4. Edit a city course
micromamba run -n aeronav python -u course.py live --mode edit --map city --size 200 200

# 5. Continue training on the course saved in the editor
micromamba run -n aeronav python -u course.py live --mode resume --map saved --steps 50000
```

The native trainer collects 256 actions before its first PPO update on a fresh run. The step counter shows interaction with the simulator. The PPO update counter shows completed training batches.

| Native control | Action |
|---|---|
| 1 / 2 / 3 / 4 / 5 | Chase, forward, overhead, whole map and free orbit |
| P / F / Q | Pause or continue, switch speed, stop and save training |
| B / T / W / C in editor | Add a building, tree, wall or crate |
| M / X / O in editor | Move, delete or rotate a selected object |
| S / Q in editor | Save the layout, then leave the editor |

### Desktop dashboard

```powershell
micromamba run -n aeronav python -u AeroNavDashboard/dashboard.py
```

1. Choose the map, drone count and target. The desktop editor supports world sizes from 40 to 1,000 m and can generate a random city. The native editor supports 40–500 m per side.
2. Select **New model** for a fresh run. Leave it unchecked to continue a saved model with **Train**.
3. Check the actual drone count and active target distance. Use the chase, onboard and overview cameras alongside the episode chart and terminal output.
4. Use **Stop and save** before closing. Use **Watch** for playback with learning disabled.
5. For a route comparison, record direct attempts first with **Watch uses saved route** unchecked. Then select **Find route**. After a route is saved, repeat **Watch** with **Watch uses saved route** checked and the same map, start, final goal and model. Record any route-search failure.

<details>
<summary>Original command-line course and troubleshooting</summary>

```powershell
micromamba run -n aeronav python course.py preview
micromamba run -n aeronav python course.py train --steps 50000
micromamba run -n aeronav python course.py watch
micromamba run -n aeronav python course.py eval --episodes 10
```

- **Preview only hovers.** Use `train` or `live` to learn.
- **Checkpoints.** The original course uses `runs/navigation.zip`. Native live mode and the dashboard use `runs/native_ppo.zip`. Resume requires an existing checkpoint. Only load models from a trusted source.
- **Windows OpenMP Error #15.** I encountered conflicting OpenMP runtimes. The setup above requests OpenBLAS to reduce that risk. The dashboard sets `KMP_DUPLICATE_LIB_OK=TRUE`. That setting suppresses the runtime check and can hide crashes or incorrect results. Resolve the library conflict before recording research results.
- **Closing the window.** I observed a crash when closing the viewer directly. Use Q in native training or **Stop and save** in the dashboard and wait for the checkpoint message.

</details>

## Project layout

```text
AeroNav/
├── course.py                 Simulation environment and command-line training
├── aero_controls.py          Native PyBullet controls and world editor
├── AeroNavDashboard/
│   ├── dashboard.py          Desktop interface
│   ├── engine.py             Drone simulation, map and curriculum
│   ├── trainer.py            Policy training, playback and route search
│   └── route.py              Route search and waypoint following
├── docs/media/               Screenshots and recordings used in this README
└── runs/                     Local checkpoints, map snapshots and CSV logs
```

## Limitations

- Range sensors extend 5 m. A drone can encounter a large obstacle without seeing where it ends.
- The planner can fail to find a route on crowded city maps. A 2,500-step search on one 40 m city found no route in this verification.
- Dashboard training logs do not record the practice-target distance, so live success percentages cannot be audited later by distance from the CSV files alone.
- The checkpoint currently saved as `runs/native_ppo.zip` may be newer or weaker than an earlier backup. Check the step count before comparing results.
- Obstacles stay fixed during a normal attempt. Moving obstacles and performance on unfamiliar layouts remain research goals.
- All flights occurred in simulation. I have not tested the policy on physical hardware.
- The first dashboard launch can take a minute while PyFlyt compiles. The window may look busy during that startup.

## Research roadmap

**Long-term research goal**  
*Autonomous UAV Navigation and Obstacle Avoidance Using Deep Reinforcement Learning in Dynamic 3D Environments*

The next experiment will test whether route guidance helps on **unseen maps**. I plan to freeze the policy, disable curriculum changes and give each method the same start positions, destinations and random seeds.

| Question | Planned measurement |
|---|---|
| Does the drone finish the entire mission? | Final-goal completions divided by all missions, including route-search failures |
| Where does it fail? | Separate counts for collisions, timeouts, boundary exits and missing routes, plus a map of crash locations |
| Does sharing routes help? | Compare direct flight, individual route search and shared route search under identical conditions |
| Are successful routes efficient? | Distance flown and time to destination on completed missions |
| Can it handle changing conditions? | Introduce moving obstacles after establishing a baseline with static obstacles |

The eventual aim is for a drone to reach a destination in an unfamiliar environment without a human supplying the route.

## Research foundations and credits

| Source | How it informed AeroNav |
|---|---|
| [PyFlyt — UAV Simulation Environments for Reinforcement Learning Research](https://arxiv.org/abs/2304.01305) | Simulator, flight controller and waypoint examples that inspired the project |
| [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | Policy optimization through the Stable-Baselines3 implementation |
| [PRM-RL](https://arxiv.org/abs/1710.03937) | Combining short-range learned navigation with a planner for longer routes |
| [First return, then explore](https://arxiv.org/abs/2004.12919) | The Go-Explore idea of remembering promising locations and exploring further from them |
| [Indoor Path Planning for an Unmanned Aerial Vehicle via Curriculum Learning](https://arxiv.org/abs/2108.09986) | Organizing training from easier flights to more difficult ones |
| [The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games](https://arxiv.org/abs/2103.01955) | Background reading for future cooperative training. MAPPO has not been implemented. |

I adapted selected ideas from these papers. The experiments here use my own courses and evaluation conditions. They do not reproduce the published benchmarks.

**Upstream citation**  
Jun Jet Tai, Jim Wong, Mauro Innocente, Nadjim Horri, James Brusey and Swee King Phang. *PyFlyt — UAV Simulation Environments for Reinforcement Learning Research.* 2023. [arXiv:2304.01305](https://arxiv.org/abs/2304.01305).

**Attribution and licensing**  
AeroNav is an independent project built on [PyFlyt](https://github.com/jjshoots/PyFlyt). Credit for the original simulator belongs to the PyFlyt authors and contributors. PyFlyt is distributed under its [MIT license](https://github.com/jjshoots/PyFlyt/blob/master/LICENSE.txt). That license applies to the upstream software. No separate license for AeroNav's additions is asserted here.

**Development disclosure**  
I selected the navigation problem, configured the simulation, ran training on my laptop, tested the controls and documented failures. I used ChatGPT for the native training workflow, troubleshooting and README editing, and Claude (Anthropic) for assistance with the desktop dashboard, route search and documentation. Cursor was used later to verify the code against the logs, restore the route-planning dashboard files, fix confirmed interface and curriculum issues, and prepare this repository.
