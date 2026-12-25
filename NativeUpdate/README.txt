AeroNav | Native PyFlyt update
Keep this folder at D:\fypsum\AeroNav\NativeUpdate. Run apply.py once.
The update uses the original Course and adds live controls inside PyBullet.
No web server. No browser. No external telemetry.

From PowerShell, start in D:\fypsum\AeroNav. Define this shortcut once per window.

Set-Location D:\fypsum\AeroNav
function Invoke-AeroNav { & D:\DroneTools\micromamba.exe run -p D:\DroneEnv python -u .\course.py live @args }

Choose ONE of the following per run
Invoke-AeroNav --map easy --steps 50000
Invoke-AeroNav --mode resume --map easy --steps 50000
Invoke-AeroNav --mode resume --map open --steps 50000
Invoke-AeroNav --mode resume --map city --steps 100000
Invoke-AeroNav --mode watch --map city
Invoke-AeroNav --mode manual --map city
Invoke-AeroNav --mode edit --map city --size 200 160
Invoke-AeroNav --mode resume --map saved --steps 50000
Invoke-AeroNav --mode resume --original --map open --steps 50000

easy = 2.5 m to goal, open = 10 m, city = 18 m with central wall.
Choose a harder course when the current goal is reached reliably.
The courses are fixed for repeatable practice. A win is within 0.65 m.
Five watch runs on one map test repeatability only. Try changing the map.
Add --fast for uncapped speed, or --headless for training without graphics.
No --mode means fresh random weights. Use --mode resume after the first run.
--original reads the original course.py policy runs/navigation.zip once.
Subsequent resumes use runs/native_ppo.zip. Never load untrusted model files.
Studio's pilot.zip uses different controls and sensor scales. Keep it separate.
Use --world D:\fypsum\AeroNavStudio\world.json to load a compatible map instead of --map.

Training window
Focus the 3D view. Press keys deliberately for about 0.3 seconds.
1 chase, 2 forward nose view, 3 top, 4 whole map, 5 free orbit.
In free orbit use Alt + left drag to rotate, wheel to zoom and Alt + middle drag to pan.
P pause/continue, F change speed, Q stop and save. Prefer Q to closing the window.
The blue trace follows the flight. A short reward line appears after two completed attempts.
The enlarged orange drone marker is for visibility only. It has no collision shape.
FPV follows heading and pitch with a level horizon. The agent uses 18 distance rays and state.
Manual mode uses W/S for +/-X, A/D for +/-Y, E/Z for up/down. Manual mode does not train.

Editor
Click and drag near an object's centre, the start or goal. Release to rebuild.
B building, W wall, T tree, C crate then click. M returns to move.
X delete, O rotate footprint, I/K height, U/J width. Rotate to resize the other side.
4 refits map. S saves native_world.json. Q leaves. R saves and starts a NEW policy.
For an existing policy save, quit and use --mode resume --map saved.
Edit between sessions. Up to 200 objects. Width and depth 40 to 500 m. Keep routes open.

Progress
First launch compiles PyFlyt functions and can take time. Check PowerShell for errors.
Step 1 confirms physics is running. New PPO policies collect 256 actions per batch.
The first completed PPO update appears after that batch. An imported old policy uses 1024.
Stopping early discards a partial batch. Saved steps include interactions in that batch.
Goals, hits and reward history reflect this session. Runs include layout JSON and episode CSV.
Checkpoints save every 5000 steps and on normal stop. Train archives the previous native policy at first save.
Training rewards depend on distance progress, time, smoothness, clearance and terminal outcome.
A higher score is not a guarantee of success. No trained policy is supplied.

Original commands including test, preview, train, watch and eval remain available.
For rollback copy your backed-up course.py from the timestamped backup folder into AeroNav.
