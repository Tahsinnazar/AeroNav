AeroNav Dashboard
=================
Drones, cameras, map editor and training charts in one desktop window.
Uses the same PyFlyt engine, observations, actions and reward as course.py.

INSTALL (PowerShell, one line at a time)
  git clone https://github.com/Tahsinnazar/AeroNav.git
  Set-Location .\AeroNav\AeroNavDashboard
  micromamba run -n aeronav python -u dashboard.py

If you already use the local environment from this machine:
  Set-Location D:\fypsum\AeroNav\AeroNavDashboard
  D:\DroneTools\micromamba.exe run -p D:\DroneEnv python -u dashboard.py

EVERY TIME AFTER THAT
  Set-Location .\AeroNav\AeroNavDashboard
  micromamba run -n aeronav python -u dashboard.py

The OpenMP fix (KMP_DUPLICATE_LIB_OK) is already set inside the program.

TOP BAR
  World          Separate copies: each drone has its own copy of the map (faster).
                 Shared world: all drones share one map and can hit each other.
  Drones         1 to 8 (16 in Shared world). Changing it during a run saves and
                 restarts with the new number; the charts start again.
  Train          Continues your saved model (runs\native_ppo.zip).
  Discount γ     0.995 values far goals more than 0.99 (PPO). Compare both.
  Watch          Flies the saved model without learning.
  Stop and save  Always use this before closing (closing the window also saves).
  Grow distance  The target starts near and moves farther as the drones succeed,
                 until it reaches your GOAL.
  New model      Start from zero. The old model is backed up first.
  Real time      Slow down to watch. Off is fastest.

FIND ROUTE (learning off; needs a trained model)
  Drones search for the GOAL, fly back to rarely visited places and explore on
  (Go-Explore idea). The shortest successful path is kept, cleaned of detours and
  flown as 4 m hops (PRM-RL idea). The white dashed line on the map is that route.
  Share routes ON  = all drones use one memory.   OFF = each drone has its own.
  "Training steps" is the search budget. The route is saved in runs\route.json and
  is cleared when the map changes.
  Watch with "uses saved route" ticked follows it; unticked flies straight (baseline).

TESTED (on Linux, not on your laptop)
  Wall between start and goal (30 m): flying straight 0 of 20; with a found route
  Watch 20 of 20. Sharing ON vs OFF made little difference on this map.
  Crowded city maps (40 m or more): no route was found. This does not work yet.

EXPERIMENT FOR YOUR REPORT
  Same map, Find route with sharing ON, note the Result line. Repeat with OFF.
  Do this on at least 3 maps. CSV logs are in the runs folder.

MAP (bottom left)
  Drag GOAL, START or any object. This works during training too.
  Pick Building / Tree / Wall / Crate, then click to add one.
  Select an object, change Width / Depth / Height, press Apply size.
  Delete key removes the selected object.
  Wheel zooms, right-drag moves the map, "Fit map" shows the whole world.
  World W / D + Resize changes the world size (40 to 1000 m).
  New city makes a random map (up to 600 obstacles, goal distance you choose).
  Moving something while training restarts the current attempts.

CAMERAS
  Chase: drag to rotate, wheel to zoom. Zoom all the way in to go inside the drone.
  Inside drone: view from the drone's nose.
  Overview / Top: drag and wheel to move away from the drone.
  Double-click a view to enlarge it, double-click again to go back.
  Click a drone on the map to make the cameras follow it.

READING THE SCREEN
  Small coloured ball = that drone's practice target (same colour as the drone).
  Big green ball with a pole = your GOAL. It only moves when you drag it.
  Practice targets appear in all directions, so the drone learns to steer anywhere.
  GOAL on the map = the final destination.
  "Target now" = current training distance.
  Every finished attempt is also printed in the PowerShell window.
  Logs of every attempt are saved in the runs folder as CSV.

LIMITS
  The drone senses 5 m around itself, so it can get stuck behind large obstacles.
  Far goals in crowded maps need much more training.
