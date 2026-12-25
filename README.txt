AeroNav | PyFlyt 0.30.0 | Windows PowerShell
Extract the files directly into D:\fypsum\AeroNav.
Run these lines in PowerShell. Use the same environment as PyFlyt.

Set-Location D:\fypsum
function Invoke-DronePython { & D:\DroneTools\micromamba.exe run -p D:\DroneEnv python @args }
Invoke-DronePython .\AeroNav\course.py test
Invoke-DronePython .\AeroNav\course.py preview

Press Ctrl+C in PowerShell to stop the hover preview. In a new PowerShell window repeat the Set-Location and function lines.

One-time training dependencies
Invoke-DronePython -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu --timeout 120 --resume-retries 15
Invoke-DronePython -m pip install stable-baselines3==2.9.2 --timeout 120 --resume-retries 15

Choose ONE training command. The first shows live training. The second runs faster without graphics.
Invoke-DronePython .\AeroNav\course.py train --steps 100000 --live
Invoke-DronePython .\AeroNav\course.py train --steps 100000

Watch and measure
Invoke-DronePython .\AeroNav\course.py watch --episodes 5
Invoke-DronePython .\AeroNav\course.py eval --episodes 20

The blue pad marks the start. Fly within 0.65 m of the green sphere. Contact, leaving the flight area or reaching 220 actions ends an attempt. The wall blocks straight flight. Positions vary slightly across training and evaluation. Evaluation repeats a separate set of seeds.

PPO starts with random weights. It learns 3-D velocity commands using relative goal position, velocity, attitude, previous action and 18 range readings. PyFlyt stabilizes the drone. No demonstration or pretrained checkpoint is included. This is a simulated navigation experiment only.

Each training command adds steps, rounded up to a full 1024-step rollout. A checkpoint is saved every 5000 steps and on normal completion. Rerunning loads runs\navigation.zip with its optimizer and starts a new episode. Partial rollouts are not restored. Avoid running two training jobs at once. To start fresh again, move the whole runs folder to a new backup location first.

runs\episodes.csv records steps, outcome, reward and remaining distance. Judge performance by goals reached on evaluation runs. There is no guaranteed training budget for success.
