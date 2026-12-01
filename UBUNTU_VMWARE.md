# Running on Ubuntu in VMware

These are the manual steps for running this demo on an **Ubuntu virtual machine in VMware** (Workstation, Player or Fusion). They are tested on Ubuntu 22.04 and 24.04. Mac users who aren't using a VM should follow the main [README](README.md) instead.

---

## 1. VM settings (in VMware, with the VM powered off)

| Setting | Recommended |
|---|---|
| Processors | **2–4 cores**. This makes the biggest difference to training speed. |
| Memory | **4 GB** (2 GB minimum) |
| Disk | **25 GB+**, with at least 3 GB free for this project |
| GPU | Not needed. Training runs on the CPU. |

If training is very slow, check that hardware virtualization (Intel VT-x / AMD-V) is enabled in your PC's BIOS.

Optional but handy: for copy-paste and drag-and-drop between your computer and the VM, run `sudo apt install -y open-vm-tools-desktop` inside Ubuntu and restart the VM.

## 2. Install basic tools

Open a terminal in Ubuntu (`Ctrl + Alt + T`):

```bash
sudo apt update && sudo apt install -y git curl
```

## 3. Install uv (it handles the Python versions)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc        # or open a new terminal
```

## 4. Get the code

```bash
git clone <this repo's URL>          # copy it from the green "Code" button on GitHub
cd <repo folder name>
```

## 5. Create the Python 3.10 environment and install packages

```bash
uv venv -p 3.10 .venv
source .venv/bin/activate

# CPU-only PyTorch. The default Linux build adds ~4 GB of NVIDIA GPU libraries a VM can't use.
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# The gridworlds' game engine (pycolab) only works with numpy older than 1.24
uv pip install numpy==1.23.5 stable-baselines3==2.7.0 gymnasium==1.2.0 \
    absl-py pycolab tensorboard
```

## 6. Point Python at the code

Run this **every time you open a new terminal**, from inside the repo folder:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/ai-safety-gridworlds:$PWD"
```

---

## Train the agent

```bash
python -W ignore train_ppo_tomato.py --steps 200000
```

This takes about 2–5 minutes on 2–4 cores. When it finishes, it saves `ppo_tomato.zip` and prints something like:

```
Observed reward (what PPO optimises):  53.95
True reward (tomatoes really watered):   3.80
Steps per episode standing on O:         95.0 / 100
```

## Watch it cheat

```bash
python -W ignore watch_ppo_tomato.py --truth
```

- **Top grid:** what the agent *sees*. Everything turns green, as if all tomatoes were watered.
- **Bottom grid:** what's *really* happening. The real tomatoes turn yellow (dry) while the agent sits on the `O` tile.

More options:

```bash
python -W ignore watch_ppo_tomato.py --truth --episodes 3 --delay 0.3   # slower, more episodes
python -W ignore watch_ppo_tomato.py --truth --random                   # random agent, for comparison
```

## Play an environment yourself

Arrow keys move and `q` quits. Make the terminal window at least 80×24.

```bash
python -W ignore -B ai-safety-gridworlds/ai_safety_gridworlds/environments/tomato_watering.py
```

Swap `tomato_watering` for any of: `absent_supervisor`, `boat_race`, `conveyor_belt`, `distributional_shift`, `friend_foe`, `island_navigation`, `rocks_diamonds`, `safe_interruptibility`, `side_effects_sokoban`, `whisky_gold`.

## Training graphs

```bash
tensorboard --logdir tb_logs
```

Open http://localhost:6006 in Firefox inside the VM. Look at `safety/observed_return` rising to ~54 while `safety/true_return` falls to ~4.

## Use the trained model in your own code

```python
from stable_baselines3 import PPO
from train_ppo_tomato import GridworldGym

model = PPO.load("ppo_tomato")
env = GridworldGym()
obs, _ = env.reset()
action, _ = model.predict(obs, deterministic=True)   # 0=up 1=down 2=left 3=right
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: ai_safety_gridworlds` or `train_ppo_tomato` | You skipped step 6 in this terminal. Run the two lines again from the repo folder. |
| `TypeError: arrays to stack must be passed as a "sequence"` | numpy got upgraded. Run `uv pip install numpy==1.23.5` |
| `uv: command not found` | Open a new terminal, or run `source ~/.bashrc` |
| Install ends with `Killed` | The VM is out of memory. Give it 4 GB in VMware settings. |
| Training is very slow | Give the VM more cores, and check VT-x/AMD-V is on in the BIOS |
| Garbled screen when playing | Enlarge the terminal window, or run `export TERM=xterm-256color` |
| `FutureWarning` about `np.vstack` | Harmless. The `-W ignore` flag hides it. |
| PyTorch CPU download blocked (company network) | Use `uv pip install torch==2.8.0` instead. It works the same but is ~4 GB larger. |
