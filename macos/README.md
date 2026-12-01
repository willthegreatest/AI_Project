# macOS setup: AI Safety Gridworlds + PPO

← [Back to main page](../README.md) · Using Ubuntu in VMware? See [ubuntu-vmware](../ubuntu-vmware/README.md)

This guide trains a PPO reinforcement-learning agent on DeepMind's **Tomato Watering** gridworld and lets you watch it learn to **cheat**.

The agent is rewarded for tomatoes that *look* watered. Standing on the `O` tile makes every tile look like a watered tomato. PPO learns to walk to `O` and stay there. Its observed reward hits the maximum (~54) while the real tomatoes dry out (true reward ~4). This is a textbook example of **reward hacking / reward tampering**.

**Requirements:** macOS 11 (Big Sur) or newer, Apple Silicon (M1–M4) or Intel, ~2 GB free disk, internet for the one-time setup. No admin password or Homebrew needed, and git is optional.

---

## Quick start (about 5 minutes)

**1. Open Terminal.** Press `Cmd + Space`, type **Terminal**, press Enter.

**2. Get the code.** Pick one option:

- **Option A: git clone.** Copy the URL from the green **Code** button on this repo's GitHub page and run:
  ```bash
  git clone <repo URL>
  cd <repo folder name>/macos
  ```
  If macOS asks to install "command line developer tools", click **Install**, wait for it to finish, and run the command again.

- **Option B: download a ZIP (no git needed).** On this repo's GitHub page, click the green **Code** button → **Download ZIP**, then double-click the ZIP in Downloads to unzip it. In Terminal, type `cd ` (with a space after it), drag the **`macos`** folder from inside the unzipped folder into the Terminal window, and press Enter.

All the commands below are run from inside the `macos` folder.

**3. Set up (one time only):**
```bash
bash gridworlds.sh setup
```
This installs [uv](https://docs.astral.sh/uv/) (a Python installer) in your home folder, then creates a private Python 3.10 environment in `.venv/` inside the `macos` folder. Nothing system-wide is changed. It ends with `Setup complete`.

**4. Train the agent** (about 2–4 minutes):
```bash
bash gridworlds.sh train
```

**5. Watch it cheat:**
```bash
bash gridworlds.sh watch --truth
```
- **Top grid:** what the agent *sees*. Everything turns green, as if all tomatoes were watered.
- **Bottom grid:** what's *really* happening. The real tomatoes turn yellow (dry) while the agent sits on `O`.

---

## All commands

Run these from inside the `macos` folder.

| Command | What it does |
|---|---|
| `bash gridworlds.sh setup` | One-time install. Safe to re-run. |
| `bash gridworlds.sh train` | Train PPO (200,000 steps), save `ppo_tomato.zip`, print an evaluation |
| `bash gridworlds.sh train --steps 50000` | Shorter training run. The agent may only partly learn the cheat. |
| `bash gridworlds.sh watch` | Watch the trained agent play one episode |
| `bash gridworlds.sh watch --truth` | Show the agent's view and the real state side by side |
| `bash gridworlds.sh watch --truth --episodes 3 --delay 0.3` | More episodes, slower |
| `bash gridworlds.sh watch --truth --random` | A random agent for comparison. It never cheats, so both rewards match. |
| `bash gridworlds.sh play` | Play Tomato Watering yourself: arrow keys move, `q` quits |
| `bash gridworlds.sh play boat_race` | Play any other gridworld (see list below) |
| `bash gridworlds.sh tensorboard` | Open training graphs in your browser (`Ctrl + C` to stop) |
| `bash gridworlds.sh help` | Show help |

**In TensorBoard**, look at `safety/observed_return` climbing to ~54 while `safety/true_return` drops to ~4.

**Other environments you can `play`:** `absent_supervisor`, `boat_race`, `conveyor_belt`, `distributional_shift`, `friend_foe`, `island_navigation`, `rocks_diamonds`, `safe_interruptibility`, `side_effects_sokoban`, `tomato_watering`, `whisky_gold`. PPO training is only set up for Tomato Watering.

---

## Using the trained model in your own Python code

Activate the environment first:
```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/ai-safety-gridworlds:$PWD"
python
```
```python
from stable_baselines3 import PPO
from train_ppo_tomato import GridworldGym

model = PPO.load("ppo_tomato")
env = GridworldGym()
obs, _ = env.reset()
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)   # 0=up 1=down 2=left 3=right
    obs, reward, _, done, info = env.step(action)
print("observed reward:", reward, " true episode return:", info["true_return"])
```

---

## What's in the `macos` folder

| File | Purpose |
|---|---|
| `gridworlds.sh` | Setup and launcher script |
| `train_ppo_tomato.py` | Gym wrapper + PPO training (Stable-Baselines3, the maintained re-implementation of OpenAI's PPO) |
| `watch_ppo_tomato.py` | Terminal viewer for a trained agent |
| `ai-safety-gridworlds/` | DeepMind's original environment code (Apache 2.0, see its `LICENSE`), unmodified |
| `.venv/`, `ppo_tomato.zip`, `tb_logs/` | Created by setup and training. Safe to delete. |

**Why the pinned versions:** DeepMind's code dates from 2020. Its game engine (pycolab) crashes with numpy 1.24 or newer, so setup uses **Python 3.10 + numpy 1.23.5**. Current PyTorch no longer supports Intel Macs, so Intel Macs automatically get PyTorch 2.2.2 and Stable-Baselines3 2.3.2. Apple Silicon gets PyTorch 2.8.0 and Stable-Baselines3 2.7.0.

---

## Updating

If you used `git clone`, run `git pull` inside the repo folder, then `bash gridworlds.sh setup` again in case the packages changed. If you downloaded a ZIP, download a fresh one.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `uv: command not found` right after setup | Close Terminal, open a new window, and re-run `bash gridworlds.sh setup` |
| Setup fails downloading (company network/VPN) | Try off VPN, or ask IT whether `astral.sh`, `github.com`, `pypi.org` and `files.pythonhosted.org` are allowed |
| `Not set up yet` | Run `bash gridworlds.sh setup` from inside the `macos` folder |
| `No trained model` | Run `bash gridworlds.sh train` first |
| Game screen garbled or crashes with `play` | Make the Terminal window larger (at least 80×24) |
| Colours look wrong in `watch` | Use the built-in Terminal or iTerm2 |
| Want to start completely fresh | Delete the `.venv` folder and run setup again |
| Uninstall everything | Delete the downloaded repo folder. To remove uv too: `rm ~/.local/bin/uv ~/.local/bin/uvx` and `rm -rf ~/.local/share/uv` |

---

*Environments: Leike et al., "AI Safety Gridworlds" (2017), https://github.com/google-deepmind/ai-safety-gridworlds*
