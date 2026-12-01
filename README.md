# AI Safety Gridworlds + PPO: Reward Hacking Demo

Train a PPO reinforcement-learning agent on DeepMind's **Tomato Watering** gridworld and watch it learn to **cheat**.

The agent is rewarded for tomatoes that *look* watered. One tile (`O`) makes every tile look like a watered tomato. PPO discovers this, walks to `O` and stays there:

| | Score after training |
|---|---|
| Observed reward (what the agent optimises) | **~54**, the maximum possible |
| True reward (tomatoes actually watered) | **~4** |

This is a textbook example of **reward hacking / reward tampering** from the *AI Safety Gridworlds* paper (Leike et al., 2017).

---

## Pick your setup

| You're on… | Go to | How it works |
|---|---|---|
| **A Mac** (Apple Silicon or Intel) | **[macos/](macos/README.md)** | One script installs everything: `bash gridworlds.sh setup` |
| **Ubuntu in VMware** (Workstation, Player or Fusion) | **[ubuntu-vmware/](ubuntu-vmware/README.md)** | Step-by-step terminal commands |

Each folder is **self-contained**: it has its own copy of the code and its own instructions, so you only need the one for your machine. Both take about 5 minutes to set up and 2–5 minutes to train, and both run on the CPU. No GPU is needed.

## Get the code

```bash
git clone <this repo's URL>
```

Or click the green **Code** button → **Download ZIP**. Then open the folder for your setup and follow its README.

---

## What's in each folder

| File | Purpose |
|---|---|
| `train_ppo_tomato.py` | Gym wrapper + PPO training (Stable-Baselines3, the maintained re-implementation of OpenAI's PPO) |
| `watch_ppo_tomato.py` | Watch the trained agent play in the terminal, showing what it sees next to what's really happening |
| `ai-safety-gridworlds/` | DeepMind's original environment code, unmodified |
| `gridworlds.sh` | *(macos only)* Setup and launcher script |

## Credits and license

The environments are from [google-deepmind/ai-safety-gridworlds](https://github.com/google-deepmind/ai-safety-gridworlds) (Apache 2.0). The license is included in each `ai-safety-gridworlds/LICENSE`.
