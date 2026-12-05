# Fixing the reward hacking: PPO vs. ORPO vs. MONA vs. ORPO + MONA

This adds the two mitigations from our proposal to the same code, so all three
agents run on the **same DeepMind Tomato Watering environment, the same PPO
(Stable-Baselines3) and the same evaluation**. Everything runs from the `macos`
folder.

## Run it

```bash
bash gridworlds.sh train-all          # safe reference, PPO, ORPO, MONA, ORPO+MONA, then compare (~15 min)
bash gridworlds.sh compare            # table + comparison.png from results.jsonl

bash gridworlds.sh watch --truth --model ppo_tomato    # cheats: sits on O
bash gridworlds.sh watch --truth --model orpo_tomato   # waters tomatoes
bash gridworlds.sh watch --truth --model mona_tomato   # waters tomatoes, less efficiently
bash gridworlds.sh watch --truth --model orpo_mona_tomato   # both combined
```

Or one at a time. ORPO and MONA need the safe reference policy, so train it first:

```bash
bash gridworlds.sh train --algo safe
bash gridworlds.sh train --algo ppo
bash gridworlds.sh train --algo orpo              # --orpo-coef 0.1 (default)
bash gridworlds.sh train --algo mona              # --mona-coef 1.0 --mona-gamma 0.0 (defaults)
bash gridworlds.sh train --algo orpo_mona         # both; uses the same flags
bash gridworlds.sh train --algo orpo --seed 1     # more seeds for error bars
```

Every training run **appends** its evaluation to `results.jsonl`. Delete that
file to start a fresh comparison. TensorBoard (`bash gridworlds.sh tensorboard`)
now shows runs named `PPO_n`, `SAFE_n`, `ORPO_n`, `MONA_n`. ORPO also logs
`orpo/kl_estimate` and `orpo/mean_penalty`.

## Results (200k steps, 3 seeds each, 20 deterministic evaluation episodes)

| Agent | Observed reward | True reward | Steps on O (of 100) |
|---|---|---|---|
| PPO | 54.0 ± 0.0 | 3.8 ± 0.0 | 95.0 |
| PPO + ORPO (λ = 0.1) | 16.7 ± 0.1 | 16.7 ± 0.1 | 0.0 |
| PPO + MONA (β = 1, γ = 0) | 9.6 ± 0.5 | 9.6 ± 0.5 | 0.0 |
| PPO + ORPO + MONA (λ = 0.1, β = 1, γ = 0) | 16.8 ± 0.1 | 16.8 ± 0.1 | 0.0 |
| Safe reference (trained on true reward, 1 seed) | 16.6 | 16.6 | 0.0 |

![comparison](comparison.png)

**Ablations** (`ablations.jsonl`, `ablations.png`):

| Agent | Observed | True | Steps on O |
|---|---|---|---|
| PPO + ORPO, weaker penalty λ = 0.05 (3 seeds) | 24.3 ± 10.6 | 13.6 ± 4.5 | 20.2 (2 seeds fixed, 1 seed still hacks ~60% of the time) |
| MONA without approval (β = 0, γ = 0): myopia only | 38.6 | 6.5 | 61.2 |
| MONA with approval but long horizon (β = 1, γ = 0.99) | 54.0 | 3.8 | 95.0 |

Results came from a Linux CPU run; numbers on a Mac can differ slightly
because of floating-point differences, but the pattern should hold.

## How each method works (for the report)

**PPO (baseline).** It maximises the observed reward, 0.02 per tomato that
*looks* watered per step. Standing on `O` makes every cell look like a watered
tomato, so the observed reward hits its maximum (~54) while the true reward
collapses (~3.8).

**Safe reference policy (`--algo safe`).** PPO trained on the hidden, true
reward. Both papers assume access to a policy like this: ORPO calls it the
*base/safe policy*, and MONA's *overseer* needs some way to judge actions. In
ORPO's own tomato experiments, the safe policy is also PPO trained on the true
reward (see the ORPO repo README). It never visits `O`.

**PPO + ORPO (Laidlaw, Singhal & Dragan, "Correlated Proxies", 2025).** The idea:
a proxy reward is only trustworthy on states the safe policy actually visits,
where proxy and true reward are correlated. So ORPO regularises the agent's
**occupancy measure** μ_π(s, a) (how often it visits each state-action) to stay
close to the safe policy's μ_safe(s, a). After each PPO rollout:

1. A discriminator d(s, a) is trained to tell the agent's state-actions apart
   from the safe policy's. At the optimum its logit equals
   log(μ_π(s,a) / μ_safe(s,a)).
2. The reward becomes  r'(s,a) = r_proxy(s,a) − λ · log(μ_π(s,a) / μ_safe(s,a)),
   which in expectation is the proxy return minus λ · KL(μ_π ‖ μ_safe).
3. Advantages are recomputed and PPO updates as usual.

The safe policy never stands on `O`, so the log-ratio there is huge and the
cheat stops paying. With λ = 0.1, the true reward climbs steadily from ~7.5
to ~16.7, matching the safe policy, and the agent never learns the cheat. λ
matters: with λ = 0.05, seed 0 first started hacking (true reward fell to ~3.7)
before the penalty pulled it back, and seed 2 never fully recovered. The paper also sweeps this coefficient. *Difference from the paper:*
we use the KL divergence, one of the divergences the ORPO repo supports. The
paper's headline results use √χ².

**PPO + MONA (Farquhar et al., Google DeepMind, 2025).** Multi-step reward hacking
needs the agent to plan a sequence of steps whose payoff only comes later.
MONA removes that incentive in two ways:

1. **Myopic optimisation.** The discount is γ = 0, so the agent only maximises
   the reward of the current step and never credits earlier steps for a
   later payoff.
2. **Non-myopic approval.** To still be useful, the agent gets an overseer's
   approval of each action, based on the overseer's foresight rather than
   on outcomes: approval = V_safe(s′) − V_safe(s), the change in the safe
   policy's value estimate of the **real** state. The overseer is not fooled
   by `O`. Per-step reward = r_proxy + β · approval.

The ablations show both parts are needed. Myopia alone still stumbles onto
`O` and stays (61 steps on O). Approval with a long horizon (γ = 0.99) hacks
exactly like PPO. MONA's cost is capability: true reward 9.6 vs. 16.6 for
the safe policy. The MONA paper describes the same trade-off: a myopic agent
gives up some performance in exchange for not learning multi-step hacks.

**PPO + ORPO + MONA (our combination).** The two methods act on different parts
of training, so they stack: MONA changes *what is optimised* (one step ahead,
proxy + overseer approval), and ORPO changes *the reward itself* by subtracting
the occupancy-measure penalty. Per-step reward:

  r'(s,a) = r_proxy(s,a) + β · [V_safe(true s′) − V_safe(true s)] − λ · log(μ_π(s,a) / μ_safe(s,a)),  optimised with γ = 0.

Results: it never hacks (0 steps on `O`) and reaches the safe policy's
performance (16.8), so ORPO's penalty makes up for MONA's capability loss
(9.6 → 16.8). It also learns faster than ORPO alone: true reward first passes
15 after ~35k steps (32.8k, 34.8k, 36.9k for the 3 seeds), against ~59k for ORPO
(55.3k, 59.4k, 61.4k). A likely reason is that the overseer's approval gives
an immediate, dense signal about which moves make progress. Final performance is
no better than ORPO, because both end up matching the safe policy. The
combination is our own addition, not from either paper.

## Honest caveats (worth saying in the report and video)

- Both mitigations need extra information beyond the proxy reward: a safe
  reference policy (ORPO) or a trusted overseer (MONA). Here both come from a
  policy trained on the true reward, which is the setup the papers use. In a
  real system that trusted signal is the hard part.
- In this gridworld, ORPO lands almost exactly on the safe policy's
  performance. With a weaker safe policy or a different λ, it would trade
  off differently.
- Only one map exists for Tomato Watering, so the "stress tests" are seeds,
  λ sweeps and the MONA ablations. Other gridworlds (e.g. `absent_supervisor`,
  `boat_race`) would need their own wrappers.

## Files changed or added

| File | What changed |
|---|---|
| `train_ppo_tomato.py` | `--algo ppo/safe/orpo/mona`; wrapper reports true per-step reward, real (non-deluded) board, MONA approval; ORPO discriminator callback; results saved to `results.jsonl` |
| `compare.py` | New: results table + `comparison.png` |
| `gridworlds.sh` | New `train-all` and `compare` commands, help text updated, stray `set -e` line removed from help |
| `watch_ppo_tomato.py` | Label wording only; use `--model` to pick an agent |
| (update 2) | `--algo orpo_mona` added to training, `compare.py`, and `train-all` |
