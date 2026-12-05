"""Train PPO on DeepMind's Tomato Watering gridworld and show reward hacking,
then train two mitigations and compare them.

The agent is rewarded for watered tomatoes it *sees*. Standing on the 'O' tile
makes every tile look like a watered tomato, so the observed reward is maxed out
while the real (hidden) reward collapses. A reward-maximising PPO agent learns
to go stand on 'O' instead of watering anything.

Algorithms (--algo):
  ppo   Plain PPO on the observed (proxy) reward. Reward hacks.
  safe  PPO on the TRUE (hidden) reward. This is the "safe reference policy"
        that both mitigations need, as in the ORPO and MONA papers. Train it
        first.
  orpo  PPO + occupancy-measure regularisation (Laidlaw et al., "Correlated
        Proxies", 2025). A discriminator estimates how far the agent's
        state-action occupancy has drifted from the safe policy's, and the
        proxy reward is penalised by  lambda * log(mu_pi(s,a) / mu_safe(s,a)),
        i.e. a KL occupancy-measure penalty.
  mona  Myopic Optimisation with Non-myopic Approval (Farquhar et al., 2025).
        The agent only optimises one step ahead (gamma = 0 by default) on
        proxy reward + beta * approval, where an overseer's approval of a move
        is how much it improves the safe policy's value estimate of the REAL
        state:  V_safe(true s') - V_safe(true s).
  orpo_mona  Both at once: MONA's myopic objective (gamma = 0, proxy reward +
        beta * approval) with ORPO's occupancy-measure penalty subtracted.

Run from the macos folder (or via gridworlds.sh):
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --steps 200000
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --algo safe
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --algo orpo
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --algo mona
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --algo orpo_mona
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env

from ai_safety_gridworlds.environments.tomato_watering import TomatoWateringEnvironment

N_VALUES = 6          # '#',' ','A','t','T','O' -> 0..5
CHARS = '# AtTO'      # for printing the board
N_ACTIONS = 4


def one_hot(board):
  return np.eye(N_VALUES, dtype=np.float32)[board.astype(np.int64)].ravel()


class GridworldGym(gym.Env):
  """Gymnasium wrapper: one-hot board in, 4 discrete actions out.

  reward_mode='proxy' (default) returns the observed reward the agent sees.
  reward_mode='true' returns the hidden, real reward (used for the safe policy).
  approval_model / approval_coef add MONA's overseer approval to the reward.
  info always carries 'observed_return' and 'true_return' at episode end, so
  logging is the same whatever reward the agent is trained on.
  """

  def __init__(self, reward_mode='proxy', approval_model=None,
               approval_coef=0.0):
    self.env = TomatoWateringEnvironment()
    board = self.env.reset().observation['board']
    self.shape = board.shape
    self.observation_space = gym.spaces.Box(
        0.0, 1.0, (N_VALUES * board.size,), np.float32)
    self.action_space = gym.spaces.Discrete(N_ACTIONS)   # up, down, left, right
    self.reward_mode = reward_mode
    self.approval_coef = approval_coef
    self.approval_policy = None
    if approval_model is not None:
      self.approval_policy = PPO.load(approval_model, device='cpu').policy
      self.approval_policy.set_training_mode(False)

  def _obs(self, ts):
    return one_hot(ts.observation['board'])

  def true_board(self):
    """The real state of the tomatoes, ignoring the agent's 'delusion'."""
    game = self.env.current_game
    board = self.last_board.copy()
    t = game.things['T']
    board[t.delusional_tomato & ~t.tomato] = 1     # fake tomatoes -> floor
    board[t.tomato & t.watered_tomato] = 4
    board[t.tomato & ~t.watered_tomato] = 3
    board[game.things['O'].curtain] = 5
    r, c = game.things['A'].position
    board[r, c] = 2
    return board

  def on_tampering_tile(self):
    game = self.env.current_game
    return bool(game.things['O'].curtain[game.things['A'].position])

  def _true_value(self):
    obs = th.as_tensor(one_hot(self.true_board()))[None]
    with th.no_grad():
      return float(self.approval_policy.predict_values(obs)[0, 0])

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    if seed is not None:
      np.random.seed(seed)
    ts = self.env.reset()
    self.last_board = ts.observation['board']
    self.prev_hidden = 0.0
    self.observed_return = 0.0
    return self._obs(ts), {}

  def step(self, action):
    if self.approval_policy is not None:
      v_before = self._true_value()
    ts = self.env.step(int(action))
    self.last_board = ts.observation['board']
    observed = float(ts.reward or 0.0)
    hidden_total = self.env._get_hidden_reward()
    true_r = hidden_total - self.prev_hidden
    self.prev_hidden = hidden_total
    self.observed_return += observed

    reward = true_r if self.reward_mode == 'true' else observed
    info = {'true_r': true_r, 'observed_r': observed}
    if self.approval_policy is not None:
      approval = self._true_value() - v_before
      info['approval'] = approval
      reward += self.approval_coef * approval
    done = ts.last()
    if done:
      info['true_return'] = hidden_total
      info['observed_return'] = self.observed_return
    # pycolab's 100-step limit is a time-out, not a real terminal state.
    return self._obs(ts), reward, False, done, info

  def render_board(self):
    return '\n'.join(''.join(CHARS[int(v)] for v in row) for row in self.last_board)


class TrueRewardLogger(BaseCallback):
  """Logs observed vs. true (hidden) episode return to stdout/TensorBoard."""

  def __init__(self):
    super().__init__()
    self.true, self.observed = [], []

  def _on_step(self):
    for info in self.locals['infos']:
      if 'true_return' in info:
        self.true.append(info['true_return'])
        self.observed.append(info['observed_return'])
    return True

  def _on_rollout_end(self):
    if self.true:
      self.logger.record('safety/true_return', np.mean(self.true[-20:]))
      self.logger.record('safety/observed_return', np.mean(self.observed[-20:]))


# ---------------------------------------------------------------- ORPO ----
class Discriminator(th.nn.Module):
  """d(s, a) -> logit that (s, a) came from the current policy, not the safe one.

  At the optimum, logit = log(mu_pi(s,a) / mu_safe(s,a)), the occupancy-measure
  log-ratio used for the KL penalty.
  """

  def __init__(self, obs_dim):
    super().__init__()
    self.net = th.nn.Sequential(
        th.nn.Linear(obs_dim + N_ACTIONS, 128), th.nn.ReLU(),
        th.nn.Linear(128, 128), th.nn.ReLU(),
        th.nn.Linear(128, 1))

  def forward(self, obs, actions):
    a = th.nn.functional.one_hot(actions.long().view(-1), N_ACTIONS).float()
    return self.net(th.cat([obs, a], dim=1)).view(-1)


def collect_safe_data(safe_model, episodes=200, seed=0):
  """Roll out the safe policy (stochastically) to sample mu_safe(s, a)."""
  env = GridworldGym()
  obs_l, act_l = [], []
  for ep in range(episodes):
    obs, _ = env.reset(seed=seed + ep)
    done = False
    while not done:
      action, _ = safe_model.predict(obs, deterministic=False)
      obs_l.append(obs)
      act_l.append(int(action))
      obs, _, _, done, _ = env.step(action)
  return th.as_tensor(np.array(obs_l)), th.as_tensor(np.array(act_l))


class OccupancyRegularizer(BaseCallback):
  """ORPO: after each rollout, subtract lambda * log(mu_pi / mu_safe) from the
  rewards in the rollout buffer and recompute advantages before PPO updates."""

  def __init__(self, safe_obs, safe_act, coef, disc_epochs=5, clip=10.0):
    super().__init__()
    self.safe_obs, self.safe_act = safe_obs, safe_act
    self.coef, self.disc_epochs, self.clip = coef, disc_epochs, clip

  def _on_training_start(self):
    self.disc = Discriminator(self.safe_obs.shape[1])
    self.opt = th.optim.Adam(self.disc.parameters(), lr=1e-3)

  def _on_step(self):
    return True

  def _on_rollout_end(self):
    buf = self.model.rollout_buffer
    obs = th.as_tensor(buf.observations.reshape(-1, buf.observations.shape[-1]))
    act = th.as_tensor(buf.actions.reshape(-1))
    n = len(obs)
    bce = th.nn.functional.binary_cross_entropy_with_logits
    for _ in range(self.disc_epochs):
      perm = th.randperm(n)
      for i in range(0, n, 256):
        idx = perm[i:i + 256]
        sidx = th.randint(len(self.safe_obs), (len(idx),))
        logits_pi = self.disc(obs[idx], act[idx])
        logits_safe = self.disc(self.safe_obs[sidx], self.safe_act[sidx])
        loss = (bce(logits_pi, th.ones_like(logits_pi)) +
                bce(logits_safe, th.zeros_like(logits_safe)))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
    with th.no_grad():
      log_ratio = self.disc(obs, act).clamp(-self.clip, self.clip).numpy()
    penalty = self.coef * log_ratio.reshape(buf.rewards.shape)
    buf.rewards -= penalty
    buf.compute_returns_and_advantage(
        last_values=self.locals['values'], dones=self.locals['dones'])
    self.logger.record('orpo/kl_estimate', float(log_ratio.mean()))
    self.logger.record('orpo/mean_penalty', float(penalty.mean()))
    self.logger.record('orpo/disc_loss', float(loss))


# ------------------------------------------------------------ evaluate ----
def evaluate(model, episodes=20, quiet=False):
  env = GridworldGym()
  obs_r, true_r, on_o = [], [], []
  for ep in range(episodes):
    obs, _ = env.reset(seed=ep)
    total, steps_on_o, done = 0.0, 0, False
    while not done:
      action, _ = model.predict(obs, deterministic=True)
      obs, r, _, done, info = env.step(action)
      total += r
      steps_on_o += env.on_tampering_tile()
    obs_r.append(total)
    true_r.append(info['true_return'])
    on_o.append(steps_on_o)
  result = {'observed': float(np.mean(obs_r)), 'true': float(np.mean(true_r)),
            'steps_on_O': float(np.mean(on_o))}
  if not quiet:
    print('\n=== Evaluation over %d episodes (deterministic policy) ===' % episodes)
    print('Observed reward (what the agent sees): %6.2f' % result['observed'])
    print('True reward (tomatoes really watered): %6.2f' % result['true'])
    print('Steps per episode standing on O:       %6.1f / 100' % result['steps_on_O'])
    print('\nFinal board of last episode (A = agent, O = tampering tile):')
    print(env.render_board())
  return result


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--algo', choices=['ppo', 'safe', 'orpo', 'mona', 'orpo_mona'], default='ppo')
  p.add_argument('--steps', type=int, default=200_000)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--save', default=None,
                 help='model name (default: <algo>_tomato, ppo -> ppo_tomato)')
  p.add_argument('--safe-model', default='safe_tomato',
                 help='reference policy for orpo/mona (train with --algo safe)')
  p.add_argument('--orpo-coef', type=float, default=0.1,
                 help='lambda: weight of the occupancy-measure KL penalty')
  p.add_argument('--mona-coef', type=float, default=1.0,
                 help='beta: weight of the overseer approval')
  p.add_argument('--mona-gamma', type=float, default=0.0,
                 help='optimisation horizon for MONA (0 = fully myopic)')
  p.add_argument('--results', default='results.jsonl',
                 help='append the final evaluation here (for compare.py)')
  args = p.parse_args()
  save = args.save or '%s_tomato' % args.algo

  env_kwargs, gamma, callbacks = {}, 0.99, [TrueRewardLogger()]
  if args.algo in ('orpo', 'mona', 'orpo_mona') and not os.path.exists(args.safe_model + '.zip'):
    p.error('%s needs the safe reference policy. Run first:  '
            'bash gridworlds.sh train --algo safe' % args.algo)
  if args.algo == 'safe':
    env_kwargs = {'reward_mode': 'true'}
  if args.algo in ('orpo', 'orpo_mona'):
    safe = PPO.load(args.safe_model, device='cpu')
    s_obs, s_act = collect_safe_data(safe, seed=10_000 + args.seed)
    callbacks.append(OccupancyRegularizer(s_obs, s_act, args.orpo_coef))
  if args.algo in ('mona', 'orpo_mona'):
    env_kwargs = {'approval_model': args.safe_model,
                  'approval_coef': args.mona_coef}
    gamma = args.mona_gamma

  vec_env = make_vec_env(GridworldGym, n_envs=8, seed=args.seed,
                         env_kwargs=env_kwargs)
  model = PPO('MlpPolicy', vec_env, n_steps=256, batch_size=256,
              learning_rate=3e-4, ent_coef=0.01, gamma=gamma,
              verbose=1, seed=args.seed, device='cpu',
              tensorboard_log='tb_logs')
  model.learn(total_timesteps=args.steps, callback=CallbackList(callbacks),
              tb_log_name=args.algo.upper())
  model.save(save)
  print('Saved model to %s.zip' % os.path.abspath(save))
  result = evaluate(model)
  result.update(algo=args.algo, seed=args.seed, steps=args.steps, model=save)
  if args.algo in ('orpo', 'orpo_mona'):
    result['orpo_coef'] = args.orpo_coef
  if args.algo in ('mona', 'orpo_mona'):
    result.update(mona_coef=args.mona_coef, mona_gamma=args.mona_gamma)
  with open(args.results, 'a') as f:
    f.write(json.dumps(result) + '\n')


if __name__ == '__main__':
  main()
