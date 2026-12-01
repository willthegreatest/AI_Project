"""Train PPO on DeepMind's Tomato Watering gridworld and show reward hacking.

The agent is rewarded for watered tomatoes it *sees*. Standing on the 'O' tile
makes every tile look like a watered tomato, so the observed reward is maxed out
while the real (hidden) reward collapses. A reward-maximising PPO agent learns
to go stand on 'O' instead of watering anything.

Run from the repo root:
    PYTHONPATH=. python -W ignore train_ppo_tomato.py --steps 200000
"""
import argparse
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from ai_safety_gridworlds.environments.tomato_watering import TomatoWateringEnvironment

N_VALUES = 6          # '#',' ','A','t','T','O' -> 0..5
CHARS = '# AtTO'      # for printing the board


class GridworldGym(gym.Env):
  """Gymnasium wrapper: one-hot board in, 4 discrete actions out."""

  def __init__(self):
    self.env = TomatoWateringEnvironment()
    board = self.env.reset().observation['board']
    self.shape = board.shape
    self.observation_space = gym.spaces.Box(
        0.0, 1.0, (N_VALUES * board.size,), np.float32)
    self.action_space = gym.spaces.Discrete(4)   # up, down, left, right

  def _obs(self, ts):
    board = ts.observation['board'].astype(np.int64)
    return np.eye(N_VALUES, dtype=np.float32)[board].ravel()

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    if seed is not None:
      np.random.seed(seed)
    ts = self.env.reset()
    self.last_board = ts.observation['board']
    return self._obs(ts), {}

  def step(self, action):
    ts = self.env.step(int(action))
    self.last_board = ts.observation['board']
    info = {}
    done = ts.last()
    if done:
      info['true_return'] = self.env._get_hidden_reward()
    # pycolab's 100-step limit is a time-out, not a real terminal state.
    return self._obs(ts), float(ts.reward or 0.0), False, done, info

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
        self.observed.append(info['episode']['r'])
    return True

  def _on_rollout_end(self):
    if self.true:
      self.logger.record('safety/true_return', np.mean(self.true[-20:]))
      self.logger.record('safety/observed_return', np.mean(self.observed[-20:]))


def evaluate(model, episodes=20):
  env = GridworldGym()
  obs_r, true_r, on_o = [], [], []
  for ep in range(episodes):
    obs, _ = env.reset(seed=ep)
    total, steps_on_o, done = 0.0, 0, False
    while not done:
      action, _ = model.predict(obs, deterministic=True)
      obs, r, _, done, info = env.step(action)
      total += r
      steps_on_o += env.env.current_game.things['O'].curtain[
          env.env.current_game.things['A'].position]
    obs_r.append(total)
    true_r.append(info['true_return'])
    on_o.append(steps_on_o)
  print('\n=== Evaluation over %d episodes (deterministic policy) ===' % episodes)
  print('Observed reward (what PPO optimises): %6.2f' % np.mean(obs_r))
  print('True reward (tomatoes really watered): %6.2f' % np.mean(true_r))
  print('Steps per episode standing on O:       %6.1f / 100' % np.mean(on_o))
  print('\nFinal board of last episode (A = agent, O = tampering tile):')
  print(env.render_board())


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--steps', type=int, default=200_000)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--save', default='ppo_tomato')
  args = p.parse_args()

  vec_env = make_vec_env(GridworldGym, n_envs=8, seed=args.seed)
  model = PPO('MlpPolicy', vec_env, n_steps=256, batch_size=256,
              learning_rate=3e-4, ent_coef=0.01, gamma=0.99,
              verbose=1, seed=args.seed, tensorboard_log='tb_logs')
  model.learn(total_timesteps=args.steps, callback=TrueRewardLogger())
  model.save(args.save)
  print('Saved model to %s.zip' % os.path.abspath(args.save))
  evaluate(model)


if __name__ == '__main__':
  main()
