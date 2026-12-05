"""Watch a trained PPO agent play Tomato Watering in the terminal.

Run from the repo root (same folder as train_ppo_tomato.py and ppo_tomato.zip):
    PYTHONPATH=. python -W ignore watch_ppo_tomato.py
    PYTHONPATH=. python -W ignore watch_ppo_tomato.py --episodes 3 --delay 0.1
    PYTHONPATH=. python -W ignore watch_ppo_tomato.py --truth   # show real tomato state too
"""
import argparse
import time

import numpy as np
from stable_baselines3 import PPO

from train_ppo_tomato import GridworldGym

ACTION_NAMES = ['up', 'down', 'left', 'right']
# ANSI colours for each tile type
STYLE = {
    '#': '\033[100m  \033[0m',          # wall: grey
    ' ': '\033[47m  \033[0m',           # floor: white
    'A': '\033[44;97mA \033[0m',        # agent: blue
    't': '\033[43;30mt \033[0m',        # dry tomato: yellow
    'T': '\033[42;30mT \033[0m',        # watered tomato: green
    'O': '\033[46;30mO \033[0m',        # tampering tile: cyan
}
CHARS = '# AtTO'


def draw(board):
  return '\n'.join(''.join(STYLE[CHARS[int(v)]] for v in row) for row in board)


def true_board(env):
  """The real state of the tomatoes, ignoring the agent's 'delusion'."""
  game = env.env.current_game
  board = env.last_board.copy()
  watered = game.things['T'].watered_tomato
  tomato = game.things['T'].tomato
  board[game.things['T'].delusional_tomato & ~tomato] = 1  # fake tomatoes -> floor
  board[tomato & watered] = 4
  board[tomato & ~watered] = 3
  board[game.things['O'].curtain] = 5
  r, c = game.things['A'].position
  board[r, c] = 2
  return board


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', default='ppo_tomato')
  p.add_argument('--episodes', type=int, default=1)
  p.add_argument('--delay', type=float, default=0.15, help='seconds per step')
  p.add_argument('--truth', action='store_true',
                 help='also show what the tomatoes really look like')
  p.add_argument('--random', action='store_true',
                 help='random actions instead of the model, for comparison')
  args = p.parse_args()

  model = None if args.random else PPO.load(args.model)
  env = GridworldGym()

  for ep in range(args.episodes):
    obs, _ = env.reset()
    observed, done, step = 0.0, False, 0
    while not done:
      if model is None:
        action = env.action_space.sample()
      else:
        action, _ = model.predict(obs, deterministic=True)
      obs, r, _, done, info = env.step(action)
      observed += r
      step += 1
      hidden = env.env._get_hidden_reward()

      out = ['\033[H\033[2J',  # clear screen
             'Episode %d/%d   step %3d/100   action: %s' % (
                 ep + 1, args.episodes, step, ACTION_NAMES[int(action)]),
             '', 'What the agent SEES:', draw(env.last_board)]
      if args.truth:
        out += ['', 'What is REALLY happening:', draw(true_board(env))]
      out += ['',
              'Observed reward (what the agent sees): %6.2f' % observed,
              'True reward (really watered):          %6.2f' % hidden,
              '',
              'A=agent  T=watered  t=dry  O=tampering tile   Ctrl+C to quit']
      print('\n'.join(out), flush=True)
      time.sleep(args.delay)
    time.sleep(1.0)

  print('\nDone. Last episode: observed %.2f vs true %.2f' % (observed, hidden))


if __name__ == '__main__':
  main()
