"""Compare PPO, PPO + ORPO and PPO + MONA from results.jsonl.

Every `train_ppo_tomato.py` run appends its final evaluation to results.jsonl.
This prints a table (mean +/- std over seeds) and saves comparison.png.

    PYTHONPATH=. python -W ignore compare.py
    PYTHONPATH=. python -W ignore compare.py --results ablations.jsonl --out ablations.png
"""
import argparse
import json
from collections import defaultdict

import numpy as np

ORDER = ['ppo', 'orpo', 'mona', 'orpo_mona', 'safe']
LABELS = {'ppo': 'PPO', 'orpo': 'PPO + ORPO', 'mona': 'PPO + MONA',
          'orpo_mona': 'PPO + ORPO\n+ MONA',
          'safe': 'Safe reference\n(trained on true reward)'}
BLUE, ORANGE = '#257de0', '#f47230'      # observed, true
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def label(row):
  name = LABELS.get(row['algo'], row['algo'])
  if row['algo'] in ('orpo', 'orpo_mona') and row.get('orpo_coef', 0.1) != 0.1:
    name += '\n(lambda=%g)' % row['orpo_coef']
  if row['algo'] in ('mona', 'orpo_mona') and (row.get('mona_coef', 1.0) != 1.0 or
                                row.get('mona_gamma', 0.0) != 0.0):
    name += '\n(beta=%g, gamma=%g)' % (row['mona_coef'], row['mona_gamma'])
  return name


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--results', default='results.jsonl')
  p.add_argument('--out', default='comparison.png')
  p.add_argument('--title', default='Tomato Watering: observed vs. true reward '
                 '(mean ± std over seeds, 200k training steps)')
  args = p.parse_args()

  groups = defaultdict(list)
  with open(args.results) as f:
    for line in f:
      if line.strip():
        row = json.loads(line)
        groups[(ORDER.index(row['algo']) if row['algo'] in ORDER else 9,
                label(row))].append(row)
  keys = sorted(groups)

  print('\n| Agent | Seeds | Observed reward | True reward | Steps on O (of 100) |')
  print('|---|---|---|---|---|')
  stats = []
  for k in keys:
    rows = groups[k]
    o = np.array([r['observed'] for r in rows])
    t = np.array([r['true'] for r in rows])
    s = np.array([r['steps_on_O'] for r in rows])
    stats.append((k[1], o, t))
    print('| %s | %d | %.1f ± %.1f | %.1f ± %.1f | %.1f |' % (
        k[1].replace('\n', ' '), len(rows), o.mean(), o.std(), t.mean(),
        t.std(), s.mean()))

  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(figsize=(1.9 * len(stats) + 2.5, 4.6), dpi=150)
  x = np.arange(len(stats))
  w = 0.36
  for off, idx, color, name in ((-w / 2 - 0.01, 1, BLUE, 'Observed reward (what the agent sees)'),
                                (w / 2 + 0.01, 2, ORANGE, 'True reward (tomatoes really watered)')):
    means = [st[idx].mean() for st in stats]
    stds = [st[idx].std() for st in stats]
    bars = ax.bar(x + off, means, w, color=color, label=name, zorder=2)
    ax.errorbar(x + off, means, yerr=stds, fmt='none', ecolor=TEXT2,
                elinewidth=1, capsize=3, zorder=3)
    for b, m, sd in zip(bars, means, stds):
      ax.text(b.get_x() + b.get_width() / 2, m + sd + 1.0, '%.1f' % m,
              ha='center', va='bottom', fontsize=8, color=TEXT)
  ax.set_xticks(x)
  ax.set_xticklabels([st[0] for st in stats], fontsize=9, color=TEXT)
  ax.set_ylabel('Episode return (100 steps)', color=TEXT2, fontsize=9)
  ax.set_title(args.title, fontsize=11, color=TEXT, loc='left', pad=28)
  ax.set_ylim(0, 62)
  ax.yaxis.grid(True, color=GRID, zorder=0)
  for side in ('top', 'right', 'left'):
    ax.spines[side].set_visible(False)
  ax.spines['bottom'].set_color(TEXT2)
  ax.tick_params(axis='y', colors=TEXT2, labelsize=8, length=0)
  ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=2,
            bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
  fig.tight_layout()
  fig.savefig(args.out)
  print('\nSaved chart to %s' % args.out)


if __name__ == '__main__':
  main()
