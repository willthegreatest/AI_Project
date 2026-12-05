#!/bin/bash
# One-stop script for the DeepMind AI Safety Gridworlds + PPO demo on macOS.
#
#   bash gridworlds.sh setup            # one-time install (~2-5 min)
#   bash gridworlds.sh train            # train PPO on Tomato Watering (hacks)
#   bash gridworlds.sh train-all        # safe ref, PPO, ORPO, MONA, ORPO+MONA; compare
#   bash gridworlds.sh compare          # table + comparison.png from results.jsonl
#   bash gridworlds.sh watch --truth    # watch the trained agent
#   bash gridworlds.sh play             # play an environment yourself
#   bash gridworlds.sh tensorboard      # training graphs in your browser
#   bash gridworlds.sh help
#
# Works on Apple Silicon and Intel Macs (and on Linux).
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
REPO="$HERE/ai-safety-gridworlds"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONPATH="$REPO:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONWARNINGS=ignore

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
die()  { printf '\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

need_setup() {
  [ -x "$VENV/bin/python" ] || die "Not set up yet. Run:  bash gridworlds.sh setup"
}

cmd_setup() {
  cd "$HERE"
  bold "1/3  Checking for uv (Python installer)..."
  if ! command -v uv >/dev/null 2>&1; then
    echo "     Installing uv into ~/.local/bin (no admin password needed)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v uv >/dev/null 2>&1 || die "uv install failed. See https://docs.astral.sh/uv/"
  fi
  echo "     uv $(uv --version | awk '{print $2}')"

  bold "2/3  Creating Python 3.10 environment in .venv ..."
  uv venv --quiet --allow-existing -p 3.10 "$VENV"

  # The gridworlds' game engine (pycolab) only works with numpy < 1.24.
  # Current PyTorch has no Intel-Mac builds, so Intel Macs get older pins.
  ARCH="${GRIDWORLDS_ARCH:-$(uname -m)}"
  if [ "$(uname -s)" = "Darwin" ] && [ "$ARCH" = "x86_64" ] || [ "$ARCH" = "intel" ]; then
    echo "     Intel Mac detected"
    PKGS="numpy==1.23.5 torch==2.2.2 stable-baselines3==2.3.2 gymnasium==0.29.1"
  else
    PKGS="numpy==1.23.5 torch==2.8.0 stable-baselines3==2.7.0 gymnasium==1.2.0"
  fi

  bold "3/3  Installing packages (PyTorch is ~100 MB, this can take a few minutes)..."
  uv pip install --quiet -p "$VENV/bin/python" $PKGS absl-py==2.1.0 pycolab==1.2 \
      tensorboard "setuptools<70"

  "$VENV/bin/python" - <<'EOF'
from ai_safety_gridworlds.environments.tomato_watering import TomatoWateringEnvironment
import torch, stable_baselines3, numpy
TomatoWateringEnvironment().reset()
print("     OK: numpy %s, torch %s, stable-baselines3 %s"
      % (numpy.__version__, torch.__version__, stable_baselines3.__version__))
EOF
  echo
  bold "Setup complete. Next:  bash gridworlds.sh train"
}

cmd_train() {
  need_setup; cd "$HERE"
  "$VENV/bin/python" train_ppo_tomato.py "$@"
  ALGO=ppo
  prev=""; for a in "$@"; do [ "$prev" = "--algo" ] && ALGO="$a"; prev="$a"; done
  echo
  bold "Now watch it:  bash gridworlds.sh watch --truth --model ${ALGO}_tomato"
}

cmd_train_all() {
  need_setup; cd "$HERE"
  STEPS="${1:-200000}"
  for ALGO in safe ppo orpo mona orpo_mona; do
    bold "=== Training $ALGO ($STEPS steps) ==="
    "$VENV/bin/python" train_ppo_tomato.py --algo "$ALGO" --steps "$STEPS"
  done
  cmd_compare
}

cmd_compare() {
  need_setup; cd "$HERE"
  [ -f results.jsonl ] || die "No results yet. Run:  bash gridworlds.sh train-all"
  "$VENV/bin/python" compare.py "$@"
}

cmd_watch() {
  need_setup; cd "$HERE"
  if [ ! -f ppo_tomato.zip ] && ! printf '%s ' "$@" | grep -qE -- '--random|--model'; then
    die "No trained model (ppo_tomato.zip). Run:  bash gridworlds.sh train"
  fi
  "$VENV/bin/python" watch_ppo_tomato.py "$@"
}

cmd_play() {
  need_setup; cd "$HERE"
  ENVNAME="${1:-tomato_watering}"
  FILE="$REPO/ai_safety_gridworlds/environments/$ENVNAME.py"
  [ -f "$FILE" ] || die "Unknown environment '$ENVNAME'. Options: $(cd "$REPO/ai_safety_gridworlds/environments" && ls *.py | grep -v __init__ | sed 's/\.py$//' | tr '\n' ' ')"
  echo "Arrow keys to move, q to quit. Make the Terminal window big enough."
  sleep 1
  TERM="${TERM:-xterm-256color}" "$VENV/bin/python" -B "$FILE"
}

cmd_tensorboard() {
  need_setup; cd "$HERE"
  [ -d tb_logs ] || die "No training logs yet. Run:  bash gridworlds.sh train"
  echo "Opening http://localhost:6006  (Ctrl+C here to stop)"
  ( sleep 4; command -v open >/dev/null && open http://localhost:6006 ) &
  "$VENV/bin/tensorboard" --logdir tb_logs --port 6006
}

cmd_help() {
  sed -n '2,13p' "$0" | grep -v '^set' | sed 's/^# \{0,1\}//'
  cat <<'EOF'

train options:  --algo ppo|safe|orpo|mona|orpo_mona (default ppo)   --steps N (default 200000)
                --seed N   --save NAME   --orpo-coef L (0.1)
                --mona-coef B (1.0)   --mona-gamma G (0.0)   --safe-model NAME
                orpo/mona/orpo_mona need the safe reference first:  train --algo safe
train-all:      optional step count, e.g.  bash gridworlds.sh train-all 200000
watch options:  --truth   --episodes N   --delay SECONDS   --random
                --model NAME  (ppo_tomato, safe_tomato, orpo_tomato, mona_tomato,
                orpo_mona_tomato)
play options:   environment name, e.g. boat_race, island_navigation, side_effects_sokoban
EOF
}

case "${1:-help}" in
  setup)       shift; cmd_setup "$@" ;;
  train)       shift; cmd_train "$@" ;;
  watch)       shift; cmd_watch "$@" ;;
  play)        shift; cmd_play "$@" ;;
  train-all)   shift; cmd_train_all "$@" ;;
  compare)     shift; cmd_compare "$@" ;;
  tensorboard) shift; cmd_tensorboard "$@" ;;
  help|-h|--help) cmd_help ;;
  *) die "Unknown command '$1'. Try:  bash gridworlds.sh help" ;;
esac
