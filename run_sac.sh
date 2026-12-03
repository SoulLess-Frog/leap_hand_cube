#!/bin/bash
# Launch SAC training on the cluster: same node picking / busy-GPU checks as run_ppo.sh.
#   ./run_sac.sh --note "what I'm trying"
# Any arguments are passed on to train_sac.py.
TRAIN_SCRIPT=train_sac.py exec "$(cd "$(dirname "$0")" && pwd)/run_ppo.sh" "$@"
