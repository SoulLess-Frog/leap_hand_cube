# LEAP Hand Cube

Training a tactile hand to manipulate a cube: the hand must grab the cube and spin it about a target axis while keeping it centered in its view. Built on the [LEAP hand](https://tactileleap.com/) model in Genesis, trained with PPO.

## Setup

Requires Python 3.13+.

```bash
uv sync
```

## Files

- `assets/` — hand + cube scene (URDF/XML and meshes; hand model from TactileLeap)
- `src/leap_hand_cube/env.py` — Genesis environment and reward
- `src/leap_hand_cube/train_ppo.py` — PPO training script
- `src/leap_hand_cube/play.py` — interactive play / evaluation
- `run_ppo.sh` — Slurm launcher for a GPU node

## Train

```bash
uv run python src/leap_hand_cube/train_ppo.py --stage 3 --fixed_stage
```

Training output (logs, plots, checkpoints) is written to `runs/`.

## Play

```bash
uv run python src/leap_hand_cube/play.py
```
