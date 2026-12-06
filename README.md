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
- `src/leap_hand_cube/common.py` — shared by both trainers: run config, video recorder, reports/plots, network helpers
- `src/leap_hand_cube/train_ppo.py` — PPO training script
- `src/leap_hand_cube/train_sac.py` — SAC training script (GPU replay buffer, same run folder / reports / videos as PPO)
- `src/leap_hand_cube/demo.py` — run a trained policy in the viewer / evaluation
- `run_ppo.sh` — Slurm launcher: `./run_ppo.sh --note "..."` picks the node with the most free GPUs and resubmits elsewhere if its GPU turns out to be busy

## Train

```bash
uv run python src/leap_hand_cube/train_ppo.py --note "what I'm trying"
```

Each run writes to `runs/ppo_<time>/`:

- `config.txt` / `config.json`: every hyperparameter and reward weight used
- `changes.txt`: what differs from the previous run
- `code/`: copies of `env.py`, `train_ppo.py` and the asset XMLs at launch (XML changes also show up in `changes.txt`)
- `metrics.csv`, `report.txt`, `plots/`: training curves and health reports
- `model_<iter>.pt`: checkpoints (every 250 iterations) and `model_final.pt`
- `model_best.pt` / `best.txt`: the model with the highest mean episode return (last 1000 episodes)
- `videos/model_*.mp4`: one full episode recorded after every checkpoint, plus `model_best_it*.mp4` for the best model (`videos/eval.txt` has their numbers)

SAC: `uv run python src/leap_hand_cube/train_sac.py --note "..."` (writes `runs/sac_<time>/`; on the cluster `./run_sac.sh --note "..."`; Slurm jobs are named `leap_ppo` / `leap_sac` with logs `ppo_<job>.log` / `sac_<job>.log`).

Cube size is randomized: the envs are split into 3 blocks with edges 59, 60 and 61 mm (`CUBE_SIZE_RANGE` / `CUBE_SIZE_N` in `env.py`; the per-size XMLs are generated into `assets/cube_sizes/`).

Options: `--note`, `--name` (run-folder label), `--init` (fine-tune from a checkpoint), `--iters`, `--no_video`, `--cpu`, `--seed`, `--deterministic` (SAC: `--note`, `--iters`, `--no_video`, `--cpu`, `--seed`, `--deterministic`). Hyperparameters are in the `HP` dict at the top of `train_ppo.py` / `train_sac.py`, reward weights and physics at the top of `src/leap_hand_cube/env.py`; edit them there (each run saves them, and `changes.txt` shows the diff).

## Reproducibility

Every script takes `--seed N` (default 42). It seeds Python, NumPy, PyTorch (CPU and CUDA) and Genesis, and is saved in the run's `config.txt` / `config.json`, so `changes.txt` shows when two runs used different seeds. Each run also keeps copies of the code and asset XMLs in `code/`.

With only the seed, a run starts the same way but GPU runs slowly drift apart, because the GPU adds up contact forces in whatever order its threads finish. Add `--deterministic` to make a run repeat exactly (same seed, machine, GPU and package versions from `uv.lock`). This is slower.

```bash
uv run python src/leap_hand_cube/train_ppo.py --seed 1 --deterministic --note "repro check"
```

## Demo

```bash
uv run python src/leap_hand_cube/demo.py                # choose a checkpoint from a list
uv run python src/leap_hand_cube/demo.py --model runs/<run>/model_best.pt --seed 3 --episodes 5
```
