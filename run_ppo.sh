#!/bin/bash
#SBATCH --job-name=leap_ppo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=ppo_%j.log

cd "$(dirname "$0")"

uv run --no-sync python ./src/leap_hand_cube/train_ppo.py --stage 3 --fixed_stage

