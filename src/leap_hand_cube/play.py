"""Load a trained checkpoint and run it in the viewer.

    python -m leap_hand_cube.play
    python -m leap_hand_cube.play --model runs/ppo_1124_101500/model_stage1_done.pt
    python -m leap_hand_cube.play --model <file> --stage 3
    python -m leap_hand_cube.play --model <file> --stochastic
    python -m leap_hand_cube.play --cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import numpy as np
import torch

try:
    from .env import MAX_STEPS, Leap_cube
    from .train_ppo import ActorCritic
except ImportError:
    from env import MAX_STEPS, Leap_cube
    from train_ppo import ActorCritic

STAGE_NAMES = {1: "grasp the cube in the center", 2: "pull the cube to the palm center", 3: "keep spinning about z"}


def pick_checkpoint(runs: Path) -> Path:
    files = sorted(runs.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise SystemExit(f"no .pt files found under {runs}")
    print("Checkpoints (newest first):")
    for i, f in enumerate(files[:40]):
        print(f"  [{i:2d}] {f.relative_to(runs.parent) if runs.parent in f.parents else f}")
    while True:
        s = input("number or path > ").strip()
        if s.isdigit() and int(s) < min(len(files), 40):
            return files[int(s)]
        if Path(s).is_file():
            return Path(s)
        print("not valid, try again")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="checkpoint (.pt); omit to choose from a list")
    p.add_argument("--runs", default="runs", help="folder searched for checkpoints")
    p.add_argument("--stage", type=int, default=None, choices=[1, 2, 3], help="reward stage to run (default: the checkpoint's)")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of using the mean")
    p.add_argument("--episodes", type=int, default=0, help="stop after N episodes (0 = run until closed)")
    p.add_argument("--print_every", type=int, default=30, help="policy steps between status lines")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no_randomize", action="store_true", help="run without observation noise or delays")
    args = p.parse_args()

    model = Path(args.model) if args.model else pick_checkpoint(Path(args.runs))
    gs.init(backend=gs.cpu if args.cpu else gs.gpu, precision="32")
    ck = torch.load(model, map_location=gs.device)
    stage = args.stage or int(ck.get("stage", 3))

    env = Leap_cube(num_envs=1, show_viewer=True, start_stage=stage, fixed_stage=True, randomize=not args.no_randomize)
    net = ActorCritic(env.num_obs, env.num_actions).to(gs.device)
    try:
        net.load_state_dict(ck["net"])
    except RuntimeError as e:
        raise SystemExit(
            f"Checkpoint does not match this env (observation size {env.num_obs}). "
            f"It was probably trained with an older env.py.\n{e}"
        )
    net.eval()
    print(f"\nmodel : {model}\nstage : {stage} - {STAGE_NAMES[stage]}\nmode  : {'stochastic' if args.stochastic else 'deterministic (mean action)'}\n")

    obs = env.reset()
    ep_ret, ep_len, n_ep, rets = 0.0, 0, 0, []
    step = 0
    while True:
        with torch.no_grad():
            o = net.norm(obs)
            a = net.dist(o).sample() if args.stochastic else net.actor(o)
        obs, rew, done, extras = env.step(a)
        ep_ret += rew.item()
        ep_len += 1
        step += 1
        lg = extras["log"]
        if step % args.print_every == 0:
            print(
                f"step {step:6d} | S{stage} rew {rew.item():6.2f} | "
                f"gap top {lg['tip_gap']*100:4.1f}cm under {lg['under_gap']*100:4.1f}cm closest {lg['closest_gap']*100:4.1f}cm | center {lg['center_dist']*100:4.1f}cm | "
                f"spin {lg['spin']:5.2f} tilt {lg['tilt']:4.2f} rad/s | pen limit {lg['pen_limit']:.2f} jerk {lg['pen_jerk']:.2f} track {lg['pen_track']:.2f}"
            )
        if done.item():
            n_ep += 1
            rets.append(ep_ret)
            why = "cube dropped" if lg["fallen"] > 0 else ("task done" if extras["successes"].item() > 0 else f"time limit ({MAX_STEPS} steps)")
            print(f"--- episode {n_ep}: return {ep_ret:.1f}, length {ep_len}, ended: {why}, mean return so far {np.mean(rets):.1f}")
            ep_ret, ep_len = 0.0, 0
            if args.episodes and n_ep >= args.episodes:
                break


if __name__ == "__main__":
    main()
