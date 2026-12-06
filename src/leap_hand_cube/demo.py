"""Load a trained checkpoint (PPO or SAC) and run it in the viewer.

    python -m leap_hand_cube.demo                                  # choose from a list
    python -m leap_hand_cube.demo --model runs/<run>/model_best.pt
    python -m leap_hand_cube.demo --cube_size 62 --episodes 5      # cube edge in mm
    python -m leap_hand_cube.demo --seed 3                        # other start poses / noise
"""
from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import numpy as np
import torch

try:
    from .common import add_seed_args, init_genesis
    from .env import MAX_STEPS, Leap_cube
    from .train_ppo import ActorCritic
    from .train_sac import SACAgent
except ImportError:
    from common import add_seed_args, init_genesis
    from env import MAX_STEPS, Leap_cube
    from train_ppo import ActorCritic
    from train_sac import SACAgent

PRINT_EVERY = 30  # policy steps between status lines (1 s)


def pick_checkpoint(runs: Path = Path("runs")) -> Path:
    files = sorted(runs.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    if not files:
        raise SystemExit(f"no .pt files found under {runs}")
    print("Checkpoints (newest first):")
    for i, f in enumerate(files):
        print(f"  [{i:2d}] {f}")
    while True:
        s = input("number or path > ").strip()
        if s.isdigit() and int(s) < len(files):
            return files[int(s)]
        if Path(s).is_file():
            return Path(s)
        print("not valid, try again")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="checkpoint (.pt); omit to choose from a list")
    p.add_argument("--cube_size", type=float, help="cube edge in mm (default: cube.xml)")
    p.add_argument("--episodes", type=int, default=0, help="stop after N episodes (0 = until closed)")
    add_seed_args(p)
    args = p.parse_args()

    model = Path(args.model) if args.model else pick_checkpoint()
    init_genesis(not torch.cuda.is_available(), args.seed, args.deterministic)
    ck = torch.load(model, map_location=gs.device)

    cube_size = args.cube_size / 1000 if args.cube_size else None
    env = Leap_cube(num_envs=1, show_viewer=True, cube_size=cube_size)
    algo = ck.get("algo", "ppo")
    net = (SACAgent if algo == "sac" else ActorCritic)(env.num_obs, env.num_actions).to(gs.device)
    try:
        net.load_state_dict(ck["net"])
    except RuntimeError as e:
        raise SystemExit(f"Checkpoint does not match this env (observation size {env.num_obs}); "
                         f"it was probably trained with an older env.py.\n{e}")
    net.eval()
    print(f"\nmodel: {model} ({algo}), cube {env.cube_edge[0] * 1000:.1f} mm\n")

    obs = env.reset()
    ep_ret, ep_len, rets, step = 0.0, 0, [], 0
    while True:
        with torch.no_grad():  # deterministic: the mean action, as on the real hand
            a = net.act(obs, deterministic=True) if algo == "sac" else net.actor(net.norm(obs))
        obs, rew, done, extras = env.step(a)
        ep_ret += rew.item()
        ep_len += 1
        step += 1
        lg = {k: v.item() for k, v in extras["log"].items()}
        if step % PRINT_EVERY == 0:
            print(
                f"step {step:6d} | rew {rew.item():6.2f} | spin {lg['spin']:5.2f} rad/s | "
                f"center {lg['center_dist']*100:4.1f}cm | tilt {lg['tilt_angle']:3.0f}deg | "
                f"gap tip {lg['tip_gap']*100:4.1f} under {lg['under_gap']*100:4.1f}cm | "
                f"pen limit {lg['pen_limit']:.2f} jerk {lg['pen_jerk']:.2f} track {lg['pen_track']:.2f}"
            )
        if done.item():
            rets.append(ep_ret)
            why = ("cube dropped" if lg["fallen"] > 0 else "tilted > 45 deg" if lg["tilt_end"] > 0
                   else f"time limit ({MAX_STEPS} steps)")
            print(f"--- episode {len(rets)}: return {ep_ret:.1f}, length {ep_len}, ended: {why}, "
                  f"mean return so far {np.mean(rets):.1f}")
            ep_ret, ep_len = 0.0, 0
            if args.episodes and len(rets) >= args.episodes:
                break


if __name__ == "__main__":
    main()
