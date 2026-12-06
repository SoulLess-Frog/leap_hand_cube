"""PPO (pure PyTorch, GPU) for the LEAP hand cube spin task, with monitoring.

    python -m leap_hand_cube.train_ppo --note "higher spin weight"
    python -m leap_hand_cube.train_ppo --name finetune --init runs/<run>/model_best.pt
    python -m leap_hand_cube.train_ppo --cpu --iters 20 --no_video          # quick local test

Hyperparameters are in HP below; reward and physics constants in env.py. Both are saved
with every run, so edit them there instead of passing options.

Everything is saved in runs/ppo_<time>/ :
    config.json / config.txt   all hyperparameters + reward weights of this run
    changes.txt                what differs from the previous run
    code/                      copy of env.py, common.py, train_ppo.py and assets/*.xml as they were at launch
    metrics.csv                one row per PPO iteration (all numbers)
    report.txt                 a health report every HP['report_episodes'] finished episodes
                               (episode stats over the last EP_WINDOW finished episodes)
    plots/                     graphs at the same moments (plots/latest.png is always the newest)
    model_<iter>.pt            checkpoints every HP['save_every'] iterations, plus model_final.pt
    model_best.pt / best.txt   the model with the highest mean episode return so far
    videos/model_*.mp4         one full episode of the policy, recorded after every checkpoint
    videos/model_best_it*.mp4  one full episode of the best model (when it changed since the last save)
    videos/eval.txt            numbers for each of those rollouts
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import genesis as gs
import numpy as np
import torch
import torch.nn as nn

try:
    from .common import Monitor, PenaltyCurriculum, RunningNorm, SpawnCurriculum, VideoRecorder, adopt_slurm_log, add_seed_args, init_genesis, mlp, save_config
    from .env import Leap_cube
except ImportError:
    from common import Monitor, PenaltyCurriculum, RunningNorm, SpawnCurriculum, VideoRecorder, adopt_slurm_log, add_seed_args, init_genesis, mlp, save_config
    from env import Leap_cube


# ---- hyperparameters: edit here (saved in each run's config.txt; changes.txt shows the diff) ----
HP = dict(
    num_envs=4096,
    horizon=24,  # env steps per env per iteration
    epochs=5,
    minibatches=4,
    lr=3e-4,  # start value; adapted towards the kl target
    gamma=0.99,
    lam=0.95,
    clip=0.2,
    ent=0.003,
    kl=0.01,
    pen_curriculum=False,  # True: shaping penalties start at 0.1x and grow with the spin (PenaltyCurriculum)
    report_episodes=4096,  # report + plots every N finished episodes
    save_every=250,  # checkpoint + video every N iterations
    best_min_episodes=200,  # finished episodes needed before a best model is tracked
    out="runs",
)

LOG_STD_MIN = -2.5
LOG_STD_MAX = -0.2


class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_act, hidden=(512, 256, 128)):
        super().__init__()
        self.actor = mlp(n_obs, hidden, n_act)
        self.critic = mlp(n_obs, hidden, 1)
        self.log_std = nn.Parameter(torch.full((n_act,), -0.5))
        self.norm = RunningNorm(n_obs)
        self.register_buffer("ret_mean", torch.zeros(()))
        self.register_buffer("ret_std", torch.ones(()))

    def dist(self, obs):
        return torch.distributions.Normal(
            self.actor(obs), self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        )

    def value_norm(self, obs):
        return self.critic(obs).squeeze(-1)

    def value(self, obs):
        return self.value_norm(obs) * self.ret_std + self.ret_mean


# ---- monitoring --------------------------------------------------------------------
class PPOMonitor(Monitor):
    """Shared reports/plots (common.Monitor) plus the PPO numbers: EV, KL, entropy, std."""

    def __init__(self, out: Path, kl_target: float):
        super().__init__(out)
        self.kl_target = kl_target

    def algo_health(self, r) -> list[str]:
        msgs = []
        if r["explained_var"] < 0.3:
            msgs.append(f"WARN: critic explains little of the return (EV={r['explained_var']:.2f}).")
        else:
            msgs.append(f"GOOD: critic is learning (EV={r['explained_var']:.2f}).")
        if r["kl"] > 0.05:
            msgs.append(f"WARN: policy updates are very large (KL={r['kl']:.3f}).")
        if r["action_std"] < 0.1:
            msgs.append(f"WARN: exploration almost gone (std={r['action_std']:.2f}); raise HP['ent'].")
        return msgs

    def algo_line(self, r) -> str:
        return (
            f"  ppo       entropy {r['entropy']:.2f}  KL {r['kl']:.4f}  EV {r['explained_var']:.2f}  "
            f"std {r['action_std']:.2f}  lr {r['lr']:.1e}  {r['sps']:,.0f} steps/s"
        )

    def algo_plots(self, draw, ax):
        """Fills ax[9], ax[10], ax[11] and ax[13]."""
        draw(ax[9], [("entropy", "entropy")], "Policy entropy")
        draw(ax[10], [("explained_var", "explained variance"), ("action_std", "action std")], "Critic fit / exploration")
        draw(ax[11], [("kl", "KL")], "Update size (KL)", hline=self.kl_target)
        draw(ax[13], [("value_loss", "value loss"), ("policy_loss", "policy loss")],
             "Losses (zoomed; start-up spike hidden)", hline=0.0, zoom=True)


# ---- training ----------------------------------------------------------------------
def train(args):
    # logging_level="warning" hides Genesis' per-step "Running at N FPS" lines (they made the logs ~30 MB)
    init_genesis(args.cpu, args.seed, args.deterministic, performance_mode=True, logging_level="warning")
    dev = gs.device
    env = Leap_cube(num_envs=args.num_envs)
    curriculum = SpawnCurriculum(env)
    pen_curriculum = PenaltyCurriculum(env, enabled=args.pen_curriculum)
    B, T = env.num_envs, args.horizon
    net = ActorCritic(env.num_obs, env.num_actions).to(dev)
    if args.init:
        # fine-tune: start from a checkpoint's weights (actor, critic, action std, obs/return
        # normalisation); the optimizer and iteration count start fresh
        ck = torch.load(args.init, map_location=dev)
        if ck.get("algo", "ppo") != "ppo":
            raise SystemExit(f"--init needs a PPO checkpoint, {args.init} is {ck.get('algo')}")
        net.load_state_dict(ck["net"])
        print(f"initialised from {args.init}")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    lr = args.lr

    name = "".join(c if c.isalnum() else "_" for c in args.name.strip()).strip("_") if args.name else ""
    out = Path(args.out) / (f"ppo_{time.strftime('%m%d_%H%M%S')}" + (f"_{name}" if name else ""))
    out.mkdir(parents=True, exist_ok=True)
    adopt_slurm_log(out)
    save_config(out, args, prefix="ppo", scripts=(__file__,))
    mon = PPOMonitor(out, kl_target=args.kl)
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out))
        writer.add_text("config", "    " + (out / "config.txt").read_text().replace("\n", "\n    "))
        writer.add_text("changes", "    " + (out / "changes.txt").read_text().replace("\n", "\n    "))
    except Exception:
        writer = None

    recorder = None
    if not args.no_video:
        try:
            recorder = VideoRecorder(out, randomize=True)
        except Exception:
            traceback.print_exc()
            print("WARN: could not create the video camera; training continues without videos.")
    print("run folder:", out)

    def save(name: str, video: bool = True):
        torch.save({"net": net.state_dict(), "iter": it}, out / f"{name}.pt")
        if recorder is None or not video:
            return None
        try:
            line = recorder.record(lambda o: net.actor(net.norm(o)), name)
            print("video:", line)
            if writer:
                writer.add_text("video", line, it)
            return line
        except Exception:
            traceback.print_exc()
            print(f"WARN: video for {name} failed.")
            return None

    obs_raw = env.reset()
    buf_obs = torch.zeros(T, B, env.num_obs, device=dev)
    buf_raw = torch.zeros(T, B, env.num_obs, device=dev)
    buf_act = torch.zeros(T, B, env.num_actions, device=dev)
    buf_logp = torch.zeros(T, B, device=dev)
    buf_val = torch.zeros(T, B, device=dev)
    buf_rew = torch.zeros(T, B, device=dev)
    buf_done = torch.zeros(T, B, device=dev)

    ep_ret = torch.zeros(B, device=dev)
    ep_len = torch.zeros(B, device=dev)
    next_report = args.report_episodes
    last_video = None
    best_ret, best_iter, best_video_iter = -float("inf"), 0, 0

    def record_best():
        nonlocal best_video_iter
        if best_iter and best_iter != best_video_iter:
            best_net = ActorCritic(env.num_obs, env.num_actions).to(dev)
            best_net.load_state_dict(torch.load(out / "model_best.pt", map_location=dev)["net"])
            if recorder is not None:
                try:
                    print("video:", recorder.record(lambda o: best_net.actor(best_net.norm(o)), f"model_best_it{best_iter}"))
                except Exception:
                    traceback.print_exc()
            best_video_iter = best_iter

    for it in range(1, args.iters + 1):
        t0 = time.time()
        log_sum: dict[str, torch.Tensor] = {}
        for t in range(T):
            with torch.no_grad():
                o = net.norm(obs_raw)
                d = net.dist(o)
                a = d.sample()
                v = net.value(o)
                logp = d.log_prob(a).sum(-1)
            obs_new, r_raw, done, extras = env.step(a)

            ep_ret += r_raw
            ep_len += 1
            if done.any():
                m = done
                mon.add_episodes(ep_ret[m].tolist(), ep_len[m].tolist(), extras["time_outs"][m].tolist())
                ep_ret[m] = 0
                ep_len[m] = 0
            for k, val in (("reward", r_raw.mean()), *extras["log"].items()):
                log_sum[k] = log_sum.get(k, 0.0) + val / T

            r = r_raw + args.gamma * v * extras["time_outs"]
            buf_raw[t] = obs_raw
            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = o, a, logp, v
            buf_rew[t], buf_done[t] = r, done.float()
            obs_raw = obs_new
        with torch.no_grad():
            last_v = net.value(net.norm(obs_raw))

        adv = torch.zeros_like(buf_rew)
        last = torch.zeros(B, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        ret = adv + buf_val
        with torch.no_grad():
            if it == 1:
                net.ret_mean.copy_(ret.mean())
                net.ret_std.copy_(ret.std().clamp(min=1.0))
            else:
                net.ret_mean.mul_(0.95).add_(0.05 * ret.mean())
                net.ret_std.mul_(0.95).add_(0.05 * ret.std().clamp(min=1.0))
        ev = 1.0 - (ret - buf_val).var() / (ret.var() + 1e-8)

        f_obs, f_act = buf_obs.flatten(0, 1), buf_act.flatten(0, 1)
        f_logp, f_adv, f_ret = buf_logp.flatten(), adv.flatten(), ret.flatten()
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        N = f_obs.shape[0]
        mb = N // args.minibatches
        kl_mean = pol_m = val_m = ent_m = 0.0
        n_upd = args.epochs * args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(N, device=dev)
            for i in range(args.minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                d = net.dist(f_obs[idx])
                logp = d.log_prob(f_act[idx]).sum(-1)
                ratio = (logp - f_logp[idx]).exp()
                s1 = ratio * f_adv[idx]
                s2 = ratio.clamp(1 - args.clip, 1 + args.clip) * f_adv[idx]
                pol = -torch.min(s1, s2).mean()
                val = 0.5 * (net.value_norm(f_obs[idx]) - (f_ret[idx] - net.ret_mean) / net.ret_std).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pol + 0.5 * val - args.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl_mean += (f_logp[idx] - logp).mean().item() / n_upd
                    pol_m += pol.item() / n_upd
                    val_m += val.item() / n_upd
                    ent_m += ent.item() / n_upd
        lr = lr / 1.5 if kl_mean > 2 * args.kl else lr * 1.5 if kl_mean < args.kl / 2 else lr
        lr = min(max(lr, 1e-5), 1e-3)
        for g in opt.param_groups:
            g["lr"] = lr
        net.norm.update(buf_raw.flatten(0, 1))

        step_means = dict(zip(log_sum, torch.stack(list(log_sum.values())).tolist()))  # one GPU sync
        row = {
            "iter": it,
            "episodes": mon.total_episodes,
            "ep_return": float(np.mean(mon.ep_ret)) if mon.ep_ret else 0.0,
            "ep_len": float(np.mean(mon.ep_len)) if mon.ep_len else 0.0,
            "survive_rate": float(np.mean(mon.ep_ok)) if mon.ep_ok else 0.0,
            **step_means,
            "policy_loss": pol_m,
            "value_loss": val_m,
            "entropy": ent_m,
            "kl": kl_mean,
            "explained_var": ev.item(),
            "action_std": net.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().mean().item(),
            "lr": lr,
            "spawn_radius": curriculum.radius,
            "sps": T * B / (time.time() - t0),
        }
        mon.log_row(row)
        pen_curriculum.update(row["spin"])
        if curriculum.update(row["spin"]):
            # a wider spawn area is harder: model_best is the best model at the current radius
            best_ret = -float("inf")
        if writer:
            for k, v in row.items():
                writer.add_scalar(f"train/{k}", v, it)
        print(
            f"it {it:5d} | ep {mon.total_episodes:7d} | rew {row['reward']:6.3f} | "
            f"spin {row['spin']:5.2f} | ctr {row['center_dist']*100:4.1f}cm | tilt {row['tilt_angle']:4.0f}deg | "
            f"surv {row['survive_rate']*100:3.0f}% | spawn {row['spawn_radius']*100:.1f}cm | pen x{row['pen_scale']:.2f} | "
            + f"EV {row['explained_var']:5.2f} | {row['sps']:,.0f} sps"
        )

        # best model = highest mean return over the last EP_WINDOW finished episodes
        if len(mon.ep_ret) >= args.best_min_episodes and row["ep_return"] > best_ret:
            best_ret, best_iter = row["ep_return"], it
            save("model_best", video=False)
            (out / "best.txt").write_text(
                f"iter {it}  episodes {mon.total_episodes}  mean episode return {best_ret:.2f}  "
                f"spin {row['spin']:.2f} rad/s  survive {row['survive_rate']*100:.0f}%  ep_len {row['ep_len']:.0f}  "
                f"spawn radius {row['spawn_radius'] * 100:.1f} cm\n"
            )
            print(f"new best model: iter {it}, mean episode return {best_ret:.2f}")

        if it % args.save_every == 0:
            last_video = save(f"model_{it}")
            record_best()
        if mon.total_episodes >= next_report:
            mon.report(f"ep{mon.total_episodes}", last_video)
            last_video = None  # show each video in one report only
            next_report = (mon.total_episodes // args.report_episodes + 1) * args.report_episodes

    last_video = save("model_final")
    record_best()
    if best_iter:
        print(f"best model: iter {best_iter}, mean episode return {best_ret:.2f} -> {out / 'model_best.pt'}")
    mon.report("final", last_video)
    print("saved to", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--note", default="", help="free text saved with the run, e.g. what you are trying")
    p.add_argument("--name", default="", help="label added to the run folder, e.g. 'less friction'")
    p.add_argument("--init", help="PPO checkpoint (.pt) to start from (fine-tuning)")
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--no_video", action="store_true", help="do not record a video after each checkpoint")
    p.add_argument("--cpu", action="store_true", help="run on CPU (for quick local tests)")
    add_seed_args(p)
    train(argparse.Namespace(**HP, **vars(p.parse_args())))
