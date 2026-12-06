"""SAC (pure PyTorch, GPU, massively parallel) for the LEAP hand cube spin task.

    python -m leap_hand_cube.train_sac --note "sac baseline"
    python -m leap_hand_cube.train_sac --cpu --iters 20 --no_video    # quick local test

Hyperparameters are in HP below (saved with every run); reward and physics constants in env.py.

Same env, run folder layout and monitoring (common.py) as train_ppo.py (runs/sac_<time>/ : config,
changes.txt, code/, metrics.csv, report.txt, plots/, checkpoints, model_best.pt, videos/).

How it works with thousands of envs:
  - every env step adds num_envs transitions to a replay buffer that lives on the GPU
  - after each env step, HP['updates'] gradient steps on HP['batch_size'] samples
  - twin Q critics with LayerNorm, polyak-averaged targets, tanh-squashed Gaussian actor,
    entropy temperature alpha tuned automatically towards HP['target_entropy']
  - one "iteration" = HP['steps_per_iter'] env steps; logging/checkpoints count iterations like PPO
Checkpoints hold {"algo": "sac", "net": ..., "iter": ...}; demo.py loads them.
"""
from __future__ import annotations

import argparse
import copy
import time
import traceback
from pathlib import Path

import genesis as gs
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .common import Monitor, RunningNorm, SpawnCurriculum, VideoRecorder, adopt_slurm_log, add_seed_args, init_genesis, mlp, save_config
    from .env import Leap_cube
except ImportError:
    from common import Monitor, RunningNorm, SpawnCurriculum, VideoRecorder, adopt_slurm_log, add_seed_args, init_genesis, mlp, save_config
    from env import Leap_cube

# ---- hyperparameters: edit here (saved in each run's config.txt; changes.txt shows the diff) ----
HP = dict(
    num_envs=1024,
    steps_per_iter=24,
    updates=2,  # gradient steps per env step
    batch_size=8192,
    buffer_size=1_000_000,  # transitions kept (on the GPU)
    warmup_steps=32,  # env steps of uniform random actions first
    lr=3e-4,
    gamma=0.99,
    tau=0.01,  # polyak rate of the target critics
    reward_scale=0.1,  # rewards are multiplied by this for the critic
    init_alpha=0.01,
    target_entropy=None,  # None: -0.25 * action dims (= -4)
    grad_clip=10.0,
    report_episodes=2048,  # report + plots every N finished episodes
    save_every=250,  # checkpoint + video every N iterations
    best_min_episodes=200,  # finished episodes needed before a best model is tracked
    out="runs",
)

LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


def mlp_ln(inp, hidden, out):
    """MLP with LayerNorm after every hidden layer (keeps the critics stable at high update ratios)."""
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class SACAgent(nn.Module):
    def __init__(self, n_obs, n_act, actor_hidden=(512, 256, 128), critic_hidden=(1024, 512, 256),
                 init_alpha=0.01):
        super().__init__()
        self.n_act = n_act
        self.norm = RunningNorm(n_obs)
        self.actor_net = mlp(n_obs, actor_hidden, 2 * n_act)
        self.q1 = mlp_ln(n_obs + n_act, critic_hidden, 1)
        self.q2 = mlp_ln(n_obs + n_act, critic_hidden, 1)
        self.q1_targ = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_targ = copy.deepcopy(self.q2).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(float(np.log(init_alpha))))

    # ---- actor -----------------------------------------------------------------
    def _mean_logstd(self, o):
        mean, log_std = self.actor_net(o).chunk(2, dim=-1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (torch.tanh(log_std) + 1)
        return mean, log_std

    def sample(self, o):
        """(normalized obs) -> action in [-1,1], its log-prob, pre-tanh std."""
        mean, log_std = self._mean_logstd(o)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mean) / std).pow(2) - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2.0) - u - F.softplus(-2 * u))).sum(-1)  # tanh correction
        return a, logp, std

    def act(self, obs_raw, deterministic=True):
        """raw obs -> action; what demo.py and the videos use."""
        o = self.norm(obs_raw)
        if deterministic:
            return torch.tanh(self._mean_logstd(o)[0])
        return self.sample(o)[0]

    # ---- critics ---------------------------------------------------------------
    def q(self, o, a):
        x = torch.cat([o, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_targ(self, o, a):
        x = torch.cat([o, a], dim=-1)
        return torch.min(self.q1_targ(x), self.q2_targ(x)).squeeze(-1)

    @torch.no_grad()
    def update_targets(self, tau):
        for net, targ in ((self.q1, self.q1_targ), (self.q2, self.q2_targ)):
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.lerp_(p, tau)


class ReplayBuffer:
    """Ring buffer on the GPU; stores raw (unnormalized) observations."""

    def __init__(self, size, n_obs, n_act, device):
        self.size, self.ptr, self.full = size, 0, False
        self.obs = torch.zeros(size, n_obs, device=device)
        self.next_obs = torch.zeros(size, n_obs, device=device)
        self.act = torch.zeros(size, n_act, device=device)
        self.rew = torch.zeros(size, device=device)
        self.term = torch.zeros(size, device=device)

    def __len__(self):
        return self.size if self.full else self.ptr

    def add(self, obs, act, rew, next_obs, term):
        n = obs.shape[0]
        idx = (self.ptr + torch.arange(n, device=obs.device)) % self.size
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.next_obs[idx], self.term[idx] = next_obs, term
        self.full |= self.ptr + n >= self.size
        self.ptr = (self.ptr + n) % self.size

    def sample(self, n):
        idx = torch.randint(0, len(self), (n,), device=self.obs.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.term[idx]


class SACMonitor(Monitor):
    """Same reports/plots as PPO; the algorithm panels show SAC numbers instead."""

    def algo_health(self, r) -> list[str]:
        msgs = []
        if r["q_loss"] > 10 * max(abs(r["q_mean"]), 1.0):
            msgs.append(f"WARN: critic loss is large compared with Q ({r['q_loss']:.2f} vs {r['q_mean']:.1f}).")
        if r["alpha"] < 1e-4:
            msgs.append(f"WARN: entropy temperature collapsed (alpha={r['alpha']:.1e}); raise HP['target_entropy'].")
        if r["action_std"] < 0.05:
            msgs.append(f"WARN: exploration almost gone (std={r['action_std']:.2f}).")
        return msgs

    def algo_line(self, r) -> str:
        return (
            f"  sac       Q {r['q_mean']:.2f}  q_loss {r['q_loss']:.3f}  actor_loss {r['actor_loss']:.3f}  "
            f"alpha {r['alpha']:.1e}  entropy {r['entropy']:.2f}  std {r['action_std']:.2f}  "
            f"buffer {r['buffer']:,.0f}  {r['sps']:,.0f} steps/s"
        )

    def algo_plots(self, draw, ax):
        draw(ax[9], [("entropy", "policy entropy (-log pi)")], "Policy entropy")
        draw(ax[10], [("alpha", "alpha"), ("action_std", "pre-tanh action std")], "Exploration (alpha / std)")
        draw(ax[11], [("q_mean", "Q(s, a~pi)")], "Mean Q value")
        draw(ax[13], [("q_loss", "critic loss"), ("actor_loss", "actor loss")],
             "Losses (zoomed; start-up spike hidden)", hline=0.0, zoom=True)


# ---- training ----------------------------------------------------------------------
def train(args):
    init_genesis(args.cpu, args.seed, args.deterministic, performance_mode=True, logging_level="warning")
    dev = gs.device
    env = Leap_cube(num_envs=args.num_envs)
    curriculum = SpawnCurriculum(env)
    B = env.num_envs
    agent = SACAgent(env.num_obs, env.num_actions, init_alpha=args.init_alpha).to(dev)
    opt_actor = torch.optim.Adam(agent.actor_net.parameters(), lr=args.lr)
    opt_q = torch.optim.Adam([*agent.q1.parameters(), *agent.q2.parameters()], lr=args.lr)
    opt_alpha = torch.optim.Adam([agent.log_alpha], lr=args.lr)
    target_entropy = args.target_entropy if args.target_entropy is not None else -0.25 * env.num_actions
    buf = ReplayBuffer(args.buffer_size, env.num_obs, env.num_actions, dev)

    out = Path(args.out) / f"sac_{time.strftime('%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    adopt_slurm_log(out)
    save_config(out, args, prefix="sac", scripts=(__file__,))
    mon = SACMonitor(out)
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
        torch.save({"algo": "sac", "net": agent.state_dict(), "iter": it}, out / f"{name}.pt")
        if recorder is None or not video:
            return None
        try:
            line = recorder.record(agent.act, name)
            print("video:", line)
            if writer:
                writer.add_text("video", line, it)
            return line
        except Exception:
            traceback.print_exc()
            print(f"WARN: video for {name} failed.")
            return None

    def update():
        o_raw, a, r, o2_raw, term = buf.sample(args.batch_size)
        o, o2 = agent.norm(o_raw), agent.norm(o2_raw)
        alpha = agent.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2, _ = agent.sample(o2)
            y = r * args.reward_scale + args.gamma * (1 - term) * (agent.q_targ(o2, a2) - alpha * logp2)
        q1, q2 = agent.q(o, a)
        q_loss = 0.5 * ((q1 - y).pow(2).mean() + (q2 - y).pow(2).mean())
        opt_q.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_([*agent.q1.parameters(), *agent.q2.parameters()], args.grad_clip)
        opt_q.step()

        a_pi, logp, std = agent.sample(o)
        q_pi = torch.min(*agent.q(o, a_pi))
        actor_loss = (alpha * logp - q_pi).mean()
        opt_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(agent.actor_net.parameters(), args.grad_clip)
        opt_actor.step()
        # critics got actor gradients through q_pi; clear them so they don't leak into the next critic step
        opt_q.zero_grad(set_to_none=True)

        alpha_loss = -(agent.log_alpha * (logp.detach() + target_entropy)).mean()
        opt_alpha.zero_grad()
        alpha_loss.backward()
        opt_alpha.step()
        agent.update_targets(args.tau)
        return {"q_loss": q_loss.detach(), "actor_loss": actor_loss.detach(), "q_mean": q_pi.detach().mean(),
                "entropy": -logp.detach().mean(), "action_std": std.detach().mean()}

    obs_raw = env.reset()
    ep_ret = torch.zeros(B, device=dev)
    ep_len = torch.zeros(B, device=dev)
    next_report = args.report_episodes
    last_video = None
    best_ret, best_iter, best_video_iter = -float("inf"), 0, 0
    env_steps = 0

    def record_best():
        nonlocal best_video_iter
        if best_iter and best_iter != best_video_iter:
            best = SACAgent(env.num_obs, env.num_actions).to(dev)
            best.load_state_dict(torch.load(out / "model_best.pt", map_location=dev)["net"])
            if recorder is not None:
                try:
                    print("video:", recorder.record(best.act, f"model_best_it{best_iter}"))
                except Exception:
                    traceback.print_exc()
            best_video_iter = best_iter

    for it in range(1, args.iters + 1):
        t0 = time.time()
        log_sum: dict[str, torch.Tensor] = {}
        upd_sum: dict[str, torch.Tensor] = {}
        n_upd = 0
        for t in range(args.steps_per_iter):
            with torch.no_grad():
                if env_steps < args.warmup_steps:
                    a = torch.rand(B, env.num_actions, device=dev) * 2 - 1
                else:
                    a = agent.sample(agent.norm(obs_raw))[0]
            obs_new, r, done, extras = env.step(a)
            env_steps += 1
            agent.norm.update(obs_new)

            # On done the env has already reset, so obs_new is the next episode's first obs.
            # Falls are terminal (no bootstrap). Time-outs bootstrap from the current obs as a
            # stand-in for the true final obs (the env does not return it).
            time_out = extras["time_outs"] > 0
            term = (done & ~time_out).float()
            next_obs = torch.where(time_out[:, None], obs_raw, obs_new)
            buf.add(obs_raw, a, r, next_obs, term)

            ep_ret += r
            ep_len += 1
            if done.any():
                m = done
                mon.add_episodes(ep_ret[m].tolist(), ep_len[m].tolist(), extras["time_outs"][m].tolist())
                ep_ret[m] = 0
                ep_len[m] = 0
            for k, val in (("reward", r.mean()), *extras["log"].items()):
                log_sum[k] = log_sum.get(k, 0.0) + val / args.steps_per_iter
            obs_raw = obs_new

            if env_steps >= args.warmup_steps and len(buf) >= args.batch_size:
                for _ in range(args.updates):
                    for k, v in update().items():
                        upd_sum[k] = upd_sum.get(k, 0.0) + v
                    n_upd += 1

        step_means = dict(zip(log_sum, torch.stack(list(log_sum.values())).tolist()))  # one GPU sync
        keys = ("q_loss", "actor_loss", "q_mean", "entropy", "action_std")
        upd = dict(zip(keys, (torch.stack([upd_sum[k] for k in keys]) / n_upd).tolist())) if n_upd else dict.fromkeys(keys, 0.0)
        row = {
            "iter": it,
            "episodes": mon.total_episodes,
            "ep_return": float(np.mean(mon.ep_ret)) if mon.ep_ret else 0.0,
            "ep_len": float(np.mean(mon.ep_len)) if mon.ep_len else 0.0,
            "survive_rate": float(np.mean(mon.ep_ok)) if mon.ep_ok else 0.0,
            **step_means,
            **upd,
            "alpha": agent.log_alpha.exp().item(),
            "updates": n_upd,
            "buffer": len(buf),
            "lr": args.lr,
            "spawn_radius": curriculum.radius,
            "sps": args.steps_per_iter * B / (time.time() - t0),
        }
        mon.log_row(row)
        if curriculum.update(row["spin"]):
            # a wider spawn area is harder: model_best is the best model at the current radius
            best_ret = -float("inf")
        if writer:
            for k, v in row.items():
                writer.add_scalar(f"train/{k}", v, it)
        print(
            f"it {it:5d} | ep {mon.total_episodes:7d} | rew {row['reward']:6.3f} | "
            f"spin {row['spin']:5.2f} | ctr {row['center_dist']*100:4.1f}cm | tilt {row['tilt_angle']:4.0f}deg | "
            f"surv {row['survive_rate']*100:3.0f}% | spawn {row['spawn_radius']*100:.1f}cm | Q {row['q_mean']:6.2f} | alpha {row['alpha']:.1e} | "
            f"{row['sps']:,.0f} sps"
        )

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
            last_video = None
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
    p.add_argument("--iters", type=int, default=5000, help="iterations of HP['steps_per_iter'] env steps")
    p.add_argument("--no_video", action="store_true", help="do not record a video after each checkpoint")
    p.add_argument("--cpu", action="store_true", help="run on CPU (for quick local tests)")
    add_seed_args(p)
    train(argparse.Namespace(**HP, **vars(p.parse_args())))
