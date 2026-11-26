"""PPO (pure PyTorch, GPU) for the LEAP hand cube task, with monitoring.

    python -m leap_hand_cube.train_ppo
    python -m leap_hand_cube.train_ppo --num_envs 4096 --report_episodes 8192
    python -m leap_hand_cube.train_ppo --stage 3 --fixed_stage
    python -m leap_hand_cube.train_ppo --play runs/ppo_xxx/model_final.pt

Everything is saved in runs/ppo_<time>/ :
    metrics.csv        one row per PPO iteration (all numbers)
    report.txt         a health report every --report_episodes finished episodes and at every stage change
    plots/             graphs at the same moments (plots/latest.png is always the newest)
    model_*.pt         checkpoints (also one when each stage is passed)
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import genesis as gs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

try:
    from .env import ADVANCE_CENTER_DIST, ADVANCE_SUCCESS_RATE, MAX_STEPS, TIP_GAP_ADVANCE, UNDER_GAP_ADVANCE, Leap_cube
except ImportError:
    from env import ADVANCE_CENTER_DIST, ADVANCE_SUCCESS_RATE, MAX_STEPS, TIP_GAP_ADVANCE, UNDER_GAP_ADVANCE, Leap_cube


def mlp(inp, hidden, out):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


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


class Monitor:
    """Writes metrics.csv, report.txt and plots/ in the run folder."""

    def __init__(self, out: Path, window: int = 4000):
        self.out = out
        (out / "plots").mkdir(exist_ok=True)
        self.rows: list[dict] = []
        self.csv_f = open(out / "metrics.csv", "w", newline="")
        self.csv_w = None
        self.stage_changes: list[tuple[int, int]] = []
        self.ep_ret = deque(maxlen=window)
        self.ep_len = deque(maxlen=window)
        self.ep_ok = deque(maxlen=window)
        self.ep_succ = deque(maxlen=window)
        self.total_episodes = 0
        self.report_file = out / "report.txt"

    def add_episodes(self, rets, lens, oks, succ):
        self.ep_ret.extend(rets)
        self.ep_len.extend(lens)
        self.ep_ok.extend(oks)
        self.ep_succ.extend(succ)
        self.total_episodes += len(rets)

    def log_row(self, row: dict):
        self.rows.append(row)
        if self.csv_w is None:
            self.csv_w = csv.DictWriter(self.csv_f, fieldnames=list(row))
            self.csv_w.writeheader()
        self.csv_w.writerow(row)
        self.csv_f.flush()

    def _col(self, key, n=None):
        v = np.array([r[key] for r in self.rows], dtype=float)
        return v if n is None else v[-n:]

    def _trend(self, key, n=40):
        """(mean of last n/2 rows) - (mean of the n/2 before); None if too few rows."""
        v = self._col(key)
        if len(v) < n:
            return None
        h = n // 2
        return v[-h:].mean() - v[-n:-h].mean()

    def health(self) -> list[str]:
        r, msgs = self.rows[-1], []
        stage = int(r["stage"])
        if not all(np.isfinite(v) for v in r.values()):
            msgs.append("BAD: NaN/inf in the metrics -> lower --lr or check the reward.")
        t = self._trend("reward")
        if t is None:
            msgs.append("INFO: not enough iterations yet for a reward trend.")
        elif t > 0.01:
            msgs.append(f"GOOD: reward is rising (+{t:.3f} per step over the last 40 iterations).")
        elif t < -0.01 and not self.stage_changes_recent():
            msgs.append(f"WARN: reward is falling ({t:.3f}).")
        else:
            msgs.append("INFO: reward is flat (normal right after a stage change).")
        if r["explained_var"] < 0.3:
            msgs.append(f"WARN: critic explains little of the return (EV={r['explained_var']:.2f}).")
        else:
            msgs.append(f"GOOD: critic is learning (EV={r['explained_var']:.2f}).")
        if r["kl"] > 0.05:
            msgs.append(f"WARN: policy updates are very large (KL={r['kl']:.3f}).")
        if r["action_std"] < 0.1:
            msgs.append(f"WARN: exploration almost gone (std={r['action_std']:.2f}); raise --ent.")
        if r["survive_rate"] < 0.5 and self.total_episodes > 0:
            msgs.append(f"WARN: only {r['survive_rate']*100:.0f}% of episodes keep the cube to the end.")
        elif self.total_episodes > 0:
            msgs.append(f"GOOD: {r['survive_rate']*100:.0f}% of episodes keep the cube to the end.")
        if r["lag_fail"] > 0.1:
            msgs.append(f"WARN: {r['lag_fail']*100:.0f}% of steps end an episode because a joint lags more than 10 deg behind its target.")
        if r["pen_track"] > 0.15:
            msgs.append(f"WARN: joints lag far behind their targets (penalty {r['pen_track']:.2f}); fingers may be blocked.")
        if stage == 1:
            msgs.append(
                f"Stage 1 goal: finish episodes with top gap < {TIP_GAP_ADVANCE*100:.1f} cm and under gap < {UNDER_GAP_ADVANCE*100:.1f} cm; "
                f"success {r['success_rate']*100:.0f}% (need {ADVANCE_SUCCESS_RATE*100:.0f}%)."
            )
        elif stage == 2:
            msgs.append(
                f"Stage 2 goal: finish episodes with the cube within {ADVANCE_CENTER_DIST*100:.1f} cm of center; "
                f"success {r['success_rate']*100:.0f}% (need {ADVANCE_SUCCESS_RATE*100:.0f}%)."
            )
        else:
            ok = r["spin"] > 0.5
            msgs.append(
                f"Stage 3 goal: spin {r['spin']:.2f} rad/s -> {'GOOD, it is rotating' if ok else 'not rotating yet (want > 0.5)'}."
            )
            if r["tilt_angle"] > 30:
                msgs.append(f"WARN: cube is tilted {r['tilt_angle']:.0f} deg on average (penalty starts at 30 deg).")
            if r["spin"] < -0.2:
                msgs.append("WARN: cube spins the wrong way (negative about z).")
            if r["neg_spin_frac"] > 0.3:
                msgs.append(f"WARN: {r['neg_spin_frac']*100:.0f}% of envs are spinning the wrong way.")
            if r["pen_limit"] > 0.3:
                msgs.append(f"WARN: joints sit near their limits (penalty {r['pen_limit']:.2f}).")
            if r["pen_jerk"] > 0.15:
                msgs.append(f"WARN: movement is jerky (penalty {r['pen_jerk']:.2f}).")
        return msgs

    def stage_changes_recent(self, n=40):
        it = self.rows[-1]["iter"]
        return any(it - i < n for i, _ in self.stage_changes)

    def report(self, tag: str):
        r = self.rows[-1]
        ret = np.array(self.ep_ret) if self.ep_ret else np.zeros(1)
        ln = np.array(self.ep_len) if self.ep_len else np.zeros(1)
        lines = [
            "=" * 72,
            f"REPORT [{tag}]  iter {int(r['iter'])}  episodes {self.total_episodes}  stage {int(r['stage'])}",
            f"  episode return   mean {ret.mean():8.2f}  min {ret.min():8.2f}  max {ret.max():8.2f}  (last {len(ret)} episodes)",
            f"  episode length   mean {ln.mean():6.1f} / {MAX_STEPS}   success {r['success_rate']*100:.0f}%   survive {r['survive_rate']*100:.0f}%   fall rate {r['fallen']*100:.1f}%   lag-fail {r['lag_fail']*100:.1f}%",
            f"  surface gap      top part {r['tip_gap']*100:.1f} cm   under part {r['under_gap']*100:.1f} cm   closest {r['closest_gap']*100:.1f} cm",
            f"  cube->center     {r['center_dist']*100:.1f} cm    spin {r['spin']:.2f} rad/s   tilt(x/y) {r['tilt']:.2f} rad/s   neg-spin {r['neg_spin_frac']*100:.0f}%   tilt angle {r['tilt_angle']:.0f} deg",
            f"  penalties        limit {r['pen_limit']:.3f}  jerk {r['pen_jerk']:.3f}  track {r['pen_track']:.3f}  wrong-dir {r['pen_dir']:.3f}  wrong-axis {r['pen_axis']:.3f}",
            f"  ppo: entropy {r['entropy']:.2f}  KL {r['kl']:.4f}  EV {r['explained_var']:.2f}  std {r['action_std']:.2f}  lr {r['lr']:.1e}",
            "  health:",
            *[f"    - {m}" for m in self.health()],
        ]
        text = "\n".join(lines)
        print(text)
        with open(self.report_file, "a") as f:
            f.write(text + "\n")
        self.plot(tag)

    def plot(self, tag: str):
        it = self._col("iter")
        fig, ax = plt.subplots(4, 3, figsize=(16, 13))
        ax = ax.ravel()

        def draw(a, keys, title, hline=None, scale=1.0, smooth=10):
            for k, lab in keys:
                y = self._col(k) * scale
                a.plot(it, y, alpha=0.25)
                if len(y) > smooth:
                    sm = np.convolve(y, np.ones(smooth) / smooth, mode="valid")
                    a.plot(it[smooth - 1 :], sm, label=lab)
                else:
                    a.plot(it, y, label=lab)
            if hline is not None:
                a.axhline(hline, color="k", ls="--", lw=1)
            for i, s in self.stage_changes:
                a.axvline(i, color="r", ls=":", lw=1)
                a.text(i, a.get_ylim()[1], f" ->S{s}", color="r", fontsize=8, va="top")
            a.set_title(title)
            a.set_xlabel("iteration")
            a.grid(alpha=0.3)
            a.legend(fontsize=8)

        draw(ax[0], [("reward", "mean step reward")], "Reward per step (should rise inside a stage)")
        draw(ax[1], [("ep_return", "episode return")], "Episode return")
        draw(ax[2], [("survive_rate", "survive"), ("fallen", "fall rate"), ("success_rate", "task done"), ("lag_fail", "lag fail")], "Cube kept / dropped / task done")
        draw(ax[3], [("tip_gap", "top part surface"), ("under_gap", "under part surface"), ("closest_gap", "closest point")],
             "Surface-to-surface gap to the cube (cm, 0 = touching)", scale=100, hline=0.0)
        ax[3].axhline(TIP_GAP_ADVANCE * 100, color="C0", ls="--", lw=1)
        ax[3].axhline(UNDER_GAP_ADVANCE * 100, color="C1", ls="--", lw=1)
        draw(ax[4], [("center_dist", "cube->center")], "Cube distance to center (cm)",
             hline=ADVANCE_CENTER_DIST * 100, scale=100)
        draw(ax[5], [("spin", "spin about z (want > 0)"), ("tilt", "tilt about x/y (want 0)")],
             "Cube rotation (rad/s)", hline=0.0)
        draw(ax[6], [("entropy", "entropy"), ("action_std", "action std")], "Exploration")
        draw(ax[7], [("explained_var", "explained var"), ("kl", "KL")], "Critic quality / update size")
        draw(ax[8], [("value_loss", "value loss"), ("policy_loss", "policy loss")], "Losses")
        draw(ax[9], [("pen_limit", "joint limits (10 deg)"), ("pen_jerk", "jerky action"), ("pen_track", "target vs position gap"),
                     ("pen_dir", "wrong direction"), ("neg_spin_frac", "neg-spin frac"), ("pen_axis", "wrong axis")],
             "Penalties (lower = better)")
        draw(ax[10], [("ep_len", "episode length")], f"Episode length ({MAX_STEPS} = full)", hline=MAX_STEPS)
        draw(ax[11], [("tilt_angle", "cube tilt angle")], "Cube tilt angle (deg, penalty above 30)", hline=30.0)
        fig.suptitle(f"{tag} | iter {int(it[-1])} | episodes {self.total_episodes} | stage {int(self.rows[-1]['stage'])}")
        fig.tight_layout()
        fig.savefig(self.out / "plots" / f"iter{int(it[-1]):06d}_{tag}.png", dpi=90)
        fig.savefig(self.out / "plots" / "latest.png", dpi=90)
        plt.close(fig)


def train(args):
    gs.init(backend=gs.gpu, precision="32", performance_mode=True)
    dev = gs.device
    env = Leap_cube(
        num_envs=args.num_envs, start_stage=args.stage, fixed_stage=args.fixed_stage, randomize=not args.no_randomize
    )
    B, T = env.num_envs, args.horizon
    net = ActorCritic(env.num_obs, env.num_actions).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    lr = args.lr

    out = Path(args.out) / f"ppo_{time.strftime('%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    mon = Monitor(out)
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out))
    except Exception:
        writer = None
    print("run folder:", out)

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
    prev_stage = env.stage
    next_report = args.report_episodes

    for it in range(1, args.iters + 1):
        t0 = time.time()
        raw_sum = 0.0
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
                to = extras["time_outs"][m] > 0
                mon.add_episodes(
                    ep_ret[m].tolist(), ep_len[m].tolist(), to.float().tolist(), extras["successes"][m].tolist()
                )
                ep_ret[m] = 0
                ep_len[m] = 0
            raw_sum += r_raw.mean().item()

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

        lg = extras["log"]
        stage = int(lg["stage"])
        n_ok = list(mon.ep_ok)[-1000:]
        row = {
            "iter": it,
            "episodes": mon.total_episodes,
            "stage": stage,
            "reward": raw_sum / T,
            "ep_return": float(np.mean(list(mon.ep_ret)[-1000:])) if mon.ep_ret else 0.0,
            "ep_len": float(np.mean(list(mon.ep_len)[-1000:])) if mon.ep_len else 0.0,
            "survive_rate": float(np.mean(n_ok)) if n_ok else 0.0,
            "success_rate": float(np.mean(list(mon.ep_succ)[-1000:])) if mon.ep_succ else 0.0,
            "fallen": lg["fallen"],
            "tip_gap": lg["tip_gap"],
            "under_gap": lg["under_gap"],
            "closest_gap": lg["closest_gap"],
            "center_dist": lg["center_dist"],
            "spin": lg["spin"],
            "tilt": lg["tilt"],
            "pen_limit": lg["pen_limit"],
            "pen_jerk": lg["pen_jerk"],
            "pen_dir": lg["pen_dir"],
            "neg_spin_frac": lg["neg_spin_frac"],
            "pen_axis": lg["pen_axis"],
            "pen_track": lg["pen_track"],
            "lag_fail": lg["lag_fail"],
            "tilt_angle": lg["tilt_angle"],
            "policy_loss": pol_m,
            "value_loss": val_m,
            "entropy": ent_m,
            "kl": kl_mean,
            "explained_var": ev.item(),
            "action_std": net.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().mean().item(),
            "lr": lr,
            "sps": T * B / (time.time() - t0),
        }
        mon.log_row(row)
        if writer:
            for k, v in row.items():
                writer.add_scalar(f"train/{k}", v, it)
        print(
            f"it {it:5d} | ep {mon.total_episodes:7d} | S{stage} | rew {row['reward']:6.3f} | "
            f"gap top {row['tip_gap']*100:4.1f}cm under {row['under_gap']*100:4.1f}cm | "
            f"ctr {row['center_dist']*100:4.1f}cm | spin {row['spin']:5.2f} | "
            f"surv {row['survive_rate']*100:3.0f}% | EV {row['explained_var']:5.2f} | {row['sps']:,.0f} sps"
        )

        if stage != prev_stage:
            mon.stage_changes.append((it, stage))
            torch.save({"net": net.state_dict(), "stage": prev_stage}, out / f"model_stage{prev_stage}_done.pt")
            mon.report(f"passed_stage{prev_stage}")
            prev_stage = stage
        elif mon.total_episodes >= next_report:
            mon.report(f"ep{mon.total_episodes}")
            next_report = (mon.total_episodes // args.report_episodes + 1) * args.report_episodes

        if it % args.save_every == 0:
            torch.save({"net": net.state_dict(), "stage": env.stage}, out / f"model_{it}.pt")

    torch.save({"net": net.state_dict(), "stage": env.stage}, out / "model_final.pt")
    mon.report("final")
    print("saved to", out)


def play(args):
    gs.init(backend=gs.gpu, precision="32")
    ck = torch.load(args.play, map_location=gs.device)
    env = Leap_cube(num_envs=1, show_viewer=True, start_stage=ck.get("stage", 3), fixed_stage=True)
    net = ActorCritic(env.num_obs, env.num_actions).to(gs.device)
    net.load_state_dict(ck["net"])
    obs = env.reset()
    while True:
        with torch.no_grad():
            a = net.actor(net.norm(obs))
        obs, *_ = env.step(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--kl", type=float, default=0.01)
    p.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--fixed_stage", action="store_true", help="disable auto curriculum")
    p.add_argument("--no_randomize", action="store_true", help="no observation noise or delays")
    p.add_argument("--report_episodes", type=int, default=4096, help="report+plots every N finished episodes")
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--out", default="runs")
    p.add_argument("--play", default=None, help="checkpoint to visualise")
    args = p.parse_args()
    play(args) if args.play else train(args)
