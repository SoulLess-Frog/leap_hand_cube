"""Shared by train_ppo.py and train_sac.py: networks helpers, run config, videos, monitoring."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import genesis as gs

try:
    from . import env as env_mod
    from .env import CONFIG as ENV_CONFIG, MAX_STEPS, POLICY_HZ, Leap_cube
except ImportError:
    import env as env_mod
    from env import CONFIG as ENV_CONFIG, MAX_STEPS, POLICY_HZ, Leap_cube


# ---- reproducibility -----------------------------------------------------------------
def init_genesis(cpu: bool = False, seed: int | None = None, deterministic: bool = False, **kw) -> None:
    """gs.init with a seed and, optionally, deterministic algorithms.

    seed: seeds python, numpy, torch (CPU + CUDA) and Genesis' own kernels (gs.init does all of it).
    deterministic: Genesis sums contact forces etc. in a fixed order and torch uses deterministic
    kernels, so a run with the same seed repeats bit for bit on the same machine / GPU / versions.
    Slower; without it the same seed gives the same start but GPU runs drift apart over time."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gs.init(backend=gs.cpu if cpu else gs.gpu, precision="32", seed=seed,
            use_deterministic_algorithms=deterministic or None, **kw)


def add_seed_args(p) -> None:
    p.add_argument("--seed", type=int, default=42, help="random seed (saved in config.txt)")
    p.add_argument("--deterministic", action="store_true",
                   help="bit-for-bit repeatable runs with the same --seed (slower)")


# ---- networks ----------------------------------------------------------------------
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


# ---- slurm log -----------------------------------------------------------------------
def adopt_slurm_log(out: Path) -> None:
    """Move this job's Slurm log (TRAIN_LOG, set by run_ppo.sh) into the run folder.

    Slurm keeps writing to the moved file (same open file, same filesystem), so the whole
    job output ends up in runs/<run>/ instead of the project root.
    """
    src = os.environ.get("TRAIN_LOG")
    if not src or not Path(src).is_file():
        return
    dst = out / Path(src).name
    try:
        os.replace(src, dst)
        print(f"slurm log moved to {dst}")
    except OSError as e:
        print(f"WARN: could not move the slurm log into the run folder: {e}")


# ---- run config: what was used, and what changed ---------------------------------
def save_config(out: Path, args, prefix: str, scripts: tuple[str, ...]) -> None:
    """prefix: run-folder prefix ("ppo"/"sac"), so changes.txt compares with the same algorithm.
    scripts: trainer files copied into code/ (env.py and common.py are always copied)."""
    xmls = sorted(env_mod.ASSETS.glob("*.xml"))
    assets = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in xmls}
    cfg = {"note": args.note, "train": vars(args), "env": ENV_CONFIG, "assets": assets}
    prev = sorted(
        (p for p in out.parent.glob(f"{prefix}_*/config.json") if p.parent != out),
        key=lambda p: p.stat().st_mtime,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    lines = [f"note: {args.note or '-'}", "", "[train hyperparameters]"]
    lines += [f"  {k:20s} {v}" for k, v in vars(args).items() if k != "note"]
    lines += ["", "[env / reward constants]  (src/leap_hand_cube/env.py)"]
    lines += [f"  {k:20s} {v}" for k, v in ENV_CONFIG.items()]
    lines += ["", "[asset files]  (sha256 prefix; copies in code/assets/)"]
    lines += [f"  {k:20s} {v}" for k, v in assets.items()]
    (out / "config.txt").write_text("\n".join(lines) + "\n")

    if prev:
        old = json.loads(prev[-1].read_text())
        diff = []
        for sec in ("train", "env", "assets"):
            a, b = old.get(sec, {}), json.loads(json.dumps(cfg[sec]))
            for k in sorted(set(a) | set(b)):
                if k in ("note", "out") or a.get(k) == b.get(k):
                    continue
                if sec == "assets" and sec not in old:
                    continue  # runs from before XML tracking
                diff.append(f"  [{sec}] {k:20s} {a.get(k, '(none)')}  ->  {b.get(k, '(none)')}")
        text = f"compared with {prev[-1].parent.name} (note: {old.get('note') or '-'})\n"
        text += "\n".join(diff) if diff else "  no hyperparameter / reward changes"
    else:
        text = "first run, nothing to compare with"
    (out / "changes.txt").write_text(text + "\n")
    print("changes vs previous run:\n" + text)

    code = out / "code"
    code.mkdir(exist_ok=True)
    shutil.copy(env_mod.__file__, code / "env.py")
    shutil.copy(__file__, code / "common.py")
    for sc in scripts:
        shutil.copy(sc, code / Path(sc).name)
    (code / "assets").mkdir(exist_ok=True)
    for f in xmls:
        shutil.copy(f, code / "assets" / f.name)


# ---- videos ------------------------------------------------------------------------
class VideoRecorder:
    """A separate 1-env scene with a camera; records one full episode of the current policy."""

    def __init__(self, out: Path, randomize: bool):
        self.dir = out / "videos"
        self.dir.mkdir(exist_ok=True)
        self.env = Leap_cube(num_envs=1, randomize=randomize, camera=True)

    @torch.no_grad()
    def record(self, policy, name: str) -> str:
        """policy: raw observation (1, obs) -> action (1, act), deterministic."""
        env, path = self.env, self.dir / f"{name}.mp4"
        obs = env.reset()
        env.cam.start_recording(save_to_filename=str(path), fps=POLICY_HZ)
        ret, spins, steps = 0.0, [], 0
        while True:
            obs, rew, done, ex = env.step(policy(obs))
            ret += rew.item()
            steps += 1
            spins.append(ex["log"]["spin"].item())
            if done.item():
                break
        env.cam.stop_recording()
        lg = ex["log"]
        why = ("cube dropped" if lg["fallen"].item() > 0 else "tilted > 45 deg" if lg["tilt_end"].item() > 0
               else "time limit")
        line = (
            f"{name:16s} return {ret:8.1f}  mean spin {np.mean(spins):5.2f} rad/s  "
            f"length {steps}/{MAX_STEPS} ({steps / POLICY_HZ:.1f} s)  ended: {why}"
        )
        with open(self.dir / "eval.txt", "a") as f:
            f.write(line + "\n")
        return line


# ---- spawn curriculum --------------------------------------------------------------
class SpawnCurriculum:
    """Widen the cube spawn radius as the policy learns to spin (constants in env.py).

    Starts at SPAWN_RADIUS_START; each time the net spin averaged over the last
    SPAWN_CURRICULUM_WINDOW iterations reaches SPAWN_CURRICULUM_SPIN, the radius grows by
    SPAWN_RADIUS_STEP (up to SPAWN_RADIUS) and the average starts over, so every step needs
    a full window measured at the new radius."""

    def __init__(self, env: Leap_cube, enabled: bool = True):
        self.env = env
        self.max = env_mod.SPAWN_RADIUS
        self.spins: deque[float] = deque(maxlen=env_mod.SPAWN_CURRICULUM_WINDOW)
        env.set_spawn_radius(env_mod.SPAWN_RADIUS_START if enabled else self.max)
        print(f"spawn radius {env.spawn_radius * 100:.1f} cm" + ("" if enabled else " (no curriculum)"))

    @property
    def radius(self) -> float:
        return self.env.spawn_radius

    def update(self, spin: float) -> bool:
        """Call once per iteration with its mean net spin; True when the radius grew."""
        if self.radius >= self.max - 1e-9:
            return False
        self.spins.append(spin)
        if len(self.spins) < self.spins.maxlen or np.mean(self.spins) < env_mod.SPAWN_CURRICULUM_SPIN:
            return False
        self.env.set_spawn_radius(min(self.radius + env_mod.SPAWN_RADIUS_STEP, self.max))
        self.spins.clear()
        print(f"spawn radius -> {self.radius * 100:.1f} cm (mean spin {env_mod.SPAWN_CURRICULUM_SPIN}+ "
              f"over {self.spins.maxlen} iterations)")
        return True


class PenaltyCurriculum:
    """Scale the shaping penalties with how well the policy spins (constants in env.py).

    Keeps an EMA (PEN_CURRICULUM_EMA) of each iteration's mean net spin; the scale is PEN_SCALE_START
    at or below PEN_CURRICULUM_SPIN[0] and 1 at or above PEN_CURRICULUM_SPIN[1], linear between, and
    follows the EMA both ways."""

    def __init__(self, env: Leap_cube, enabled: bool = True):
        self.env, self.enabled, self.ema = env, enabled, None
        env.set_penalty_scale(env_mod.PEN_SCALE_START if enabled else 1.0)
        print(f"penalty scale {env.pen_scale:g}" + ("" if enabled else " (no curriculum)"))

    @property
    def scale(self) -> float:
        return self.env.pen_scale

    def update(self, spin: float) -> None:
        """Call once per iteration with its mean net spin."""
        if not self.enabled:
            return
        a = env_mod.PEN_CURRICULUM_EMA
        self.ema = spin if self.ema is None else (1 - a) * self.ema + a * spin
        lo, hi = env_mod.PEN_CURRICULUM_SPIN
        frac = float(np.clip((self.ema - lo) / (hi - lo), 0.0, 1.0))
        self.env.set_penalty_scale(env_mod.PEN_SCALE_START + (1.0 - env_mod.PEN_SCALE_START) * frac)


# ---- monitoring --------------------------------------------------------------------
EP_WINDOW = 1000  # finished episodes behind ep_return / ep_len / survive_rate, the report and model_best


class Monitor:
    """Writes metrics.csv, report.txt and plots/ in the run folder."""

    def __init__(self, out: Path, window: int = EP_WINDOW):
        self.out = out
        (out / "plots").mkdir(exist_ok=True)
        self.rows: list[dict] = []
        self.csv_f = open(out / "metrics.csv", "w", newline="")
        self.csv_w = None
        self.ep_ret = deque(maxlen=window)
        self.ep_len = deque(maxlen=window)
        self.ep_ok = deque(maxlen=window)
        self.total_episodes = 0
        self.report_file = out / "report.txt"

    def add_episodes(self, rets, lens, oks):
        self.ep_ret.extend(rets)
        self.ep_len.extend(lens)
        self.ep_ok.extend(oks)
        self.total_episodes += len(rets)

    def log_row(self, row: dict):
        self.rows.append(row)
        if self.csv_w is None:
            self.csv_w = csv.DictWriter(self.csv_f, fieldnames=list(row))
            self.csv_w.writeheader()
        self.csv_w.writerow(row)
        self.csv_f.flush()

    def _col(self, key):
        return np.array([r[key] for r in self.rows], dtype=float)

    def _trend(self, key, n=40):
        """(mean of last n/2 rows) - (mean of the n/2 before); None if too few rows."""
        v = self._col(key)
        if len(v) < n:
            return None
        h = n // 2
        return v[-h:].mean() - v[-n:-h].mean()

    def health(self) -> list[str]:
        r, msgs = self.rows[-1], []
        if not all(np.isfinite(v) for v in r.values()):
            msgs.append("BAD: NaN/inf in the metrics -> lower the lr in HP or check the reward.")
        t = self._trend("reward")
        if t is None:
            msgs.append("INFO: not enough iterations yet for a reward trend.")
        elif t > 0.01:
            msgs.append(f"GOOD: reward is rising (+{t:.3f} per step over the last 40 iterations).")
        elif t < -0.01:
            msgs.append(f"WARN: reward is falling ({t:.3f}).")
        else:
            msgs.append("INFO: reward is flat.")
        msgs += self.algo_health(r)
        if self.total_episodes > 0:
            tag = "WARN" if r["survive_rate"] < 0.5 else "GOOD"
            msgs.append(f"{tag}: {r['survive_rate']*100:.0f}% of episodes keep the cube to the end.")
        msgs.append(
            f"spin {r['spin']:.2f} rad/s -> "
            + ("GOOD, it is rotating" if r["spin"] > 0.5 else "not rotating yet (want > 0.5)")
        )
        if r["tip_gap"] > env_mod.TIP_GAP_FULL + env_mod.GRASP_FAR_GAP:
            msgs.append(f"WARN: fingertips are far from the cube (tip gap {r['tip_gap']*100:.1f} cm).")
        if r.get("thumb_gap", 0.0) > env_mod.TIP_GAP_FULL + env_mod.GRASP_FAR_GAP / 2:
            msgs.append(f"WARN: the thumb is away from the cube (thumb tip gap {r['thumb_gap']*100:.1f} cm).")
        tilt_start = np.rad2deg(env_mod.TILT_START)
        if r["tilt_angle"] > tilt_start:
            msgs.append(f"WARN: cube is tilted {r['tilt_angle']:.0f} deg on average (penalty starts at {tilt_start:.0f} deg).")
        if r["neg_spin_frac"] > 0.3:
            msgs.append(f"WARN: {r['neg_spin_frac']*100:.0f}% of envs are spinning the wrong way.")
        if r["pen_limit"] < -0.3:
            msgs.append(f"WARN: joints sit near their limits (penalty {r['pen_limit']:.2f}).")
        if r["pen_jerk"] < -0.15:
            msgs.append(f"WARN: movement is jerky (penalty {r['pen_jerk']:.2f}).")
        if r["track_err"] > 5.0:
            msgs.append(f"WARN: joints lag behind their targets ({r['track_err']:.1f} deg mean, "
                        f"{r['track_err_max']:.1f} deg worst joint); fingers may be blocked.")
        return msgs

    # ---- algorithm-specific parts: each trainer subclasses Monitor and fills these in ----
    def algo_health(self, r) -> list[str]:
        """Health messages about the learner itself (critic fit, update size, exploration)."""
        return []

    def algo_line(self, r) -> str:
        """One report line with the learner's numbers."""
        return f"  speed     {r['sps']:,.0f} steps/s"

    def algo_plots(self, draw, ax):
        """Fills ax[9], ax[10], ax[11] and ax[13]."""

    def report(self, tag: str, extra: str | None = None):
        r = self.rows[-1]
        ret = np.array(self.ep_ret) if self.ep_ret else np.zeros(1)
        ln = np.array(self.ep_len) if self.ep_len else np.zeros(1)
        lines = [
            "=" * 72,
            f"REPORT [{tag}]  iter {int(r['iter'])}  episodes {self.total_episodes}",
            f"  episodes  return mean {ret.mean():8.2f}  min {ret.min():8.2f}  max {ret.max():8.2f}   "
            f"length {ln.mean():6.1f}/{MAX_STEPS}   survive {r['survive_rate']*100:.0f}%   (last {len(ret)} episodes)",
            f"  cube      spin {r['spin']:+.2f} rad/s  (wrong way {r['neg_spin_frac']*100:.0f}%)   "
            f"center {r['center_dist']*100:.1f} cm   tilt {r['tilt_angle']:.0f} deg   fall rate {r['fallen']*100:.2f}%/step   "
            f"ended: tilt {r.get('tilt_end', 0.0)*100:.2f}%/step",
            f"  fingers   tip gap {r['tip_gap']*100:.1f} cm   under gap {r['under_gap']*100:.1f} cm   "
            f"summed gap beyond touching {r.get('grasp_err', 0.0)*100:.1f} cm   "
            f"target vs position {r['track_err']:.1f} deg mean, {r['track_err_max']:.1f} deg worst joint",
            f"  rewards   spin {r['r_spin']:+.3f}  center {r['r_center']:+.3f}  grasp {r['r_grasp']:+.3f}  alive {r['r_alive']:+.3f}  "
            f"participate {r.get('r_participate', 0.0):+.3f} ({r.get('tips_participating', 0.0):.1f}/4 tips)",
            f"  thumb     behind {r.get('thumb_behind', 0.0)*100:.0f}% of steps   touching {r.get('thumb_touch', 0.0)*100:.0f}% of steps   "
            f"tip to behind-point {r.get('thumb_target_dist', 0.0)*100:.1f} cm",
            f"  penalties axis {r['pen_axis']:+.3f}  limit {r['pen_limit']:+.3f}  "
            f"jerk {r['pen_jerk']:+.3f}  track {r['pen_track']:+.3f}  fall {r['pen_fall']:+.3f}  "
            f"tilt-end {r.get('pen_tilt_end', 0.0):+.3f}   "
            f"(shaping penalties x{r.get('pen_scale', 1.0):.2f})",
            self.algo_line(r),
            *([f"  video: {extra}"] if extra else []),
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
        fig, ax = plt.subplots(5, 3, figsize=(16, 16))
        ax = ax.ravel()

        def draw(a, keys, title, hline=None, scale=1.0, smooth=10, zoom=False):
            for n, (k, lab) in enumerate(keys):
                y = self._col(k) * scale
                c = f"C{n}"
                if len(y) > smooth:
                    a.plot(it, y, color=c, alpha=0.25)
                    sm = np.convolve(y, np.ones(smooth) / smooth, mode="valid")
                    a.plot(it[smooth - 1 :], sm, color=c, label=lab)
                else:
                    a.plot(it, y, color=c, label=lab)
            if hline is not None:
                a.axhline(hline, color="k", ls="--", lw=1)
            a.set_title(title)
            a.set_xlabel("iteration")
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
            if zoom and len(it) > 20:
                # ignore the first 5% of iterations (start-up spikes) when setting the y range
                ys = np.concatenate([self._col(k)[len(it) // 20 :] * scale for k, _ in keys])
                lo, hi = np.percentile(ys, 1), np.percentile(ys, 99)
                pad = 0.15 * (hi - lo + 1e-6)
                a.set_ylim(min(lo - pad, 0.0), hi + pad)

        cm = 100.0
        # row 1: progress
        draw(ax[0], [("ep_return", "episode return")], "Episode return")
        draw(ax[1], [("ep_len", "episode length")], f"Episode length (steps, {MAX_STEPS} = full)", hline=MAX_STEPS)
        draw(ax[2], [("survive_rate", "kept to the end"), ("fallen", "dropped (per step)"),
                     ("tilt_end", "tilted > 45 deg (per step)")],
             "Episodes: kept to the end / how they ended (fraction)")
        # row 2: cube
        draw(ax[3], [("spin", "net spin (1 s window)"), ("spin_inst", "instantaneous wz")],
             f"Cube spin about +z (rad/s; dashed = {env_mod.TARGET_SPIN:g} reward cap)", hline=env_mod.TARGET_SPIN)
        draw(ax[4], [("center_dist", "cube to center")], "Cube distance to center (cm)", scale=cm)
        tilt_start = np.rad2deg(env_mod.TILT_START)
        draw(ax[5], [("tilt_angle", "tilt")],
             f"Cube tilt (deg; penalty above {tilt_start:.0f}, ends above {np.rad2deg(env_mod.TILT_END):.0f})", hline=tilt_start)
        # row 3: reward terms
        draw(ax[6], [("r_spin", "spin (per-step progress)"), ("r_center", "center"), ("r_grasp", "grasp"), ("r_alive", "alive"),
                     ("r_participate", "tips participating")],
             "Reward terms (per step)")
        draw(ax[7], [("pen_axis", "wrong axis"), ("pen_limit", "joint limits"), ("pen_jerk", "jerk"),
                     ("pen_track", "tracking"), ("pen_fall", "fall"), ("pen_tilt_end", "tilted (ended)")],
             "Penalty terms (per step; shaping x curriculum)", hline=0.0)
        draw(ax[8], [("tip_gap", "fingertips (top)"), ("under_gap", "middle links (under)"), ("thumb_gap", "thumb tip")],
             f"Finger gap to cube (cm; touching < {env_mod.TIP_GAP_FULL*cm:.1f} / {env_mod.UNDER_GAP_FULL*cm:.0f})",
             scale=cm)
        # row 4 (+ ax[13]): algorithm (PPO / SAC)
        self.algo_plots(draw, ax)
        # row 5: joints / losses / speed
        draw(ax[12], [("track_err", "mean over joints"), ("track_err_max", "worst joint")],
             "Target vs position: joint tracking error (deg)", hline=0.0)
        draw(ax[14], [("sps", "steps/s")], "Sim speed (a sudden drop = shared GPU)")
        fig.suptitle(f"{tag} | iter {int(it[-1])} | episodes {self.total_episodes}")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(self.out / "plots" / f"iter{int(it[-1]):06d}_{tag}.png", dpi=90)
        fig.savefig(self.out / "plots" / "latest.png", dpi=90)
        plt.close(fig)
