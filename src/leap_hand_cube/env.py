from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import genesis as gs
import numpy as np
import torch

ASSETS = Path(__file__).resolve().parents[2] / "assets"
HAND_XML = ASSETS / "right_hand.xml"
CUBE_XML = ASSETS / "cube.xml"
CUBE_MESH = ASSETS / "cube_stuff" / "dex_cube.obj"
CUBE_MESH_SCALE = 0.029

PHYSICS_HZ, POLICY_HZ = 300, 30
N_SUBSTEPS = PHYSICS_HZ // POLICY_HZ
MAX_STEPS = 1800
N_STACK = 5
HIST = 3
CUBE_POS_NOISE = 0.003
CUBE_ROT_NOISE = 0.05
JOINT_NOISE = 0.01
CAM_DELAY = (1, 2)
JOINT_DELAY = (0, 1)

ACTION_SCALE = 0.05

EDGE_FRACTION = 0.6
EDGE_BAND = 0.008
SPAWN_INSET = 0.01
SPAWN_EXCLUDE = 0.015
SPAWN_GRID = 0.002
TIP_SIGMA = 0.04
CENTER_SIGMA = 0.02
TARGET_SPIN = 3.0

W_TIP = 3.0
W_CENTER = 3.0
W_SPIN = 12.0
W_ALIVE = 0.5
FALL_PENALTY = 5.0

W_WRONG_DIR = 6.0
W_WRONG_AXIS = 4.0
TILT_START = float(np.deg2rad(30.0))
TRACK_LIMIT = float(np.deg2rad(10.0))
TRACK_FAIL_PENALTY = 250.0
W_LIMIT = 0.5
W_JERK = 0.3
W_TRACK = 0.3
TRACK_SCALE = 0.2
LIMIT_MARGIN = float(np.deg2rad(10.0))
PENALTY_STAGES = (1, 2, 3)

CURRICULUM_EVERY = 100
ADVANCE_SUCCESS_RATE = 0.95
MIN_FINISHED = 200
SUCCESS_HOLD_STEPS = 15
SUCCESS_BONUS = 10.0
TIP_GAP_ADVANCE = 0.02
UNDER_GAP_ADVANCE = 0.03
ADVANCE_CENTER_DIST = 0.015

TIP_LINKS = ("if_ds", "mf_ds", "rf_ds", "th_ds")
UNDER_LINKS = ("if_md", "mf_md", "rf_md", "th_px")
W_TOP_PART = 0.6

_FINGER = {
    "mcp": (-0.314, 2.23),
    "rot": (-1.047, 1.047),
    "pip": (-0.506, 1.885),
    "dip": (-0.366, 2.042),
}
_THUMB = {
    "cmc": (-0.349, 2.094),
    "axl": (-0.349, 2.094),
    "mcp": (-0.47, 2.443),
    "ipl": (-1.34, 1.88),
}

JOINT_RANGE = {f"{f}_{j}": r for f in ("if", "mf", "rf") for j, r in _FINGER.items()}
JOINT_RANGE |= {f"th_{j}": r for j, r in _THUMB.items()}
JOINT_NAMES = tuple(JOINT_RANGE)

JOINT_LO = [lo for lo, _ in JOINT_RANGE.values()]
JOINT_HI = [hi for _, hi in JOINT_RANGE.values()]

Q_REF = [0.0] * 16

_cube_body = ET.parse(CUBE_XML).getroot().find(".//body[@name='cube']")
CUBE_START = [float(x) for x in _cube_body.get("pos").split()]

_hand_root = ET.parse(HAND_XML).getroot()


def _cube_box():
    v = np.array(
        [
            [float(x) for x in line.split()[1:4]]
            for line in open(CUBE_MESH)
            if line.startswith("v ")
        ]
    )
    lo, hi = v.min(0) * CUBE_MESH_SCALE, v.max(0) * CUBE_MESH_SCALE
    return (hi - lo) / 2, (hi + lo) / 2


def _link_surface_points(link_name):
    body = _hand_root.find(f".//body[@name='{link_name}']")
    grid = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float
    )
    pts = []
    for g in body.findall("geom"):
        if "collision" in (g.get("name") or "") and g.get("type") == "box":
            size = np.array(g.get("size").split(), float)
            pos = np.array(g.get("pos").split(), float)
            pts.append(pos + grid * size)
    return np.concatenate(pts)


def _palm_spawn_points():
    palm = _hand_root.find(".//body[@name='palm']")
    px, py, pz = [float(x) for x in palm.get("pos").split()]
    boxes = []
    for g in palm.findall("geom"):
        if "collision" not in (g.get("name") or "") or g.get("type") != "box":
            continue
        size = np.array(g.get("size").split(), float)
        pos = np.array(g.get("pos").split(), float)
        q = [float(x) for x in g.get("quat", "1 0 0 0").split()]
        if abs(q[1]) > 1e-6 or abs(q[2]) > 1e-6:
            continue
        boxes.append((pos, size, 2 * np.arctan2(q[3], q[0]), pz + size[2] - pos[2]))
    best = max(b[3] for b in boxes)
    boxes = [b for b in boxes if b[3] > best - 0.003]

    def inside(P):
        m = np.zeros(len(P), bool)
        for pos, size, yaw, _ in boxes:
            d = P - pos[:2]
            c, s_ = np.cos(-yaw), np.sin(-yaw)
            u = c * d[:, 0] - s_ * d[:, 1]
            v = s_ * d[:, 0] + c * d[:, 1]
            m |= (np.abs(u) <= size[0]) & (np.abs(v) <= size[1])
        return m

    lo = np.min([b[0][:2] - b[1][:2] for b in boxes], axis=0) - 0.03
    hi = np.max([b[0][:2] + b[1][:2] for b in boxes], axis=0) + 0.03
    gx, gy = np.meshgrid(
        np.arange(lo[0], hi[0], SPAWN_GRID), np.arange(lo[1], hi[1], SPAWN_GRID)
    )
    P = np.stack([gx.ravel(), gy.ravel()], axis=1)
    m = inside(P)
    ins, out = P[m], P[~m]
    dist = np.sqrt(((ins[:, None, :] - out[None, :, :]) ** 2).sum(-1)).min(1)
    keep = dist >= SPAWN_INSET
    ins, dist = ins[keep], dist[keep]
    world = np.stack([px + ins[:, 0], py - ins[:, 1]], axis=1)
    far = np.linalg.norm(world - np.array(CUBE_START[:2]), axis=1) >= SPAWN_EXCLUDE
    full = world
    world, dist = world[far], dist[far]
    edge = dist <= SPAWN_INSET + EDGE_BAND
    return world, world[edge], full


FRAME_DIM = 16 + 16 + 3 + 6 + 3
OBS_DIM = N_STACK * FRAME_DIM


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(B,4) wxyz quaternion -> (B,3,3) rotation matrix."""
    w, x, y, z = q.unbind(-1)
    r = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return r.reshape(*q.shape[:-1], 3, 3)


def yaw_to_quat(a: torch.Tensor) -> torch.Tensor:
    """(B,) yaw angles -> (B,4) wxyz quaternions about z."""
    z = torch.zeros_like(a)
    return torch.stack([torch.cos(a / 2), z, z, torch.sin(a / 2)], dim=-1)


class Leap_cube:
    def __init__(
        self,
        num_envs: int = 2048,
        show_viewer: bool = False,
        start_stage: int = 1,
        fixed_stage: bool = False,
        randomize: bool = True,
    ):
        self.randomize = randomize
        self.num_envs = num_envs
        self.num_actions = 16
        self.num_obs = OBS_DIM
        dev = self.device = gs.device

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=1.0 / PHYSICS_HZ, substeps=1),
            show_viewer=show_viewer,
            rigid_options=gs.options.RigidOptions(
                friction_cone=gs.friction_cone.elliptic,
            ),
        )

        self.hand = self.scene.add_entity(gs.morphs.MJCF(file=str(HAND_XML)))
        self.cube = self.scene.add_entity(gs.morphs.MJCF(file=str(CUBE_XML)))
        self.scene.build(n_envs=num_envs)

        assert self.hand.n_dofs == 16, "palm must be fixed: expected 16 hand dofs"
        assert self.cube.n_dofs == 6, "cube must be a free body: expected 6 dofs"

        self.dofs = [self.hand.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES]
        self.palm = self.hand.get_link("palm")
        self.tip_links = [self.hand.get_link(n) for n in TIP_LINKS]
        self.under_links = [self.hand.get_link(n) for n in UNDER_LINKS]

        f32 = torch.float32
        self.q_ref = torch.tensor(Q_REF, dtype=f32, device=dev)
        self.lo = torch.tensor(JOINT_LO, dtype=f32, device=dev)
        self.hi = torch.tensor(JOINT_HI, dtype=f32, device=dev)

        self.cube_start = torch.tensor(CUBE_START, dtype=f32, device=dev)
        self.center_rel = self.cube_start - self.palm.get_pos()[0]

        self.target_joint_angles = self.q_ref.repeat(num_envs, 1)
        self.frames = torch.zeros(num_envs, N_STACK, FRAME_DIM, device=dev)
        self.hist_cube = torch.zeros(num_envs, HIST, 9, device=dev)
        self.hist_q = torch.zeros(num_envs, HIST, 16, device=dev)
        self.cam_delay = torch.zeros(num_envs, dtype=torch.long, device=dev)
        self.joint_delay = torch.zeros(num_envs, dtype=torch.long, device=dev)
        self.env_ids = torch.arange(num_envs, device=dev)
        self.prev_action = torch.zeros(num_envs, 16, device=dev)

        palm_pts, palm_edge_pts, palm_full_pts = _palm_spawn_points()
        self.palm_full_pts = torch.tensor(palm_full_pts, dtype=f32, device=dev)
        self.palm_pts = torch.tensor(palm_pts, dtype=f32, device=dev)
        self.palm_edge_pts = torch.tensor(palm_edge_pts, dtype=f32, device=dev)

        half, center = _cube_box()
        self.cube_half = torch.tensor(half, dtype=f32, device=dev)
        self.cube_center = torch.tensor(center, dtype=f32, device=dev)
        self.tip_surface = [
            torch.tensor(_link_surface_points(n), dtype=f32, device=dev)
            for n in TIP_LINKS
        ]
        self.under_surface = [
            torch.tensor(_link_surface_points(n), dtype=f32, device=dev)
            for n in UNDER_LINKS
        ]
        self.episode_length = torch.zeros(num_envs, dtype=torch.int32, device=dev)

        self.stage = start_stage
        self.fixed_stage = fixed_stage
        self.fin = torch.zeros((), device=dev)
        self.suc = torch.zeros((), device=dev)
        self.success_count = torch.zeros(num_envs, dtype=torch.int32, device=dev)
        self._steps = 0

    def _surface_gap(self, links, surface_points) -> torch.Tensor:
        cube_pos = self.cube.get_pos()
        Rc = quat_to_mat(self.cube.get_quat())
        out = []
        for link, pts in zip(links, surface_points):
            Rl = quat_to_mat(link.get_quat())
            world = link.get_pos()[:, None, :] + torch.einsum("bij,pj->bpi", Rl, pts)
            local = (
                torch.einsum("bji,bpj->bpi", Rc, world - cube_pos[:, None, :])
                - self.cube_center
            )
            d = local.abs() - self.cube_half
            dist = d.clamp(min=0.0).norm(dim=-1) + d.max(dim=-1).values.clamp(max=0.0)
            out.append(dist.min(dim=1).values)
        return torch.stack(out, dim=1)

    def _stage_onehot(self) -> torch.Tensor:
        oh = torch.zeros(self.num_envs, 3, device=self.device)
        oh[:, self.stage - 1] = 1.0
        return oh

    def _measure(self):
        q = self.hand.get_dofs_position(self.dofs)
        rel = self.cube.get_pos() - self.palm.get_pos()
        R = quat_to_mat(self.cube.get_quat())
        return torch.cat([rel, R[:, :, :2].reshape(-1, 6)], dim=-1), q

    def _push_history(self, cube, q):
        self.hist_cube = torch.cat([cube[:, None], self.hist_cube[:, :-1]], dim=1)
        self.hist_q = torch.cat([q[:, None], self.hist_q[:, :-1]], dim=1)

    def _frame(self) -> torch.Tensor:
        cube = self.hist_cube[self.env_ids, self.cam_delay]
        q = self.hist_q[self.env_ids, self.joint_delay]
        if self.randomize:
            n = self.num_envs
            w = torch.randn(n, 3, device=self.device) * CUBE_ROT_NOISE
            z = torch.zeros(n, device=self.device)
            K = torch.stack(
                [z, -w[:, 2], w[:, 1], w[:, 2], z, -w[:, 0], -w[:, 1], w[:, 0], z],
                dim=-1,
            ).reshape(n, 3, 3)
            rot = (torch.linalg.matrix_exp(K) @ cube[:, 3:].reshape(n, 3, 2)).reshape(
                n, 6
            )
            pos = cube[:, :3] + torch.randn(n, 3, device=self.device) * CUBE_POS_NOISE
            cube = torch.cat([pos, rot], dim=-1)
            q = q + torch.randn_like(q) * JOINT_NOISE
        return torch.cat(
            [
                q - self.q_ref,
                self.target_joint_angles - self.q_ref,
                cube[:, :3] * 10,
                cube[:, 3:],
                self._stage_onehot(),
            ],
            dim=-1,
        )

    def get_observations(self) -> torch.Tensor:
        return self.frames.flatten(1)

    def _sample_palm(self, n: int) -> torch.Tensor:
        dev = self.device
        use_edge = torch.rand(n, device=dev) < EDGE_FRACTION
        i_all = torch.randint(0, len(self.palm_pts), (n,), device=dev)
        i_edge = torch.randint(0, len(self.palm_edge_pts), (n,), device=dev)
        xy = torch.where(
            use_edge[:, None], self.palm_edge_pts[i_edge], self.palm_pts[i_all]
        )
        return xy + (torch.rand(n, 2, device=dev) - 0.5) * SPAWN_GRID

    def _sample_palm_uniform(self, n: int) -> torch.Tensor:
        dev = self.device
        i = torch.randint(0, len(self.palm_full_pts), (n,), device=dev)
        return self.palm_full_pts[i] + (torch.rand(n, 2, device=dev) - 0.5) * SPAWN_GRID

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        n = len(envs_idx)
        if n == 0:
            return
        q0 = self.q_ref.repeat(n, 1)
        self.hand.set_dofs_position(
            q0, self.dofs, envs_idx=envs_idx, zero_velocity=True
        )
        self.hand.control_dofs_position(q0, self.dofs, envs_idx=envs_idx)

        pos = self.cube_start.repeat(n, 1)
        if self.stage == 2:
            pos[:, :2] = self._sample_palm(n)
        elif self.stage == 3:
            pos[:, :2] = self._sample_palm_uniform(n)
        yaw = (
            torch.rand(n, device=self.device) * 2 * np.pi
            if self.stage >= 2
            else torch.zeros(n, device=self.device)
        )
        self.cube.set_pos(pos, envs_idx=envs_idx, zero_velocity=True)
        self.cube.set_quat(yaw_to_quat(yaw), envs_idx=envs_idx, zero_velocity=True)

        self.target_joint_angles[envs_idx] = self.q_ref
        self.episode_length[envs_idx] = 0
        self.prev_action[envs_idx] = 0.0
        self.success_count[envs_idx] = 0
        cube, q_now = self._measure()
        self.hist_cube[envs_idx] = cube[envs_idx][:, None].repeat(1, HIST, 1)
        self.hist_q[envs_idx] = q_now[envs_idx][:, None].repeat(1, HIST, 1)
        if self.randomize:
            self.cam_delay[envs_idx] = torch.randint(
                CAM_DELAY[0], CAM_DELAY[1] + 1, (n,), device=self.device
            )
            self.joint_delay[envs_idx] = torch.randint(
                JOINT_DELAY[0], JOINT_DELAY[1] + 1, (n,), device=self.device
            )
        else:
            self.cam_delay[envs_idx] = 0
            self.joint_delay[envs_idx] = 0
        self.frames[envs_idx] = self._frame()[envs_idx].unsqueeze(1)

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.get_observations()

    def _penalties(self, q, action, ang, tilt_ang):
        """Weighted, positive penalty terms (B,) each."""
        dist = torch.minimum(q - self.lo, self.hi - q)
        depth = torch.clamp(LIMIT_MARGIN - dist, min=0.0) / LIMIT_MARGIN
        pen_limit = W_LIMIT * depth.sum(-1)
        pen_jerk = W_JERK * (action - self.prev_action).pow(2).mean(-1)
        pen_dir = W_WRONG_DIR * torch.clamp(-ang[:, 2], 0.0, TARGET_SPIN) / TARGET_SPIN
        pen_axis = W_WRONG_AXIS * torch.clamp(
            (tilt_ang - TILT_START) / (np.pi / 2 - TILT_START), 0.0, 1.0
        )
        gap = (self.target_joint_angles - q) / TRACK_SCALE
        pen_track = W_TRACK * gap.pow(2).mean(-1).clamp(max=4.0)
        return pen_limit, pen_jerk, pen_dir, pen_axis, pen_track

    def _reward(self, rel, gap_tip, gap_under, ang, pens):
        ctr_err = (rel[:, :2] - self.center_rel[:2]).norm(dim=-1)
        center = torch.exp(-ctr_err / CENTER_SIGMA)
        pen_limit, pen_jerk, pen_dir, pen_axis, pen_track = pens

        if self.stage == 1:
            e_tip = torch.clamp(gap_tip - TIP_GAP_ADVANCE, min=0.0)
            e_under = torch.clamp(gap_under - UNDER_GAP_ADVANCE, min=0.0)
            grasp = W_TOP_PART * torch.exp(-e_tip / TIP_SIGMA).mean(-1) + (
                1.0 - W_TOP_PART
            ) * torch.exp(-e_under / TIP_SIGMA).mean(-1)
            rew = W_TIP * grasp + W_ALIVE
        elif self.stage == 2:
            rew = W_CENTER * center + W_ALIVE
        else:
            spin = torch.clamp(ang[:, 2], 0.0, TARGET_SPIN) / TARGET_SPIN
            rew = W_SPIN * spin - pen_dir - pen_axis + W_CENTER * center + W_ALIVE
        if self.stage in PENALTY_STAGES:
            rew = rew - pen_limit - pen_jerk - pen_track
        return rew, ctr_err

    def _update_curriculum(self):
        if self.fixed_stage or self.stage == 3 or self._steps % CURRICULUM_EVERY:
            return
        fin, suc = self.fin.item(), self.suc.item()
        if fin >= MIN_FINISHED and suc / fin >= ADVANCE_SUCCESS_RATE:
            self.stage += 1
            self.fin.zero_()
            self.suc.zero_()

    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device).clamp(-1.0, 1.0)
        nudge = ACTION_SCALE * actions
        self.target_joint_angles = torch.clamp(
            self.target_joint_angles + nudge, self.lo, self.hi
        )
        self.hand.control_dofs_position(self.target_joint_angles, self.dofs)
        for _ in range(N_SUBSTEPS):
            self.scene.step()
        self.episode_length += 1
        self._steps += 1

        cube_now, q_now = self._measure()
        self._push_history(cube_now, q_now)
        self.frames = torch.cat([self.frames[:, 1:], self._frame().unsqueeze(1)], dim=1)

        cube_pos = self.cube.get_pos()
        rel = cube_pos - self.palm.get_pos()
        ang = self.cube.get_ang()
        wz = ang[:, 2]
        q = self.hand.get_dofs_position(self.dofs)
        up = quat_to_mat(self.cube.get_quat())[:, 2, 2].clamp(-1.0, 1.0)
        tilt_ang = torch.acos(up)
        pens = self._penalties(q, actions, ang, tilt_ang)

        gap_tip = self._surface_gap(self.tip_links, self.tip_surface)
        gap_under = self._surface_gap(self.under_links, self.under_surface)

        reward, ctr_err = self._reward(rel, gap_tip, gap_under, ang, pens)
        self.prev_action = actions.clone()

        fallen = (rel[:, 2] < 0.02) | (rel[:, :2].norm(dim=-1) > 0.15)
        lagged = (self.target_joint_angles - q).abs().max(dim=-1).values > TRACK_LIMIT
        if self.stage == 1:
            ok = (gap_tip.mean(-1) < TIP_GAP_ADVANCE) & (
                gap_under.mean(-1) < UNDER_GAP_ADVANCE
            )
        elif self.stage == 2:
            ok = ctr_err < ADVANCE_CENTER_DIST
        else:
            ok = torch.zeros_like(fallen)
        self.success_count = torch.where(
            ok & ~fallen & ~lagged, self.success_count + 1, torch.zeros_like(self.success_count)
        )
        success = self.success_count >= SUCCESS_HOLD_STEPS

        reward = (
            reward
            - FALL_PENALTY * fallen.float()
            - TRACK_FAIL_PENALTY * lagged.float()
            + SUCCESS_BONUS * success.float()
        )
        time_out = self.episode_length >= MAX_STEPS
        done = fallen | lagged | time_out | success

        self.fin = self.fin * 0.99 + done.sum()
        self.suc = self.suc * 0.99 + success.sum()
        self._update_curriculum()

        self.reset_idx(done.nonzero(as_tuple=False).flatten())
        extras = {
            "time_outs": ((time_out | success) & ~fallen & ~lagged).float(),
            "successes": success.float(),
            "log": {
                "stage": float(self.stage),
                "tip_gap": gap_tip.mean().item(),
                "under_gap": gap_under.mean().item(),
                "closest_gap": torch.minimum(gap_tip, gap_under)
                .min(dim=1)
                .values.mean()
                .item(),
                "center_dist": ctr_err.mean().item(),
                "spin": wz.mean().item(),
                "tilt": ang[:, :2].norm(dim=-1).mean().item(),
                "pen_limit": pens[0].mean().item(),
                "pen_jerk": pens[1].mean().item(),
                "pen_dir": pens[2].mean().item(),
                "pen_axis": pens[3].mean().item(),
                "pen_track": pens[4].mean().item(),
                "neg_spin_frac": (wz < 0.0).float().mean().item(),
                "fallen": fallen.float().mean().item(),
                "lag_fail": lagged.float().mean().item(),
                "tilt_angle": torch.rad2deg(tilt_ang).mean().item(),
            },
        }
        return self.get_observations(), reward, done, extras


if __name__ == "__main__":
    gs.init(backend=gs.cpu, precision="32", performance_mode=True)
    env = Leap_cube(num_envs=1, show_viewer=True)
    obs = env.reset()
    print("Observation:", obs.shape)
    for i in range(10000):
        actions = torch.randn(1, 16, device=gs.device).clamp(-1, 1)
        obs, rew, done, extras = env.step(actions)
        if i % 100 == 0:
            print(f"Step: {i}, Reward: {rew.mean().item():.4f}, stage: {env.stage}")
