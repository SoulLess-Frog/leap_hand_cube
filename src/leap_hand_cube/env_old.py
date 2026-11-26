from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import genesis as gs
import numpy as np
import torch

# ============================================================ constants
ASSETS = Path(__file__).resolve().parents[2] / "assets"
HAND_XML = ASSETS / "right_hand.xml"
CUBE_XML = ASSETS / "cube.xml"

PHYSICS_HZ, POLICY_HZ = 300, 30
N_SUBSTEPS = PHYSICS_HZ // POLICY_HZ  # 10 physics steps per policy step
MAX_STEPS = 600  # 600 steps / 30 Hz = 20 s
N_STACK = 3  # frames in the observation

ACTION_SCALE = 0.07  # max change of a joint target per step (rad)
GOALS = np.deg2rad([-90, 90, 180])  # yaw goal, relative to the cube's start orientation
W_ALIGN = 5.0  # the only reward weight

# (lo, hi) in rad, copied from the <position ctrlrange> of each joint class in right_hand.xml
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
JOINT_NAMES = tuple(JOINT_RANGE)  # same order as the actuators in the XML

JOINT_LO = [lo for lo, _ in JOINT_RANGE.values()]
JOINT_HI = [hi for _, hi in JOINT_RANGE.values()]

Q_REF = [
    0.0
] * 16  # TODO: course's reference grasp (all zeros is inside every joint range)

# the cube's start position is read from cube.xml, so the XML stays the single source
_cube_body = ET.parse(CUBE_XML).getroot().find(".//body[@name='cube']")
CUBE_START = [float(x) for x in _cube_body.get("pos").split()]


# ============================================================ maths helpers
def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(B,4) wxyz quaternion -> (B,3,3) rotation matrix."""
    w, x, y, z = q.unbind(-1)
    r = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )  # fmt: skip
    return r.reshape(*q.shape[:-1], 3, 3)


def angles_to_rot_z(a: torch.Tensor) -> torch.Tensor:
    """(B,) angles -> (B,3,3) rotations about the z axis."""
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(*a.shape, 3, 3)


def rot_to_angle(R: torch.Tensor) -> torch.Tensor:
    """Rotation angle (rad) of (B,3,3) rotation matrices."""
    trace = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.acos(torch.clamp((trace - 1) / 2, -1.0, 1.0))


# ============================================================ the env
class Leap_cube:
    def __init__(self, num_envs: int = 4096, show_viewer: bool = False):
        self.num_envs = num_envs
        self.num_actions = 16
        dev = self.device = gs.device

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=1.0 / PHYSICS_HZ, substeps=2),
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

        # --- joint indices and PD gains (set explicitly so they match the XML)
        self.dofs = [self.hand.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES]
        self.palm = self.hand.get_link("palm")

        # --- constants and per-env buffers, all on the GPU
        f32 = torch.float32
        self.q_ref = torch.tensor(Q_REF, dtype=f32, device=dev)
        self.lo = torch.tensor(JOINT_LO, dtype=f32, device=dev)
        self.hi = torch.tensor(JOINT_HI, dtype=f32, device=dev)

        self.goals = torch.tensor(GOALS, dtype=f32, device=dev)
        self.cube_start = torch.tensor(CUBE_START, dtype=f32, device=dev)
        self.cube_quat0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=f32, device=dev)

        self.target_joint_angles = self.q_ref.repeat(num_envs, 1)
        self.R_goal = torch.eye(3, device=dev).repeat(num_envs, 1, 1)

        self.frames = torch.zeros(num_envs, N_STACK, 41, device=dev)
        self.episode_length = torch.zeros(num_envs, dtype=torch.int32, device=dev)

    # ------------------------------------------------------------ observation
    def _frame(self) -> torch.Tensor:
        q = self.hand.get_dofs_position(self.dofs)
        rel = self.cube.get_pos() - self.palm.get_pos()
        R_err = quat_to_mat(self.cube.get_quat()) @ self.R_goal.transpose(-1, -2)

        return torch.cat(
            [
                q - self.q_ref,
                self.target_joint_angles - self.q_ref,
                rel * 10,
                R_err[:, :, :2].reshape(-1, 6),
            ],
            dim=-1,
        )

    def get_observations(self):
        obs = self.frames.flatten(1)  # (B, 3 * 41 = 123)
        try:  # rsl-rl >= 5 expects a TensorDict with a "policy" group
            from tensordict import TensorDict

            return TensorDict({"policy": obs}, batch_size=[self.num_envs])
        except ImportError:
            return {"policy": obs}

    # ------------------------------------------------------------ reset
    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        """Reset only the envs in envs_idx (the others keep running)."""
        n = len(envs_idx)
        if n == 0:
            return
        q0 = self.q_ref.repeat(n, 1)
        # joints back to q_ref, PD target too
        self.hand.set_dofs_position(
            q0, self.dofs, envs_idx=envs_idx, zero_velocity=True
        )
        self.hand.control_dofs_position(q0, self.dofs, envs_idx=envs_idx)
        # cube back on the palm, at rest
        self.cube.set_pos(
            self.cube_start.repeat(n, 1), envs_idx=envs_idx, zero_velocity=True
        )
        self.cube.set_quat(
            self.cube_quat0.repeat(n, 1), envs_idx=envs_idx, zero_velocity=True
        )
        # new episode: target, random yaw goal, step counter
        self.target_joint_angles[envs_idx] = self.q_ref
        angle = self.goals[torch.randint(0, len(self.goals), (n,), device=self.device)]
        self.R_goal[envs_idx] = angles_to_rot_z(angle)
        self.episode_length[envs_idx] = 0
        # first observation after a reset fills the whole history
        self.frames[envs_idx] = self._frame()[envs_idx].unsqueeze(1)

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.get_observations()

    # ------------------------------------------------------------ step
    def step(self, actions: torch.Tensor):
        # action: nudge the joint targets, keep them inside the joint limits
        nudge = ACTION_SCALE * actions.to(self.device).clamp(-1.0, 1.0)
        self.target_joint_angles = torch.clamp(
            self.target_joint_angles + nudge, self.lo, self.hi
        )
        self.hand.control_dofs_position(self.target_joint_angles, self.dofs)
        for _ in range(N_SUBSTEPS):
            self.scene.step()
        self.episode_length += 1

        # observation history: drop the oldest frame, append the newest
        self.frames = torch.cat([self.frames[:, 1:], self._frame().unsqueeze(1)], dim=1)

        # reward: only the turning term. angle = how far the cube is from the goal
        angle = rot_to_angle(
            quat_to_mat(self.cube.get_quat()) @ self.R_goal.transpose(-1, -2)
        )
        reward = W_ALIGN * torch.exp(-angle)

        # done: cube fell (old env: z < 0.12 with the palm at 0.1, i.e. 0.02 above the palm)
        rel = self.cube.get_pos() - self.palm.get_pos()
        fallen = (rel[:, 2] < 0.02) | (rel[:, :2].norm(dim=-1) > 0.15)
        time_out = self.episode_length >= MAX_STEPS
        done = fallen | time_out

        self.reset_idx(
            done.nonzero(as_tuple=False).flatten()
        )  # auto-reset finished envs
        extras = {
            "time_outs": (time_out & ~fallen).float()
        }  # lets PPO bootstrap on time-outs
        return self.get_observations(), reward, done, extras


# ============================================================ smoke test
if __name__ == "__main__":
    gs.init(
        backend=gs.cpu,
        precision="32",
        performance_mode=True,
    )

    # Create one environment with the 3D viewer enabled
    env = Leap_cube(
        num_envs=1,
        show_viewer=True,
    )

    obs = env.reset()

    print("Observation:", obs["policy"].shape)

    for i in range(10000):
        # Random actions to move the fingers
        actions = torch.randn(1, 16, device=gs.device).clamp(-1, 1)

        obs, rew, done, extras = env.step(actions)

        if i % 100 == 0:
            print(f"Step: {i}, Reward: {rew.mean().item():.4f}")
