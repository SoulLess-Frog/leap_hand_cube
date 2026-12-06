"""LEAP hand cube env: spin the cube about +z while keeping it centered on the palm."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import genesis as gs
import numpy as np
import torch

ASSETS = Path(__file__).resolve().parents[2] / "assets"
HAND_XML = ASSETS / "right_hand.xml"
CUBE_XML = ASSETS / "cube.xml"

# ---- simulation -------------------------------------------------------------
PHYSICS_HZ, POLICY_HZ = 300, 30
N_SUBSTEPS = PHYSICS_HZ // POLICY_HZ
MAX_STEPS = 1800
# Max joint-target change per policy step. The course policy moves targets at most
# 0.0417 rad per 20 Hz step = 0.83 rad/s; the same speed at POLICY_HZ:
MAX_TARGET_SPEED = 0.0417 * 20  # rad/s
ACTION_SCALE = MAX_TARGET_SPEED / POLICY_HZ  # 0.0278 rad per step at 30 Hz

# ---- observation + sim-to-real randomisation ---------------------------------
N_STACK = 5
CUBE_POS_NOISE = 0.003
CUBE_ROT_NOISE = 0.05
JOINT_NOISE = 0.01
CAM_DELAY = (1, 4)  # policy steps (33-133 ms at 30 Hz); D435 RGB ~66 ms + pose estimation
JOINT_DELAY = (0, 1)
HIST = max(CAM_DELAY[1], JOINT_DELAY[1]) + 1  # past measurements kept, enough for the largest delay

# ---- physics randomisation ---------------------------------------------------------------------
# Every range is HALF as wide as the course values (class 07 visual-yaw env.yaml), around the same
# midpoint: fine-tuning with the full ranges collapsed the spin (ppo_1129_232728). Course values:
# friction 0.6-1.4, cube mass x0.7-1.4, COM 2 mm, link mass x0.8-1.2, joint friction x0.5-1.8,
# damping x0.6-1.6, effort 0.26235-0.32065 Nm, armature 0.000989-0.001838, PD x0.9-1.1, delay 25-75 ms.
# Only with randomize=True. "reset": new values every episode, "startup": once per env.
# Contact friction. Genesis gives a contact the LARGER friction of its two geoms, so the cube is set
# to CUBE_FRICTION, below every hand value: the hand side alone decides each cube contact.
# HAND_FRICTION: the palm and every finger link except the fingertips, one value per env.
# TIP_FRICTION: every geom of the 4 distal links (fingertip pad and distal boxes), drawn separately
# for each fingertip. Together they replace all friction values of right_hand.xml.
# randomize=True: new values every episode (reset); randomize=False: the middle of each range.
CUBE_FRICTION = 0.01  # Genesis' own lower bound for a contact
HAND_FRICTION = (0.1, 0.3)
TIP_FRICTION = (0.2, 0.4)
DR_CUBE_MASS = (0.875, 1.225)  # x nominal (85 g -> 74-104 g)
DR_CUBE_COM = 0.001  # m, +- on each axis
DR_LINK_MASS = (0.9, 1.1)  # x nominal, each hand link
DR_JOINT_FRICTION = (0.825, 1.475)  # x nominal frictionloss, each joint
DR_JOINT_DAMPING = (0.85, 1.35)  # x nominal damping, each joint
DR_EFFORT = (0.276925, 0.306075)  # Nm, motor torque limit (absolute), each joint
DR_ARMATURE = (0.00120125, 0.00162575)  # kg m^2, reflected motor inertia (absolute), startup
DR_PD_GAINS = (0.95, 1.05)  # x nominal kp and kv, each joint, startup
ACT_DELAY = (0.0375, 0.0625)  # s between the policy's target and the motors receiving it

# ---- cube spawn ----------------------------------------------------------------
SPAWN_INSET = 0.01
SPAWN_GRID = 0.002
SPAWN_RADIUS = 0.03  # m; spawn only within this distance of the center (cube.xml start xy = centering target)
# Spawn-radius curriculum (training only, see SpawnCurriculum in common.py): start at
# SPAWN_RADIUS_START and widen by SPAWN_RADIUS_STEP each time the net spin, averaged over the
# last SPAWN_CURRICULUM_WINDOW iterations, reaches SPAWN_CURRICULUM_SPIN, up to SPAWN_RADIUS.
SPAWN_RADIUS_START = 0.01
SPAWN_RADIUS_STEP = 0.001
SPAWN_CURRICULUM_SPIN = 0.4  # rad/s
SPAWN_CURRICULUM_WINDOW = 20  # iterations

# ---- cube size randomisation ---------------------------------------------------------
# Edge length (m). Each block of envs gets one of CUBE_SIZE_N sizes evenly spaced over
# this range (Genesis heterogeneous entity), fixed for the whole run. Mass stays as in cube.xml.
CUBE_SIZE_RANGE = (0.059, 0.061)
CUBE_SIZE_N = 3  # 1 mm steps: 59, 60, 61 mm

# ---- reward --------------------------------------------------------------------
# Progress terms: each pays for the change of this policy step, + toward the goal and - away from it,
# with the same weight both ways. Holding still pays 0, and going away and back sums to ~0, so none of
# them can be farmed by rocking.
#   r_spin   = W_SPIN * clamp(yaw_rate, SPIN_REWARD_FLOOR, TARGET_SPIN) / TARGET_SPIN
#   r_center = W_CENTER * (center_err_prev^2 - center_err^2)   center_err: cube xy distance to the
#              center (m). Squared, so the same 1 mm step pays (and costs) more the further out it is.
#   r_grasp  = W_GRASP * (grasp_err_prev - grasp_err)      grasp_err: sum over the 8 grasp links of the
#              gap beyond that link's full-reward gap (m); 0 when every link touches
# Only the forward spin is capped, so slow-forward / fast-back cannot farm it; the floor only guards
# against a yaw-reading jump when the cube tips over. r_center / r_grasp pay 0 on the first step after
# a reset (no previous value).
TARGET_SPIN = 0.5  # rad/s about +z that earns the full spin reward
SPIN_REWARD_FLOOR = -10.0  # rad/s
SPIN_WINDOW = 30  # policy steps (1 s at 30 Hz); net spin over it: logs, spawn / penalty curricula
W_SPIN = 8.0
W_CENTER = 7500.0  # per m^2: a 1 mm step pays +-0.075 at 0.5 cm out, +-0.3 at 2 cm, +-0.6 at 4 cm
W_GRASP = 100.0  # per m of summed link gap: 1 mm closer (summed over links) pays +0.1
TIP_GAP_FULL = 0.015  # m; tip-link gaps below this count as touching
UNDER_GAP_FULL = 0.03  # m; under-link gaps below this count as touching
TIP_LINKS = ("if_ds", "mf_ds", "rf_ds", "th_ds")
UNDER_LINKS = ("if_md", "mf_md", "rf_md", "th_px")
GRASP_FAR_GAP = 0.03  # m beyond TIP_GAP_FULL: training health check warns that the tips are far
W_ALIVE = 0.5  # r_alive = W_ALIVE every step the episode goes on
# Fingertip participation: a tip participates if it touched the cube (gap < PARTICIPATE_GAP; the thumb
# uses its th_tip mesh) in the last PARTICIPATE_WINDOW steps.
#   r_participate = W_PARTICIPATE * (n_participating / 4) ** PARTICIPATE_POWER
W_PARTICIPATE = 2.0
PARTICIPATE_WINDOW = 60  # 2 s at 30 Hz
PARTICIPATE_GAP = 0.005  # m
PARTICIPATE_POWER = 3.0
W_WRONG_AXIS = 4.0
TILT_START = float(np.deg2rad(15.0))  # wrong-axis penalty starts above this tilt
W_LIMIT = 0.5
LIMIT_MARGIN = float(np.deg2rad(10.0))
W_JERK = 0.3
W_TRACK = 2.0  # target-vs-position penalty at full strength (worst joint)
TRACK_START = float(np.deg2rad(10.0))  # joint error where the penalty starts
TRACK_CAP = float(np.deg2rad(20.0))  # joint error where it reaches -W_TRACK
# joints whose actuators saturate at larger errors (23-38 deg) get a wider window
TRACK_WIDE_JOINTS = ("if_rot", "mf_rot", "rf_rot", "rf_dip")
TRACK_WIDE_START = float(np.deg2rad(30.0))
TRACK_WIDE_CAP = float(np.deg2rad(40.0))
# Episode ends with a one-off penalty (not bootstrapped as a time-out) when the cube falls or tilts
# more than TILT_END.
FALL_PENALTY = 100.0
TILT_END = float(np.deg2rad(45.0))
TILT_END_PENALTY = 100.0
# Penalty curriculum: the shaping penalties (axis, limit, jerk, track) are multiplied by
# a scale rising from PEN_SCALE_START to 1 as the mean net spin (EMA over iterations) goes from
# PEN_CURRICULUM_SPIN[0] to [1]. End penalties are not scaled. Set by the trainer (common.PenaltyCurriculum);
# off by default (HP['pen_curriculum'] in train_ppo.py), then the scale stays 1.
PEN_SCALE_START = 0.1
PEN_CURRICULUM_SPIN = (0.05, 0.4)  # rad/s
PEN_CURRICULUM_EMA = 0.05
# Thumb diagnostics (logged only). "Behind": the th_tip mesh center is past the cube's -y face (the
# thumb's side) by more than half edge - THUMB_BEHIND_INSET, within half edge + THUMB_BEHIND_INSET in
# x, not above the top, and within THUMB_BEHIND_GAP. "Touch": tip gap < THUMB_TOUCH_GAP. Target: a
# point THUMB_TARGET_OFFSET behind the -y face at the cube's center height.
THUMB_BEHIND_INSET = 0.005  # m
THUMB_BEHIND_GAP = 0.03  # m
THUMB_TOUCH_GAP = 0.005  # m
THUMB_TARGET_OFFSET = 0.012  # m

# ---- course grasp start (off by default; needs assets/course_class06/grasp_cache.npz) ----------
# GRASP_START: episodes start from the course grasp cache (449 cached grasps of a 58 mm cube: joint
# angles + cube pose, recorded in the course sim whose palm sits 10 cm higher) instead of the open hand
# with the cube on the palm; the centering target becomes the cached cubes' mean xy.
GRASP_START = False
COURSE_DIR = ASSETS / "course_class06"

# Everything above is written to the run folder (config.json / config.txt).
CONFIG = {
    k: v
    for k, v in dict(globals()).items()
    if k.isupper() and isinstance(v, (int, float, tuple))
}

# Joint ranges = the real right LEAP hand's limits (course deployment limits, same as
# right_hand.xml), so the policy never learns poses the hardware cannot reach.
_FINGER = {
    "mcp": (-0.2618, 1.9199),
    "rot": (-0.5236, 0.5236),
    "pip": (-0.2618, 1.9199),
    "dip": (-0.2618, 1.9199),
}
_THUMB = {
    "cmc": (0.0, 1.571),
    "axl": (0.0, 1.571),
    "mcp": (-0.3491, 1.7453),
    "ipl": (-0.3491, 1.7453),
}
JOINT_RANGE = {f"{f}_{j}": r for f in ("if", "mf", "rf") for j, r in _FINGER.items()}
JOINT_RANGE |= {f"th_{j}": r for j, r in _THUMB.items()}
JOINT_NAMES = tuple(JOINT_RANGE)
JOINT_LO = [lo for lo, _ in JOINT_RANGE.values()]
JOINT_HI = [hi for _, hi in JOINT_RANGE.values()]
Q_REF = [0.0] * 16
_WIDE = [n in TRACK_WIDE_JOINTS for n in JOINT_NAMES]
TRACK_START_J = [TRACK_WIDE_START if w else TRACK_START for w in _WIDE]
TRACK_CAP_J = [TRACK_WIDE_CAP if w else TRACK_CAP for w in _WIDE]

_cube_body = ET.parse(CUBE_XML).getroot().find(".//body[@name='cube']")
CUBE_START = [float(x) for x in _cube_body.get("pos").split()]
CUBE_MASS_NOMINAL = float(_cube_body.find("geom[@name='cube_geom']").get("mass"))  # kg
_hand_root = ET.parse(HAND_XML).getroot()

FRAME_DIM = 16 + 16 + 3 + 6
OBS_DIM = N_STACK * FRAME_DIM


def _palm_spawn_points() -> np.ndarray:
    """World xy points on the top palm surface, at least SPAWN_INSET from its edge."""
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
            c, s = np.cos(-yaw), np.sin(-yaw)
            u = c * d[:, 0] - s * d[:, 1]
            v = s * d[:, 0] + c * d[:, 1]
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
    ins = ins[dist >= SPAWN_INSET]
    return np.stack([px + ins[:, 0], py - ins[:, 1]], axis=1)


def _cube_box():
    """Half-size and center of the cube's collision box, in the cube body frame."""
    g = _cube_body.find("geom[@name='cube_geom']")
    half = np.array(g.get("size").split(), float)
    center = np.array(g.get("pos", "0 0 0").split(), float)
    return half, center


CUBE_SIZES_DIR = ASSETS / "cube_sizes"  # generated, one XML per size (gitignored)


def _cube_xml(edge: float) -> Path:
    """cube.xml with its collision box and visual mesh rescaled to the given edge length (m).

    Only the cube's size changes; its start position, mass and friction stay as in cube.xml.
    """
    half = edge / 2
    root = ET.parse(CUBE_XML).getroot()
    mm = round(edge * 1000, 2)
    root.set("model", f"{root.get('model', 'cube')} {mm:g}mm")  # unique name per variant
    for e in root.iter():  # the file lives in assets/cube_sizes/, its meshes/textures one level up
        if e.tag in ("mesh", "texture") and e.get("file"):
            e.set("file", "../" + e.get("file"))
    old_half = float(root.find(".//geom[@name='cube_geom']").get("size").split()[0])
    root.find(".//geom[@name='cube_geom']").set("size", f"{half:.6g} {half:.6g} {half:.6g}")
    for m in root.iter("mesh"):  # mesh is scaled to the box half-size, keep the same ratio
        k = half / old_half
        m.set("scale", " ".join(f"{float(x) * k:.6g}" for x in m.get("scale", "1 1 1").split()))
    CUBE_SIZES_DIR.mkdir(exist_ok=True)
    path = CUBE_SIZES_DIR / f"cube_{mm:g}mm.xml"
    text = ET.tostring(root, encoding="unicode")
    if not path.exists() or path.read_text() != text:  # several jobs may share the folder
        path.write_text(text)
    return path


def cube_edges() -> np.ndarray:
    """The CUBE_SIZE_N edge lengths (m) of the size randomisation."""
    return np.linspace(CUBE_SIZE_RANGE[0], CUBE_SIZE_RANGE[1], CUBE_SIZE_N)


def _variant_per_env(n_variants: int, n_envs: int) -> np.ndarray:
    """Which variant each env simulates: same contiguous blocks Genesis uses for heterogeneous entities
    (genesis/engine/entities/rigid_entity/description.py: _balanced_variant_mapping)."""
    if n_envs < n_variants:
        return np.arange(n_envs)
    base, extra = divmod(n_envs, n_variants)
    sizes = np.r_[np.full(extra, base + 1), np.full(n_variants - extra, base)]
    return np.repeat(np.arange(n_variants), sizes)


def _link_surface_points(link_name):
    """Corners, edge midpoints and face centers of a link's collision boxes (link frame)."""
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


def _tip_mesh_points(geom_name):
    """Vertices of a fingertip mesh geom (e.g. th_tip), in its link's frame. The tip meshes lie
    beyond the link's collision boxes (th_tip: 3.2-6.2 cm out along th_ds, boxes end at 3.1 cm),
    so _link_surface_points does not cover them."""
    import mujoco  # installed with genesis

    m = mujoco.MjModel.from_xml_path(str(HAND_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = m.geom(geom_name)
    mesh = g.dataid[0]
    v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    world = d.geom_xpos[g.id] + v @ d.geom_xmat[g.id].reshape(3, 3).T
    b = m.geom_bodyid[g.id]
    return (world - d.xpos[b]) @ d.xmat[b].reshape(3, 3)


def _z_up_quat(q: torch.Tensor) -> torch.Tensor:
    """(N,4) wxyz cube orientations -> the same physical cube (it is symmetric) with its body z
    being the cube axis closest to world up. The cached grasps label an arbitrary face as +z, but
    tilt (pen_axis) and yaw (r_spin) here are measured on body z."""
    import itertools

    syms = []  # the 24 rotations mapping the cube onto itself
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            S = torch.zeros(3, 3)
            S[list(perm), [0, 1, 2]] = torch.tensor(signs)
            if torch.det(S) > 0:
                syms.append(S)
    syms = torch.stack(syms).to(q)  # (24, 3, 3)
    R = quat_to_mat(q)  # (N, 3, 3)
    RS = torch.einsum("nij,sjk->nsik", R, syms)  # (N, 24, 3, 3)
    best = RS[:, :, 2, 2].argmax(dim=1)  # body z (third column) most aligned with world z
    return mat_to_quat(RS[torch.arange(len(q)), best])


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) rotation matrices -> (N,4) wxyz quaternions (w >= 0)."""
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cand = torch.stack(
        [
            torch.stack([1 + t, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
            torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
            torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], m[:, 1, 2] + m[:, 2, 1]], -1),
            torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1),
        ],
        dim=1,
    )  # (N, 4 candidates, 4); pick the numerically largest
    k = torch.stack([1 + t, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                     1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1).argmax(-1)
    q = cand[torch.arange(len(R)), k]
    q = q / q.norm(dim=-1, keepdim=True)
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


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
        randomize: bool = True,
        camera: bool = False,
        cube_size: float | None = None,
    ):
        """randomize: observation noise/delays, and cube sizes over CUBE_SIZE_RANGE (needs
        num_envs >= CUBE_SIZE_N, otherwise every env uses the size in cube.xml).
        cube_size: force one edge length (m) for all envs, e.g. for the demo / videos."""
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
                # per-env masses / joint parameters, needed for the physics randomisation
                batch_links_info=randomize,
                batch_dofs_info=randomize,
            ),
        )
        self.hand = self.scene.add_entity(gs.morphs.MJCF(file=str(HAND_XML)))
        nominal = 2 * float(_cube_box()[0][0])
        if cube_size is not None:
            edges = np.array([cube_size])
        elif randomize and num_envs >= CUBE_SIZE_N:
            edges = cube_edges()
        else:
            edges = np.array([nominal])
        files = [CUBE_XML if abs(e - nominal) < 1e-9 else _cube_xml(e) for e in edges]
        # align=False keeps the cube's body frame as written (it is symmetric, so this changes
        # nothing) and lets the randomisation move its centre of mass at runtime
        morphs = [gs.morphs.MJCF(file=str(f), align=not randomize) for f in files]
        self.cube = self.scene.add_entity(morphs if len(morphs) > 1 else morphs[0])
        # (num_envs,) edge length of each env's cube, in the order Genesis assigns the variants
        self.cube_edge = edges[_variant_per_env(len(edges), num_envs)]
        self.cam = None
        if camera:
            c = np.array(CUBE_START)
            self.cam = self.scene.add_camera(
                res=(640, 480),
                pos=tuple(c + np.array([0.22, -0.22, 0.30])),
                lookat=tuple(c - np.array([-0.02, 0.0, 0.05])),
                fov=45,
                GUI=False,
            )
        self.scene.build(n_envs=num_envs)

        assert self.hand.n_dofs == 16, "palm must be fixed: expected 16 hand dofs"
        assert self.cube.n_dofs == 6, "cube must be a free body: expected 6 dofs"
        # Contact friction (see CUBE_FRICTION): every hand geom gets base friction 1, so the per-env
        # friction ratio set in _set_contact_friction is its friction.
        for g in self.hand.geoms:
            g.set_friction(1.0)
        other = [l.name for l in self.hand.links if l.name not in TIP_LINKS]
        self.friction_links_idx = [self.hand.get_link(n).idx_local for n in [*other, *TIP_LINKS]]
        self.n_other_links = len(other)
        cube_xml_friction = float(_cube_body.find("geom[@name='cube_geom']").get("friction").split()[0])
        self.cube.set_friction_ratio(
            torch.full((num_envs, 1), CUBE_FRICTION / cube_xml_friction, device=gs.device),
            [self.cube.get_link("cube").idx_local],
        )
        self._set_contact_friction(torch.arange(num_envs, device=gs.device), random=False)

        self.dofs = [self.hand.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES]
        self.palm = self.hand.get_link("palm")
        self.tip_links = [self.hand.get_link(n) for n in TIP_LINKS]
        self.under_links = [self.hand.get_link(n) for n in UNDER_LINKS]

        f32 = torch.float32
        self.q_ref = torch.tensor(Q_REF, dtype=f32, device=dev)
        self.lo = torch.tensor(JOINT_LO, dtype=f32, device=dev)
        self.hi = torch.tensor(JOINT_HI, dtype=f32, device=dev)
        self.track_start = torch.tensor(TRACK_START_J, dtype=f32, device=dev)
        self.track_span = torch.tensor(TRACK_CAP_J, dtype=f32, device=dev) - self.track_start
        self.cube_start = torch.tensor(CUBE_START, dtype=f32, device=dev)
        self.center_rel = self.cube_start - self.palm.get_pos()[0]
        if GRASP_START:
            cache = np.load(COURSE_DIR / "grasp_cache.npz")
            names = [str(n) for n in cache["joint_names"]]
            assert names == list(JOINT_NAMES), f"grasp cache joint order {names}"
            self.grasp_q = torch.tensor(cache["joint_pos"], dtype=f32, device=dev).clamp(self.lo, self.hi)
            pose = torch.tensor(cache["cube_pose_rel"], dtype=f32, device=dev)
            pose[:, 2] -= 0.1  # the course scene puts the hand root 10 cm higher
            pose[:, 3:] = _z_up_quat(pose[:, 3:])
            # drop grasps that start too close to the tilt end (14 of 449 start past 45 deg, 71 past 35)
            start_tilt = torch.acos(quat_to_mat(pose[:, 3:])[:, 2, 2].clamp(-1.0, 1.0))
            keep = start_tilt < TILT_END - np.deg2rad(10.0)
            print(f"grasp cache: {int(keep.sum())}/{len(keep)} grasps start within "
                  f"{np.rad2deg(TILT_END) - 10:.0f} deg of upright and are used")
            self.grasp_q, pose = self.grasp_q[keep], pose[keep]
            self.grasp_cube = pose
            self.center_rel = self.center_rel.clone()
            self.center_rel[:2] = pose[:, :2].mean(0) - self.palm.get_pos()[0, :2]
        self.pen_scale = 1.0  # penalty curriculum, see set_penalty_scale
        self.tip_last_touch = torch.full((num_envs, 4), -10**6, dtype=torch.long, device=dev)
        # cube spawns on the top palm surface (at least SPAWN_INSET from its edge), within
        # spawn_radius of the center (SPAWN_RADIUS unless a curriculum sets it, see set_spawn_radius)
        pts = _palm_spawn_points()
        self.palm_pts_all = torch.tensor(pts, dtype=f32, device=dev)
        self.palm_pts_dist = torch.tensor(np.linalg.norm(pts - np.array(CUBE_START[:2]), axis=1), dtype=f32, device=dev)
        self.set_spawn_radius(SPAWN_RADIUS)
        _, center = _cube_box()
        # (num_envs, 3) half-size of each env's cube (cubes are uniform, so all three equal)
        self.cube_half = torch.tensor(self.cube_edge / 2, dtype=f32, device=dev)[:, None].repeat(1, 3)
        self.cube_center = torch.tensor(center, dtype=f32, device=dev)
        self.tip_surface = [torch.tensor(_link_surface_points(n), dtype=f32, device=dev) for n in TIP_LINKS]
        self.thumb_tip_surface = torch.tensor(_tip_mesh_points("th_tip"), dtype=f32, device=dev)
        self.under_surface = [torch.tensor(_link_surface_points(n), dtype=f32, device=dev) for n in UNDER_LINKS]

        self.target_joint_angles = self.q_ref.repeat(num_envs, 1)
        # action delay: targets of the last ACT_HIST policy steps (index 0 = newest) and each
        # env's delay in physics substeps
        self.act_delay_lo = int(round(ACT_DELAY[0] * PHYSICS_HZ))
        self.act_delay_hi = int(round(ACT_DELAY[1] * PHYSICS_HZ))
        self.act_hist_len = -(-self.act_delay_hi // N_SUBSTEPS) + 1
        self.target_hist = self.q_ref.repeat(num_envs, self.act_hist_len, 1)
        self.act_delay = torch.zeros(num_envs, dtype=torch.long, device=dev)
        if randomize:
            self._nominal_physics()
            self._randomize_startup()
        self.frames = torch.zeros(num_envs, N_STACK, FRAME_DIM, device=dev)
        self.hist_cube = torch.zeros(num_envs, HIST, 9, device=dev)
        self.hist_q = torch.zeros(num_envs, HIST, 16, device=dev)
        self.cam_delay = torch.zeros(num_envs, dtype=torch.long, device=dev)
        self.joint_delay = torch.zeros(num_envs, dtype=torch.long, device=dev)
        self.env_ids = torch.arange(num_envs, device=dev)
        self.prev_action = torch.zeros(num_envs, 16, device=dev)
        # net-spin tracking: last yaw (twist about world z) and the yaw change of each of the
        # last SPIN_WINDOW steps (ring buffer, same slot for all envs; a reset zeroes the row)
        self.yaw_prev = torch.zeros(num_envs, device=dev)
        self.yaw_deltas = torch.zeros(num_envs, SPIN_WINDOW, device=dev)
        self.yaw_slot = 0
        # progress rewards (r_center, r_grasp): last step's errors; False right after a reset
        self.center_err_prev = torch.zeros(num_envs, device=dev)
        self.grasp_err_prev = torch.zeros(num_envs, device=dev)
        self.has_prev = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.episode_length = torch.zeros(num_envs, dtype=torch.int32, device=dev)

    def set_spawn_radius(self, radius: float) -> None:
        """Spawn the cube (at the next resets) within this distance (m) of the center."""
        m = self.palm_pts_dist <= radius + 1e-9
        assert m.any(), f"no palm spawn point within {radius * 100:.1f} cm of the center"
        self.spawn_radius = radius
        self.palm_pts = self.palm_pts_all[m]

    # ---- physics randomisation ----------------------------------------------------
    def _nominal_physics(self):
        """Values from the XMLs, the base for the scaled randomisations."""
        first = lambda x: x.reshape(self.num_envs, -1)[0].clone()  # noqa: E731
        h, c = self.hand, self.cube
        self.nom_kp = first(h.get_dofs_kp(self.dofs))
        self.nom_kv = first(h.get_dofs_kv(self.dofs))
        self.nom_damping = first(h.get_dofs_damping(self.dofs))
        self.nom_frictionloss = first(h.get_dofs_frictionloss(self.dofs))
        self.nom_link_mass = first(h.get_links_mass())
        self.cube_link = [c.get_link("cube").idx_local]
        self.nom_cube_mass = c.get_links_mass(self.cube_link).reshape(self.num_envs, 1).clone()

    def _uniform(self, rng, shape):
        lo, hi = rng
        return lo + (hi - lo) * torch.rand(*shape, device=self.device)

    def _randomize_startup(self):
        n, h = self.num_envs, self.hand
        h.set_dofs_kp(self.nom_kp * self._uniform(DR_PD_GAINS, (n, 16)), self.dofs)
        h.set_dofs_kv(self.nom_kv * self._uniform(DR_PD_GAINS, (n, 16)), self.dofs)
        h.set_dofs_armature(self._uniform(DR_ARMATURE, (n, 16)), self.dofs)

    def _randomize_reset(self, envs_idx):
        n, h, c = len(envs_idx), self.hand, self.cube
        h.set_dofs_damping(self.nom_damping * self._uniform(DR_JOINT_DAMPING, (n, 16)), self.dofs, envs_idx=envs_idx)
        h.set_dofs_frictionloss(
            self.nom_frictionloss * self._uniform(DR_JOINT_FRICTION, (n, 16)), self.dofs, envs_idx=envs_idx
        )
        effort = self._uniform(DR_EFFORT, (n, 16))
        h.set_dofs_force_range(-effort, effort, self.dofs, envs_idx=envs_idx)
        n_links = self.nom_link_mass.shape[0]
        h.set_links_mass(self.nom_link_mass * self._uniform(DR_LINK_MASS, (n, n_links)), envs_idx=envs_idx)
        mass = self.nom_cube_mass[envs_idx] * self._uniform(DR_CUBE_MASS, (n, 1))
        c.set_links_mass(mass, self.cube_link, envs_idx=envs_idx)
        com = (torch.rand(n, 1, 3, device=self.device) * 2 - 1) * DR_CUBE_COM
        c.set_links_COM(com, self.cube_link, envs_idx=envs_idx)
        self._set_contact_friction(envs_idx, random=True)

    def _set_contact_friction(self, envs_idx, random: bool):
        """Hand and fingertip friction (see CUBE_FRICTION): random, or the middle of each range."""
        n = len(envs_idx)
        draw = (lambda r, k: self._uniform(r, (n, k))) if random else (
            lambda r, k: torch.full((n, k), sum(r) / 2, device=self.device))
        hand = draw(HAND_FRICTION, 1).expand(n, self.n_other_links)  # palm + other finger links share one value
        ratio = torch.cat([hand, draw(TIP_FRICTION, len(TIP_LINKS))], dim=1)
        self.hand.set_friction_ratio(ratio, self.friction_links_idx, envs_idx=envs_idx)

    # ---- observation ------------------------------------------------------------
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
            rot = (torch.linalg.matrix_exp(K) @ cube[:, 3:].reshape(n, 3, 2)).reshape(n, 6)
            pos = cube[:, :3] + torch.randn(n, 3, device=self.device) * CUBE_POS_NOISE
            cube = torch.cat([pos, rot], dim=-1)
            q = q + torch.randn_like(q) * JOINT_NOISE
        return torch.cat(
            [q - self.q_ref, self.target_joint_angles - self.q_ref, cube[:, :3] * 10, cube[:, 3:]],
            dim=-1,
        )

    def get_observations(self) -> torch.Tensor:
        return self.frames.flatten(1)

    # ---- reset -------------------------------------------------------------------
    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        n = len(envs_idx)
        if n == 0:
            return
        dev = self.device
        if GRASP_START:
            g = torch.randint(0, len(self.grasp_q), (n,), device=dev)
            q0 = self.grasp_q[g]
        else:
            q0 = self.q_ref.repeat(n, 1)
        self.hand.set_dofs_position(q0, self.dofs, envs_idx=envs_idx, zero_velocity=True)
        self.hand.control_dofs_position(q0, self.dofs, envs_idx=envs_idx)

        if GRASP_START:
            pos, quat = self.grasp_cube[g, :3], self.grasp_cube[g, 3:]
        else:
            pos = self.cube_start.repeat(n, 1)
            i = torch.randint(0, len(self.palm_pts), (n,), device=dev)
            pos[:, :2] = self.palm_pts[i] + (torch.rand(n, 2, device=dev) - 0.5) * SPAWN_GRID
            quat = yaw_to_quat(torch.rand(n, device=dev) * 2 * np.pi)
        self.cube.set_pos(pos, envs_idx=envs_idx, zero_velocity=True)
        self.cube.set_quat(quat, envs_idx=envs_idx, zero_velocity=True)

        self.target_joint_angles[envs_idx] = q0
        self.target_hist[envs_idx] = q0[:, None]
        if self.randomize:
            self._randomize_reset(envs_idx)
            self.act_delay[envs_idx] = torch.randint(
                self.act_delay_lo, self.act_delay_hi + 1, (n,), device=dev
            )
        else:
            self.act_delay[envs_idx] = 0
        self.episode_length[envs_idx] = 0
        self.yaw_prev[envs_idx] = self._yaw()[envs_idx]
        self.yaw_deltas[envs_idx] = 0.0
        self.has_prev[envs_idx] = False
        self.tip_last_touch[envs_idx] = -10**6
        self.prev_action[envs_idx] = 0.0
        cube, q_now = self._measure()
        self.hist_cube[envs_idx] = cube[envs_idx][:, None].repeat(1, HIST, 1)
        self.hist_q[envs_idx] = q_now[envs_idx][:, None].repeat(1, HIST, 1)
        if self.randomize:
            self.cam_delay[envs_idx] = torch.randint(CAM_DELAY[0], CAM_DELAY[1] + 1, (n,), device=dev)
            self.joint_delay[envs_idx] = torch.randint(JOINT_DELAY[0], JOINT_DELAY[1] + 1, (n,), device=dev)
        else:
            self.cam_delay[envs_idx] = 0
            self.joint_delay[envs_idx] = 0
        self.frames[envs_idx] = self._frame()[envs_idx].unsqueeze(1)

    def set_penalty_scale(self, scale: float) -> None:
        """Multiplier on the shaping penalties (PEN_SCALE_START..1, see PEN_CURRICULUM_SPIN)."""
        self.pen_scale = float(scale)

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.get_observations()

    # ---- reward ------------------------------------------------------------------
    def _surface_gap(self, links, surface_points) -> torch.Tensor:
        """(B, n_links) distance from each link's collision surface to the cube box (<0 = inside)."""
        cube_pos = self.cube.get_pos()
        Rc = quat_to_mat(self.cube.get_quat())
        out = []
        for link, pts in zip(links, surface_points):
            Rl = quat_to_mat(link.get_quat())
            world = link.get_pos()[:, None, :] + torch.einsum("bij,pj->bpi", Rl, pts)
            local = torch.einsum("bji,bpj->bpi", Rc, world - cube_pos[:, None, :]) - self.cube_center
            d = local.abs() - self.cube_half[:, None, :]
            dist = d.clamp(min=0.0).norm(dim=-1) + d.max(dim=-1).values.clamp(max=0.0)
            out.append(dist.min(dim=1).values)
        return torch.stack(out, dim=1)

    def _thumb_tip_rel(self) -> torch.Tensor:
        """(B, 3) thumb tip (th_tip mesh center) minus cube center, world axes."""
        link, pts = self.tip_links[TIP_LINKS.index("th_ds")], self.thumb_tip_surface
        tip = link.get_pos() + torch.einsum("bij,j->bi", quat_to_mat(link.get_quat()), pts.mean(0))
        return tip - self.cube.get_pos()

    def _thumb_target_dist(self, d: torch.Tensor) -> torch.Tensor:
        """(B,) distance from the thumb tip (d = _thumb_tip_rel()) to the point behind the cube."""
        target = torch.zeros_like(d)
        target[:, 1] = -(self.cube_half[:, 0] + THUMB_TARGET_OFFSET)
        return (d - target).norm(dim=-1)

    def _thumb_behind(self, d: torch.Tensor, gap_thumb: torch.Tensor) -> torch.Tensor:
        """(B,) bool: thumb tip behind the cube's -y face (see THUMB_BEHIND_INSET).
        d: (B, 3) _thumb_tip_rel(); gap_thumb: (B,) the tip mesh's gap to the cube."""
        half = self.cube_half[:, 0]
        return (
            (d[:, 1] < -(half - THUMB_BEHIND_INSET))
            & (d[:, 0].abs() < half + THUMB_BEHIND_INSET)
            & (d[:, 2] < half)
            & (gap_thumb < THUMB_BEHIND_GAP)
        )

    def _yaw(self) -> torch.Tensor:
        """(B,) cube rotation about world z: the twist angle of its quaternion (robust to small tilts)."""
        q = self.cube.get_quat()
        return 2 * torch.atan2(q[:, 3], q[:, 0])

    def _update_net_spin(self) -> torch.Tensor:
        """(B,) net spin rate about +z (rad/s) over the last SPIN_WINDOW steps. Also sets
        self.yaw_rate, (B,) this step's yaw change as a rate (rad/s)."""
        yaw = self._yaw()
        d = torch.remainder(yaw - self.yaw_prev + np.pi, 2 * np.pi) - np.pi  # wrap to [-pi, pi)
        self.yaw_prev = yaw
        self.yaw_rate = d * POLICY_HZ
        self.yaw_deltas[:, self.yaw_slot] = d
        self.yaw_slot = (self.yaw_slot + 1) % SPIN_WINDOW
        return self.yaw_deltas.sum(dim=1) * POLICY_HZ / SPIN_WINDOW

    def _progress(self, err: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """(B,) error decrease since the last step (+ = closer); 0 on the first step after a reset."""
        return torch.where(self.has_prev, prev - err, torch.zeros_like(err))

    def _reward_terms(self, q, action, center_err, grasp_err, tilt_ang,
                      track_err, n_participating) -> dict[str, torch.Tensor]:
        """Signed reward terms (B,) each; the step reward is their sum."""
        lim_dist = torch.minimum(q - self.lo, self.hi - q)
        lim_depth = torch.clamp(LIMIT_MARGIN - lim_dist, min=0.0) / LIMIT_MARGIN
        # per-joint 0..1 over its own window, then the worst joint sets the penalty
        track_frac = ((track_err - self.track_start) / self.track_span).clamp(0.0, 1.0).max(dim=-1).values
        tilt_frac = ((tilt_ang - TILT_START) / (np.pi / 2 - TILT_START)).clamp(0.0, 1.0)
        ps = self.pen_scale
        return {
            "r_spin": W_SPIN * self.yaw_rate.clamp(SPIN_REWARD_FLOOR, TARGET_SPIN) / TARGET_SPIN,
            "r_center": W_CENTER * self._progress(center_err.pow(2), self.center_err_prev.pow(2)),
            "r_grasp": W_GRASP * self._progress(grasp_err, self.grasp_err_prev),
            "r_alive": torch.full_like(center_err, W_ALIVE),
            "r_participate": W_PARTICIPATE * (n_participating / 4.0) ** PARTICIPATE_POWER,
            "pen_axis": -ps * W_WRONG_AXIS * tilt_frac,
            "pen_limit": -ps * W_LIMIT * lim_depth.sum(-1),
            "pen_jerk": -ps * W_JERK * (action - self.prev_action).pow(2).mean(-1),
            "pen_track": -ps * W_TRACK * track_frac,
        }

    # ---- step --------------------------------------------------------------------
    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device).clamp(-1.0, 1.0)
        self.target_joint_angles = torch.clamp(
            self.target_joint_angles + ACTION_SCALE * actions, self.lo, self.hi
        )
        self.target_hist = torch.cat([self.target_joint_angles[:, None], self.target_hist[:, :-1]], dim=1)
        # action delay: at substep s the motors get the newest target issued at least
        # act_delay substeps ago (targets are issued at the start of each policy step)
        for s in range(N_SUBSTEPS):
            j = torch.div(self.act_delay - s + N_SUBSTEPS - 1, N_SUBSTEPS, rounding_mode="floor")
            j = j.clamp(0, self.act_hist_len - 1)
            self.hand.control_dofs_position(self.target_hist[self.env_ids, j], self.dofs)
            self.scene.step()
        self.episode_length += 1

        cube_now, q = self._measure()
        self._push_history(cube_now, q)
        self.frames = torch.cat([self.frames[:, 1:], self._frame().unsqueeze(1)], dim=1)

        rel = cube_now[:, :3]
        net_spin = self._update_net_spin()
        tilt_ang = torch.acos(quat_to_mat(self.cube.get_quat())[:, 2, 2].clamp(-1.0, 1.0))
        center_err = (rel[:, :2] - self.center_rel[:2]).norm(dim=-1)
        track_err = (self.target_joint_angles - q).abs()

        gap_tip = self._surface_gap(self.tip_links, self.tip_surface)
        gap_under = self._surface_gap(self.under_links, self.under_surface)
        excess = torch.cat(
            [(gap_tip - TIP_GAP_FULL).clamp(min=0.0), (gap_under - UNDER_GAP_FULL).clamp(min=0.0)], dim=1
        )  # (B, 8) each grasp link's gap beyond touching
        grasp_err = excess.sum(-1)
        th_link = self.tip_links[TIP_LINKS.index("th_ds")]
        gap_thumb_tip = self._surface_gap([th_link], [self.thumb_tip_surface])[:, 0]
        thumb_rel = self._thumb_tip_rel()

        # fingertip participation: if / mf / rf tip links and the thumb's th_tip mesh
        tip_gaps = torch.cat([gap_tip[:, :3], gap_thumb_tip[:, None]], dim=1)
        self.tip_last_touch = torch.where(
            tip_gaps < PARTICIPATE_GAP, self.episode_length[:, None].long(), self.tip_last_touch
        )
        n_participating = ((self.episode_length[:, None] - self.tip_last_touch) < PARTICIPATE_WINDOW).float().sum(-1)

        terms = self._reward_terms(q, actions, center_err, grasp_err, tilt_ang, track_err, n_participating)
        self.prev_action = actions.clone()
        self.center_err_prev = center_err
        self.grasp_err_prev = grasp_err
        self.has_prev[:] = True  # reset_idx below clears it for the envs that end now

        fallen = (rel[:, 2] < 0.02) | (rel[:, :2].norm(dim=-1) > 0.15)
        tilted = (tilt_ang > TILT_END) & ~fallen
        terms["pen_fall"] = -FALL_PENALTY * fallen.float()
        terms["pen_tilt_end"] = -TILT_END_PENALTY * tilted.float()
        reward = torch.stack(list(terms.values())).sum(0)

        time_out = self.episode_length >= MAX_STEPS
        failed = fallen | tilted
        done = failed | time_out
        self.reset_idx(done.nonzero(as_tuple=False).flatten())

        # per-step means over envs, left on the GPU (0-d tensors): the trainer averages
        # them over an iteration and syncs once, instead of ~20 .item() calls per step
        log = {k: v.mean() for k, v in terms.items()}
        log |= {
            "center_dist": center_err.mean(),
            "spin": net_spin.mean(),  # net rate over SPIN_WINDOW (curricula, health checks)
            "spin_inst": self.cube.get_ang()[:, 2].mean(),  # instantaneous wz
            "neg_spin_frac": (net_spin < 0.0).float().mean(),
            "tilt_angle": torch.rad2deg(tilt_ang).mean(),
            "tip_gap": gap_tip.mean(),
            "thumb_gap": gap_tip[:, TIP_LINKS.index("th_ds")].mean(),
            "thumb_behind": self._thumb_behind(thumb_rel, gap_thumb_tip).float().mean(),
            "thumb_touch": (gap_thumb_tip < THUMB_TOUCH_GAP).float().mean(),
            "thumb_tip_gap": gap_thumb_tip.mean(),
            "thumb_target_dist": self._thumb_target_dist(thumb_rel).mean(),
            "track_err": torch.rad2deg(track_err).mean(),  # deg, mean over joints and envs
            "track_err_max": torch.rad2deg(track_err.max(dim=-1).values).mean(),  # deg, worst joint per env
            "under_gap": gap_under.mean(),
            "grasp_err": grasp_err.mean(),
            "fallen": fallen.float().mean(),
            "tilt_end": tilted.float().mean(),
            "tips_participating": n_participating.mean(),
            "pen_scale": torch.tensor(self.pen_scale, device=self.device),
        }
        extras = {"time_outs": (time_out & ~failed).float(), "log": log}
        return self.get_observations(), reward, done, extras


if __name__ == "__main__":
    gs.init(backend=gs.cpu, precision="32", performance_mode=True)
    env = Leap_cube(num_envs=1, show_viewer=True)
    obs = env.reset()
    print("Observation:", obs.shape)
    for i in range(10000):
        obs, rew, done, extras = env.step(torch.randn(1, 16, device=gs.device).clamp(-1, 1))
        if i % 100 == 0:
            print(f"Step: {i}, Reward: {rew.mean().item():.4f}")
