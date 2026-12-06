"""Run a trained policy on the real LEAP hand, with the cube pose from the RealSense.

The cube pose comes from the camera project (~/Projects/MBZUAI/cam):
  - cube_tracker.py: the cube from its ArUco markers (4 per face)
  - robot_calib.py:  the big AprilTag (id 20) -> sim world frame (robot_calib.json)
The palm markers were only needed once, for the calibration. The big marker only has to be
visible for the first CAM_POSE_FRAMES frames: the camera pose is then locked (the camera must
not move afterwards). After that only the cube markers are needed.

The observation is built exactly like env.py (_frame): joint angles, joint targets,
cube position relative to the palm (x10) and the first two columns of the cube
rotation, N_STACK frames. The action moves the joint targets by ACTION_SCALE * a,
POLICY_HZ times per second.

Procedure (follows the course, RO7103 class 06 "learned in-hand cube reorientation":
bus check -> stage the current pose -> gains/limits -> ramp -> shadow -> supervised trial):

0. export LEAP_PORT=/dev/serial/by-id/<the U2D2 adapter>   (ls -l /dev/serial/by-id/)
1. --check   torque OFF. IDs 0-15 answer at 4 Mbps; move the fingers by hand and the
             Genesis viewer (--viewer) must move the same joints the same way (joint
             order / signs); the cube must sit where it really is.
2. --shadow  torque OFF, full policy loop (default 1800 steps = 60 s, one training episode).
             Mandatory: a physical run is refused until a shadow pass with the same
             checkpoint finished.
3. physical  (no flag) TA present, power cutoff in reach. --max-steps 20 / 120 for short
             first trials. Waits START_DELAY_S (place the cube on the palm), switches torque
             on holding the measured pose, ramps to the start pose over INIT_DURATION_S, runs,
             and goes back to the measured rest pose (so nothing drops at torque off) over
             RETURN_HOME_S. Ctrl+C or 'q' in the camera window stops it.

Motor settings and safety guards are the course values (constants below, not options).
Never weaken a guard on the real hand.
The policy rate is POLICY_HZ from env.py (30 Hz): the policy was trained at that rate,
so it is not the course's 20 Hz.

Run (from the leap_hand_cube folder):
  uv run src/leap_hand_cube/real.py --check --viewer
  uv run src/leap_hand_cube/real.py --shadow --model runs/<run>/model_best.pt
  uv run src/leap_hand_cube/real.py --model runs/<run>/model_best.pt --max-steps 20
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime
from pathlib import Path

# cv2 MUST be imported before genesis (pulled in by env.py below): with genesis loaded first, the
# first cv2.imshow hangs forever in native code at 100% CPU (Ctrl+C does not reach it)
import cv2  # noqa: F401
import numpy as np
import torch

try:
    from .env import ACTION_SCALE, HAND_XML, JOINT_HI, JOINT_LO, JOINT_NAMES, MAX_STEPS, N_STACK, POLICY_HZ, Q_REF
except ImportError:
    from env import ACTION_SCALE, HAND_XML, JOINT_HI, JOINT_LO, JOINT_NAMES, MAX_STEPS, N_STACK, POLICY_HZ, Q_REF

CAM_DIR = Path("~/Projects/MBZUAI/cam").expanduser()  # camera project (tracker + calibration)
LOG_DIR = Path("runs_real")

# ---- run settings. Guards and gains are the course values: never weaken them on the real hand.
BAUDRATE = 4_000_000
KP, KI, KD = 600, 0, 150  # course gain profile H1 (Dynamixel raw P/I/D), same on all 16 motors
CURRENT_LIMIT_MA = 350
CURRENT_ABORT_MA = 450.0
TEMPERATURE_ABORT_C = 60.0
VELOCITY_ABORT_RAD_S = 8.0
TRACKING_ERROR_ABORT_RAD = 0.65
MAX_COMMAND_STEP_RAD = 0.05
LIMIT_MARGIN_RAD = 0.01  # kept from the joint limits
MAX_POSE_AGE = 0.3  # s: older cube pose -> hold still
LOST_STOP = 2.0  # s without a cube pose -> stop the run
START_DELAY_S = 5.0  # time to place the cube
INIT_DURATION_S = 5.0  # ramp to the start pose
RETURN_HOME_S = 3.0  # ramp back to the rest pose before torque off
MIRROR_EVERY = 3  # policy steps between viewer updates in shadow / physical runs (10 Hz)
PALM_POS = np.array(
    [float(v) for v in ET.parse(HAND_XML).getroot().find(".//body[@name='palm']").get("pos").split()]
)  # what env.py gets from palm.get_pos()
CUBE_START_REL = np.array([-0.045, 0.03, 0.17]) - PALM_POS  # cube.xml start, relative to the palm

# ----------------------------------------------------------------------------- hardware
# Dynamixel XC330 / XL330 control table (protocol 2.0)
ADDR_RETURN_DELAY = 9
ADDR_OPERATING_MODE = 11
ADDR_TORQUE_ENABLE = 64
ADDR_D_GAIN, ADDR_I_GAIN, ADDR_P_GAIN = 80, 82, 84
ADDR_CURRENT_LIMIT = 102
ADDR_PROFILE_ACCEL, ADDR_PROFILE_VEL = 108, 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_CURRENT = 126  # then velocity (128) and position (132): one 10-byte read
ADDR_PRESENT_TEMPERATURE = 146
POS_SCALE = 2 * np.pi / 4096  # rad per tick; hardware angle = ticks * POS_SCALE - pi
VEL_SCALE = 0.229 * 2 * np.pi / 60  # rad/s per unit
MOTOR_IDS = tuple(range(16))

# Motor order is [rot, mcp, pip, dip] per finger (index, middle, ring) then the thumb
# [cmc, axl, mcp, ipl]; the sim (JOINT_NAMES) has mcp before rot. The swap is its own inverse.
HW_TO_SIM = np.array([1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11, 12, 13, 14, 15])
SIM_TO_HW = np.argsort(HW_TO_SIM)
# physical right-hand limits (motor order), from leap_hand_controller
HW_LO = np.array([-0.5236, -0.2618, -0.2618, -0.2618] * 3 + [0.0, 0.0, -0.3491, -0.3491])
HW_HI = np.array([0.5236, 1.9199, 1.9199, 1.9199] * 3 + [1.571, 1.571, 1.7453, 1.7453])


class LeapHand:
    """The 16 Dynamixels of the LEAP hand. All angles in SIM joint order (JOINT_NAMES)."""

    def __init__(self, port: str, baud: int = BAUDRATE):
        from dynamixel_sdk import GroupSyncRead, PacketHandler, PortHandler

        self.port = PortHandler(port)
        self.packet = PacketHandler(2.0)
        self.baud = baud
        self.connected = self.torque = False
        self.state_reader = GroupSyncRead(self.port, self.packet, ADDR_PRESENT_CURRENT, 10)
        self.temp_reader = GroupSyncRead(self.port, self.packet, ADDR_PRESENT_TEMPERATURE, 1)
        for i in MOTOR_IDS:
            self.state_reader.addParam(i)
            self.temp_reader.addParam(i)

    def connect(self):
        from dynamixel_sdk import COMM_SUCCESS

        if not self.port.openPort():
            raise RuntimeError(f"could not open {self.port.getPortName()} (is the hand plugged in?)")
        if not self.port.setBaudRate(self.baud):
            raise RuntimeError(f"could not set baudrate {self.baud}")
        self.connected = True
        missing = [i for i in MOTOR_IDS if self.packet.ping(self.port, i)[1] != COMM_SUCCESS]
        if missing:
            raise RuntimeError(f"motors not answering: {missing} (power on? right port/baud?)")

    def _sync_read(self, reader):
        from dynamixel_sdk import COMM_SUCCESS

        for _ in range(10):
            comm = reader.txRxPacket()
            if comm == COMM_SUCCESS:
                return
            self.port.clearPort()
            time.sleep(0.002)
        raise RuntimeError(f"Dynamixel read failed: {self.packet.getTxRxResult(comm)}")

    def read(self):
        """-> joint angles (rad), velocities (rad/s), currents (mA), sim order."""

        def signed(v, n):
            return v - (1 << (8 * n)) if v & (1 << (8 * n - 1)) else v

        self._sync_read(self.state_reader)
        q, qd, cur = np.empty(16), np.empty(16), np.empty(16)
        for k, i in enumerate(MOTOR_IDS):
            g = self.state_reader.getData
            cur[k] = signed(g(i, ADDR_PRESENT_CURRENT, 2), 2)
            qd[k] = signed(g(i, ADDR_PRESENT_CURRENT + 2, 4), 4) * VEL_SCALE
            q[k] = signed(g(i, ADDR_PRESENT_CURRENT + 6, 4), 4) * POS_SCALE - np.pi
        return q[HW_TO_SIM], qd[HW_TO_SIM], cur[HW_TO_SIM]

    def read_temperature(self):
        self._sync_read(self.temp_reader)
        return np.array([self.temp_reader.getData(i, ADDR_PRESENT_TEMPERATURE, 1) for i in MOTOR_IDS])

    def _write_all(self, addr, size, values):
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncWrite

        w = GroupSyncWrite(self.port, self.packet, addr, size)
        for i, v in zip(MOTOR_IDS, values, strict=True):
            w.addParam(i, (int(v) & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
        if w.txPacket() != COMM_SUCCESS:
            raise RuntimeError(f"Dynamixel write to address {addr} failed")

    def _write_byte_checked(self, addr, value):
        from dynamixel_sdk import COMM_SUCCESS

        bad = [
            i
            for i in MOTOR_IDS
            if self.packet.write1ByteTxRx(self.port, i, addr, int(value))[0] != COMM_SUCCESS
        ]
        if bad:
            raise RuntimeError(f"write to address {addr} failed for motors {bad}")

    def write(self, q_sim):
        q_hw = np.clip(np.asarray(q_sim)[SIM_TO_HW], HW_LO, HW_HI)
        self._write_all(ADDR_GOAL_POSITION, 4, np.rint((q_hw + np.pi) / POS_SCALE))

    def enable(self, q_now):
        """Current-based position mode, holding the measured pose (no jump at torque on)."""
        self.write(q_now)  # a stale goal from before must not make the hand snap
        self._write_byte_checked(ADDR_TORQUE_ENABLE, 0)
        self._write_byte_checked(ADDR_OPERATING_MODE, 5)
        self._write_all(ADDR_RETURN_DELAY, 1, [0] * 16)
        self._write_all(ADDR_PROFILE_VEL, 4, [125] * 16)
        self._write_all(ADDR_PROFILE_ACCEL, 4, [0] * 16)
        self._write_all(ADDR_P_GAIN, 2, [KP] * 16)
        self._write_all(ADDR_I_GAIN, 2, [KI] * 16)
        self._write_all(ADDR_D_GAIN, 2, [KD] * 16)
        self._write_all(ADDR_CURRENT_LIMIT, 2, [CURRENT_LIMIT_MA] * 16)
        self.write(q_now)
        self._write_byte_checked(ADDR_TORQUE_ENABLE, 1)
        self.torque = True

    def disable(self):
        if self.connected:
            self._write_byte_checked(ADDR_TORQUE_ENABLE, 0)
        self.torque = False

    def close(self):
        if self.connected:
            self.port.closePort()
            self.connected = False


class Rate:
    """Fixed-rate loop: each tick is due exactly one period after the previous one (not after the
    wake-up), so sleep overshoot does not add up (the old 'sleep the rest of the period' ran at
    ~29.4 Hz). A tick that runs late starts the schedule over instead of rushing to catch up."""

    def __init__(self, hz: float):
        self.period = 1.0 / hz
        self.next = time.monotonic() + self.period

    def sleep(self):
        now = time.monotonic()
        if self.next > now:
            time.sleep(self.next - now)
            self.next += self.period
        else:
            self.next = now + self.period


def ramp(hand: LeapHand, q_from, q_to, seconds, hz=50.0, tick=None):
    """Move smoothly from q_from to q_to (sim order), checking current and speed.
    tick(text) is called every few steps (camera window); False from it stops with Ctrl+C semantics."""
    n = max(1, int(seconds * hz))
    rate = Rate(hz)
    for k in range(1, n + 1):
        hand.write(q_from + (q_to - q_from) * k / n)
        if k % 5 == 0:
            _, qd, cur = hand.read()
            check_guards(qd, cur)
            if tick is not None and tick(f"{(n - k) / hz:.1f} s left") is False:
                raise KeyboardInterrupt
        rate.sleep()


def check_guards(qd, cur, temp=None):
    if np.abs(cur).max() > CURRENT_ABORT_MA:
        j = JOINT_NAMES[int(np.abs(cur).argmax())]
        raise RuntimeError(f"current guard: {np.abs(cur).max():.0f} mA on {j}")
    if np.abs(qd).max() > VELOCITY_ABORT_RAD_S:
        j = JOINT_NAMES[int(np.abs(qd).argmax())]
        raise RuntimeError(f"velocity guard: {np.abs(qd).max():.1f} rad/s on {j}")
    if temp is not None and temp.max() >= TEMPERATURE_ABORT_C:
        raise RuntimeError(f"temperature guard: {temp.max():.0f} C")


# ------------------------------------------------------------------------------- camera
def _cube_symmetries():
    """The 24 rotations that map the cube onto itself (signed permutation matrices, det +1)."""
    out = []
    for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        for signs in np.ndindex(2, 2, 2):
            S = np.zeros((3, 3))
            S[perm, [0, 1, 2]] = np.where(np.array(signs) > 0, 1.0, -1.0)
            if np.linalg.det(S) > 0:
                out.append(S)
    return out


CUBE_SYMS = _cube_symmetries()
CAM_POSE_FRAMES = 30  # big-marker sightings averaged for the (fixed) camera pose; robot_calib smooths over 30
CUBE_FILTER_N = 3  # cube poses: median of the last N detections, so one bad frame cannot make it jump
CUBE_FILTER_GAP = 0.2  # s without a detection: start the filter over (old poses are not mixed in)
# After the median: move CUBE_SMOOTH of the way to each new median pose (position and rotation).
# 0.5 = ~1 extra camera frame of lag. Do not average many frames: 10 frames would add ~0.3 s of
# delay, beyond the 33-133 ms camera delay the policy was trained with.
CUBE_SMOOTH = 0.5


def _rot_angle(Ra, Rb):
    """Angle (rad) of the rotation between Ra and Rb."""
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)))


def smooth_pose(T_prev, T_new, alpha):
    """Move alpha of the way from T_prev to T_new: linear in position, along the shortest rotation."""

    out = np.eye(4)
    out[:3, 3] = T_prev[:3, 3] + alpha * (T_new[:3, 3] - T_prev[:3, 3])
    rvec = cv2.Rodrigues(T_prev[:3, :3].T @ T_new[:3, :3])[0]
    out[:3, :3] = T_prev[:3, :3] @ cv2.Rodrigues(alpha * rvec)[0]
    return out


def median_pose(Ts):
    """Robust pose from a few 4x4 samples: per-axis median position, and the rotation of the sample
    closest to the others (sum of rotation angles). A single outlier - a wrong position or a face
    read as the wrong one (90 deg flip) - is outvoted by the two good samples."""
    out = np.eye(4)
    out[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0)
    cost = [sum(_rot_angle(A[:3, :3], B[:3, :3]) for B in Ts) for A in Ts]
    out[:3, :3] = Ts[int(np.argmin(cost))][:3, :3]
    return out


class CubeCamera(threading.Thread):
    """RealSense thread: cube pose in the sim world frame (cube markers + big marker)."""

    def __init__(self, cam_dir: Path, show: bool):
        super().__init__(daemon=True)
        sys.path.insert(0, str(cam_dir))
        import cube_tracker
        import robot_calib
        from cam_utils import Camera, T_of

        self.ct, self.rc, self.Camera, self.T_of = cube_tracker, robot_calib, Camera, T_of
        self.markers = cam_dir / cube_tracker.MARKERS_FILE
        self.calib = cam_dir / robot_calib.CALIB_FILE
        for f, how in ((self.markers, "make_cube_print.py"), (self.calib, "robot_calib.py")):
            if not f.exists():
                raise SystemExit(f"{f} is missing: run {how} in {cam_dir} first")
        self.show = show
        self.lock = threading.Lock()
        self.T_world_cube = None
        self.stamp = -1e9
        self.status = "starting"
        self.image = None
        self.error = None
        self.running = True

    def run(self):
        import pyrealsense2 as rs

        try:
            pl = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.ct.COLOR_W, self.ct.COLOR_H, rs.format.bgr8, self.ct.FPS)
            prof = pl.start(cfg)
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            cam = self.Camera(intr)
            tracker = self.ct.CubeMarkerTracker(cam, self.markers)
            robot = self.rc.RobotFrame(cam, self.calib)
            T_wc = None  # camera -> sim world, measured once from the big marker, then fixed
            recent = deque(maxlen=CUBE_FILTER_N)  # (time, raw cube pose) for the median filter
            filt = None  # smoothed cube pose in the world
            try:
                while self.running:
                    img = np.asanyarray(pl.wait_for_frames().get_color_frame().get_data()).copy()
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    pose = tracker.update(gray)
                    if T_wc is None:
                        # average CAM_POSE_FRAMES sightings of the big marker, then lock it: the
                        # camera does not move, and the cube on the palm may hide the marker later
                        T = robot.world_from_cam(gray)
                        if T is not None and len(robot.recent) >= CAM_POSE_FRAMES:
                            T_wc = T
                            print("camera pose locked from the big marker (it may be covered now)")
                    if pose is not None and T_wc is not None:
                        now = time.monotonic()
                        if recent and now - recent[-1][0] > CUBE_FILTER_GAP:
                            recent.clear()  # the cube was lost for a while: do not mix in old poses
                            filt = None
                        recent.append((now, T_wc @ self.T_of(*pose)))
                        if len(recent) == CUBE_FILTER_N:
                            med = median_pose([T for _, T in recent])
                            filt = med if filt is None else smooth_pose(filt, med, CUBE_SMOOTH)
                        with self.lock:
                            if len(recent) == CUBE_FILTER_N:
                                self.T_world_cube = filt
                                self.stamp = now
                                self.status = f"cube ok ({len(tracker.used)} markers)"
                            else:  # the last published pose ages out until the filter is full again
                                self.status = f"cube filter {len(recent)}/{CUBE_FILTER_N}"
                    else:
                        with self.lock:
                            self.status = ("no cube markers" if pose is None else "") + (
                                f"  big marker {len(robot.recent)}/{CAM_POSE_FRAMES}" if T_wc is None else ""
                            )
                    if self.show:
                        if pose is not None:  # raw detection of this frame: grey
                            self.ct.draw_cube(img, cam, *pose, tracker.size, (110, 110, 110))
                        if filt is not None and recent and time.monotonic() - recent[-1][0] < 0.3:
                            Tc = np.linalg.inv(T_wc) @ filt  # filtered pose = what the policy gets: green
                            self.ct.draw_cube(img, cam, Tc[:3, :3], Tc[:3, 3], tracker.size, (0, 255, 0))
                        with self.lock:
                            self.image = img
            finally:
                pl.stop()
        except Exception as e:  # handed to the main thread
            self.error = e

    def latest(self):
        """-> (4x4 cube pose in the sim world or None, age in s, status text)."""
        if self.error is not None:
            raise RuntimeError(f"camera thread failed: {self.error}") from self.error
        with self.lock:
            return self.T_world_cube, time.monotonic() - self.stamp, self.status


# -------------------------------------------------------------------------- observation
class ObsBuilder:
    """Same layout as env.py: [q - q_ref, target - q_ref, rel * 10, R[:, :2]] x N_STACK
    (oldest first). Before the first step every slot holds the first frame, as after reset."""

    def __init__(self):
        self.frames = None
        self.S = None  # cube symmetry chosen at start

    def cube_terms(self, T_world_cube):
        R = T_world_cube[:3, :3]
        if self.S is None:
            # The cube is symmetric, and the sim always starts it with its own +z up (yaw only).
            # Pick the equivalent cube frame whose z axis points most up, and keep it.
            self.S = max(CUBE_SYMS, key=lambda S: (R @ S)[2, 2])
        rel = T_world_cube[:3, 3] - PALM_POS
        return rel, R @ self.S

    def push(self, q, target, rel, R):
        q_ref = np.asarray(Q_REF)
        f = np.concatenate([q - q_ref, target - q_ref, rel * 10, R[:, :2].reshape(6)])
        if self.frames is None:
            self.frames = np.repeat(f[None], N_STACK, axis=0)
        else:
            self.frames = np.concatenate([self.frames[1:], f[None]])

    def tensor(self, device):
        return torch.tensor(self.frames.reshape(1, -1), dtype=torch.float32, device=device)


# ------------------------------------------------------------------------------- policy
def load_policy(path: Path, device: str = "cpu"):
    try:
        from .env import OBS_DIM
        from .train_ppo import ActorCritic
        from .train_sac import SACAgent
    except ImportError:
        from env import OBS_DIM
        from train_ppo import ActorCritic
        from train_sac import SACAgent

    ck = torch.load(path, map_location=device)
    algo = ck.get("algo", "ppo")
    net = (SACAgent if algo == "sac" else ActorCritic)(OBS_DIM, 16).to(device)
    net.load_state_dict(ck["net"])
    net.eval()

    @torch.no_grad()
    def act(obs: torch.Tensor) -> np.ndarray:
        a = net.act(obs, deterministic=True) if algo == "sac" else net.actor(net.norm(obs))
        return a.clamp(-1.0, 1.0)[0].cpu().numpy()

    print(f"policy: {path} ({algo})")
    return act


# ------------------------------------------------------------------------------- viewer
class SimMirror:
    """Genesis viewer showing the measured hand pose and the tracked cube (no physics use)."""

    def __init__(self):
        import genesis as gs

        try:
            from .env import Leap_cube
        except ImportError:
            from env import Leap_cube
        gs.init(backend=gs.cpu, precision="32")
        self.env = Leap_cube(num_envs=1, show_viewer=True, randomize=False)
        self.idx = torch.tensor([0], device=gs.device)
        self.dev = gs.device

    def show(self, q, T_world_cube):
        from cam_utils import quat_wxyz

        e = self.env
        qt = torch.tensor(q[None], dtype=torch.float32, device=self.dev)
        e.hand.set_dofs_position(qt, e.dofs, envs_idx=self.idx, zero_velocity=True)
        e.hand.control_dofs_position(qt, e.dofs, envs_idx=self.idx)
        if T_world_cube is not None:
            p = torch.tensor(T_world_cube[None, :3, 3], dtype=torch.float32, device=self.dev)
            qq = torch.tensor(np.array(quat_wxyz(T_world_cube[:3, :3]))[None], dtype=torch.float32, device=self.dev)
            e.cube.set_pos(p, envs_idx=self.idx, zero_velocity=True)
            e.cube.set_quat(qq, envs_idx=self.idx, zero_velocity=True)
        e.scene.step()


# --------------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="checkpoint (.pt); omit to choose from a list")
    p.add_argument("--check", action="store_true", help="torque off: show real joints + cube, no policy")
    p.add_argument("--shadow", action="store_true", help="torque off: run the policy, command nothing")
    p.add_argument("--viewer", action="store_true",
                   help="mirror the real hand + cube in a Genesis viewer (instead of the camera window)")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS,
                   help=f"policy steps (default {MAX_STEPS} = one training episode at {POLICY_HZ} Hz)")
    p.add_argument("--port", default=os.environ.get("LEAP_PORT", "/dev/ttyUSB0"),
                   help="serial adapter (default: $LEAP_PORT)")
    args = p.parse_args()
    # OpenCV's window and the Genesis viewer deadlock in one process, so only one of them is shown
    args.window = not args.viewer
    return args


def show_window(cam: CubeCamera, lines):
    """Camera image with status text; returns False when 'q' was pressed."""

    with cam.lock:
        img = None if cam.image is None else cam.image.copy()
    if img is None:
        return True
    for k, s in enumerate(lines):
        cv2.putText(img, s, (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("LEAP real", img)
    return cv2.waitKey(1) & 0xFF != ord("q")


def wait_for_cube(cam: CubeCamera, window: bool, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        T, age, status = cam.latest()
        if T is not None and age < MAX_POSE_AGE:
            return T
        if window:
            show_window(cam, [f"waiting for the cube: {status}"])
        time.sleep(0.03)
    raise SystemExit(f"no cube pose after {timeout:.0f} s ({cam.latest()[2]}): "
                     "are the cube markers and the big marker (id 20) in view?")


def run_check(hand: LeapHand, cam: CubeCamera, mirror, window: bool):
    """Torque off: print the measured joints and the cube, mirror them in the viewer."""
    print("CHECK mode: torque is OFF. Move the fingers by hand and compare with the viewer.")
    print(f"cube start in the sim, relative to the palm: {np.round(CUBE_START_REL * 100, 1)} cm")
    last = 0.0
    rate = Rate(POLICY_HZ)
    sym = ObsBuilder()  # the cube frame the policy would see (+z up, fixed at the first sighting)
    yaw_deg, yaw_prev = 0.0, None
    while True:
        q, _, _ = hand.read()
        T, age, status = cam.latest()
        T = T if age < MAX_POSE_AGE else None
        if T is not None:  # yaw about world +z, unwrapped: CCW seen from above = increasing
            _, R = sym.cube_terms(T)
            y = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
            if yaw_prev is not None:
                yaw_deg += (y - yaw_prev + 180.0) % 360.0 - 180.0
            yaw_prev = y
        if mirror is not None:
            mirror.show(q, T)
        if time.monotonic() - last > 1.0:
            last = time.monotonic()
            print(" ".join(f"{n}={np.degrees(v):+5.0f}" for n, v in zip(JOINT_NAMES, q, strict=True)))
            if T is not None:
                print(f"   cube rel palm {np.round((T[:3, 3] - PALM_POS) * 100, 1)} cm   yaw {yaw_deg:+.0f} deg   ({status})")
            else:
                print(f"   cube: {status}")
        if window:
            rel = "" if T is None else f"cube rel palm {np.round((T[:3, 3] - PALM_POS) * 100, 1)} cm"
            yaw_line = "" if T is None else f"yaw {yaw_deg:+.0f} deg (turn CCW from above: must go UP)"
            if not show_window(cam, ["CHECK (torque off) - q quits", status, rel, yaw_line]):
                return
        rate.sleep()


def shadow_passed(model: Path) -> Path | None:
    """The newest shadow log of this checkpoint that ran to the end, or None."""
    for f in sorted(LOG_DIR.glob("shadow_*.npz"), reverse=True):
        d = np.load(f)
        if str(d["model"]) == str(model.resolve()) and str(d["stop_reason"]) == "max steps":
            return f
    return None


def main():
    args = parse_args()
    lo = np.maximum(JOINT_LO, HW_LO[HW_TO_SIM]) + LIMIT_MARGIN_RAD
    hi = np.minimum(JOINT_HI, HW_HI[HW_TO_SIM]) - LIMIT_MARGIN_RAD
    q_start = np.clip(np.asarray(Q_REF, float), lo, hi)  # the sim's start pose (flat hand)

    act = model = None
    if not args.check:
        if args.model:
            model = Path(args.model)
        else:
            try:
                from .demo import pick_checkpoint
            except ImportError:
                from demo import pick_checkpoint
            model = pick_checkpoint()
        if not args.shadow:
            passed = shadow_passed(model)
            if passed is None:
                raise SystemExit(f"no finished shadow pass for {model} in {LOG_DIR}/: run --shadow first")
            print(f"shadow pass found: {passed} (check it before going on)")
        act = load_policy(model)

    cam = CubeCamera(CAM_DIR, show=args.window)
    cam.start()
    mirror = SimMirror() if args.viewer else None
    hand = LeapHand(args.port)
    log = []
    q_rest = None  # measured pose at torque on (set below)
    stop_reason = "error"
    try:
        hand.connect()
        q, _, _ = hand.read()
        temp = hand.read_temperature()
        print(f"hand connected, motor temperature {temp.min():.0f}-{temp.max():.0f} C")
        check_guards(np.zeros(16), np.zeros(16), temp)

        if args.check:
            run_check(hand, cam, mirror, args.window)
            stop_reason = "check done"
            return

        if not args.shadow:
            print(f"place the cube on the palm now: torque comes on in {START_DELAY_S:.0f} s")
            t_end = time.monotonic() + START_DELAY_S
            while time.monotonic() < t_end:  # keep the camera window live while the cube is placed
                if args.window and not show_window(
                    cam, [f"PLACE THE CUBE - torque on in {t_end - time.monotonic():.1f} s", cam.latest()[2]]
                ):
                    raise KeyboardInterrupt
                time.sleep(0.03)
            q, _, _ = hand.read()  # stage the measured pose as the setpoint, then torque on
            q_rest = q.copy()  # where the hand rests unpowered: it goes back here before torque off
            hand.enable(q)
            print(f"torque ON (P/I/D {KP}/{KI}/{KD}, {CURRENT_LIMIT_MA} mA); "
                  f"ramping to the start pose over {INIT_DURATION_S:.0f} s")
            ramp(hand, q, q_start, INIT_DURATION_S, tick=(
                lambda left: show_window(cam, [f"TORQUE ON - moving to the start pose, {left}", cam.latest()[2]])
            ) if args.window else None)
        wait_for_cube(cam, args.window)

        obs = ObsBuilder()
        q, qd, cur = hand.read()
        target = q_start.copy()
        T, _, _ = cam.latest()
        obs.push(q, target, *obs.cube_terms(T))  # history starts from the live state
        mode = "SHADOW (nothing commanded)" if args.shadow else "RUNNING"
        print(f"{mode}: {args.max_steps} steps at {POLICY_HZ} Hz - Ctrl+C or 'q' stops")

        t_run = time.monotonic()
        rate = Rate(POLICY_HZ)
        hz = float(POLICY_HZ)  # measured loop rate (smoothed)
        t_prev = None
        step = 0
        temp_now = temp
        while step < args.max_steps:
            t0 = time.monotonic()
            if t_prev is not None:
                hz = 0.9 * hz + 0.1 / max(t0 - t_prev, 1e-3)
            t_prev = t0
            q, qd, cur = hand.read()
            if step % POLICY_HZ == 0:
                temp_now = hand.read_temperature()
            check_guards(qd, cur, temp_now)
            if not args.shadow and step >= 10 and np.abs(target - q).max() > TRACKING_ERROR_ABORT_RAD:
                j = JOINT_NAMES[int(np.abs(target - q).argmax())]
                raise RuntimeError(f"tracking guard: {np.abs(target - q).max():.2f} rad on {j}")

            T, age, status = cam.latest()
            if age > LOST_STOP:
                stop_reason = f"cube not seen for {age:.1f} s ({status})"
                break
            a = np.zeros(16)
            if age <= MAX_POSE_AGE:
                rel, R = obs.cube_terms(T)
                if rel[2] < 0.02 or np.linalg.norm(rel[:2]) > 0.15:  # env.py's 'fallen'
                    stop_reason = f"cube off the palm (rel {np.round(rel * 100, 1)} cm)"
                    break
                obs.push(q, target, rel, R)
                a = act(obs.tensor("cpu"))
                new = np.clip(target + ACTION_SCALE * a, lo, hi)
                if np.abs(new - target).max() > MAX_COMMAND_STEP_RAD + 1e-6:
                    j = JOINT_NAMES[int(np.abs(new - target).argmax())]
                    raise RuntimeError(f"command-step guard: {np.abs(new - target).max():.3f} rad on {j}")
                target = new
            # else: pose too old -> keep the targets (hold still) until it comes back
            if not args.shadow:
                hand.write(target)

            log.append(
                dict(t=t0 - t_run, q=q, target=target.copy(), action=a, current=cur,
                     cube=np.full((4, 4), np.nan) if T is None else T, pose_age=age)
            )
            if mirror is not None and step % MIRROR_EVERY == 0:
                mirror.show(q, T)  # its redraw can stall the loop, so not every step
            if args.window:
                lines = [f"{mode}  step {step}/{args.max_steps}   {hz:.1f} Hz",
                         f"{status}   pose age {age * 1000:.0f} ms",
                         f"max current {np.abs(cur).max():.0f} mA"]
                if not show_window(cam, lines):
                    stop_reason = "q pressed"
                    break
            if step % POLICY_HZ == 0:
                print(f"t {t0 - t_run:5.1f}s  {hz:4.1f} Hz  |a| {np.abs(a).mean():.2f}  max current "
                      f"{np.abs(cur).max():4.0f} mA  pose age {age * 1000:3.0f} ms  {status}")
            step += 1
            rate.sleep()
        else:
            stop_reason = "max steps"
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
    except Exception as e:
        stop_reason = f"error: {e}"
        raise
    finally:
        print(f"stopping: {stop_reason}")
        try:
            if hand.torque:
                q, _, _ = hand.read()
                # back to the pose it rested in before torque on (not the flat start pose), so the
                # fingers do not drop when the torque goes off
                home = q_start if q_rest is None else q_rest
                print(f"returning to the rest pose it started from over {RETURN_HOME_S:.0f} s, then torque off")
                ramp(hand, q, home, RETURN_HOME_S)
        except Exception as e:
            print(f"could not open the hand ({e}); switching torque off")
        finally:
            if hand.torque:
                hand.disable()
            hand.close()
            cam.running = False
        if log:
            kind = "shadow" if args.shadow else "physical"
            out = LOG_DIR / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.npz"
            out.parent.mkdir(exist_ok=True)
            np.savez_compressed(
                out,
                **{k: np.stack([r[k] for r in log]) for k in log[0]},
                joint_names=np.array(JOINT_NAMES),
                shadow=args.shadow,
                stop_reason=stop_reason,
                model=str(model.resolve()),
                settings=str(vars(args)),
            )
            print(f"log: {out}")


if __name__ == "__main__":
    main()
