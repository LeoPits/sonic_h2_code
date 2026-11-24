"""Half-skeleton arms for VR_3PT ($QUEST_ARMS=ik): arm joint angles from IK, legs from the planner.

In plain VR_3PT the hybrid encoder (selector 1) gets only the head and the two hand points, and
the policy chooses elbows, torso and pelvis on its own. In this mode the Quest manager solves the
arm joints itself and the bridge sends a full joint reference to the robot encoder (selector 3,
the PLANNER path): legs from the planner, the 17 waist + arm joints from here
(bridge.held_upper_reference, the same override the VR_3PT exit ramp uses).

The IK runs on the **G1** model, in the G1 space of the VR_3PT calibration (g1 profile). The
selector-3 encoder is SONIC's frozen G1 robot encoder: it reads the 29 numbers as a G1 pose, and
TRACE's decoder makes the H2 imitate that motion through a learned G1<->H2 joint map (joint axes
and arrangement differ). H2 angles sent as they are were tracked with a 32 deg median joint error
(sim 20261124-145102); G1 angles describe the pose the encoder expects.

Per arm (7 joints, pelvis frame), prioritized damped least squares:
  1. palm position = the VR_3PT hand target (controller: precise);
  2. hand orientation, in what the position leaves free;
  3. in the remaining null space (the swivel), the elbow turns toward the operator's elbow from
     Meta body tracking (estimated, so only its direction about the shoulder->wrist line is used),
     plus a weak pull toward the default arm pose.
A joint at its limit that the step pushes further out is taken out of the problem. The elbow
never goes past straight. A joint speed limit (whole arm step scaled) and a low-pass filter
on the velocity are applied.

On the H2 model (robot="h2") the wrist pitch (+-33 deg) leaves the elbow little room once the hand
orientation is imposed; the G1 wrist reaches +-92 deg.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from interface.kinematics.h2 import H2_JOINT_NAMES_LOCAL
from interface.teleop.h2_vr3pt_kinematics import (
    H2_NATIVE_POLICY_TO_LOCAL,
    h2_local_joints_from_g1_compatible_feedback,
)

SIDES = ("left", "right")
ROBOTS = ("g1", "h2")
# G1-semantic indices of the waist + arm joints (bridge.UPPER, upper_body_position order).
UPPER = np.array([2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28])
UPPER_NAMES = tuple(H2_JOINT_NAMES_LOCAL[H2_NATIVE_POLICY_TO_LOCAL[s]] for s in UPPER)
WAIST_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM_NAMES = {
    side: tuple(f"{side}_{j}_joint" for j in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw"))
    for side in SIDES
}
WRIST_FRAME = {side: f"{side}_wrist_yaw_link" for side in SIDES}
ELBOW_FRAME = {side: f"{side}_elbow_link" for side in SIDES}
SHOULDER_FRAME = {side: f"{side}_shoulder_pitch_link" for side in SIDES}
# Palm key point in the wrist_yaw_link frame (visualization.G1_KEY_FRAME_OFFSETS): the VR_3PT
# hand target is this point, with the wrist_yaw_link orientation.
PALM_OFFSETS = {"left": np.array([0.18, -0.025, 0.0]), "right": np.array([0.18, 0.025, 0.0])}

# XR axes -> robot axes (pico._process_xrt_3pt_pose).
XRT_TO_ROBOT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# PICO/SMPL 24-joint layout: shoulder, elbow per side.
SKELETON_ARM = {"left": (16, 18), "right": (17, 19)}
SPINE3, PELVIS = 9, 0
# Default (planner / deploy) angles of the UPPER joints, the same on G1 and H2 (bridge.G1_DEFAULT).
UPPER_DEFAULT = np.array([0, 0, 0, .2, .2, .2, -.2, 0, 0, .6, .6, 0, 0, 0, 0, 0, 0], dtype=np.float64)
# G1-compatible 29D feedback (G1 MuJoCo order) indices of the UPPER joints (pico.FeedbackReader).
FEEDBACK_UPPER = np.array([12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
# Elbow zero is not the straight arm on either robot (G1 straight at ~+82 deg, H2 at ~+84.5 deg);
# beyond straight the forearm bends backwards. The IK stops this much before straight.
ELBOW_MARGIN = np.radians(3.0)


def arms_mode_from_env(value: str | None = None) -> str:
    mode = (value if value is not None else os.environ.get("QUEST_ARMS", "points")).strip() or "points"
    if mode not in {"points", "ik"}:
        raise ValueError("QUEST_ARMS must be points or ik")
    return mode


def waist_mode_from_env(value: str | None = None) -> str:
    mode = (value if value is not None else os.environ.get("QUEST_ARMS_WAIST", "fixed")).strip() or "fixed"
    if mode not in {"fixed", "skel"}:
        raise ValueError("QUEST_ARMS_WAIST must be fixed or skel")
    return mode


def upper_from_feedback(feedback_q: np.ndarray, robot: str = "g1") -> np.ndarray:
    """17 waist + arm angles (UPPER order) from the runtime's G1-compatible 29D feedback.

    g1: the feedback as the G1 FK reads it (VR_3PT calibration); h2: the native H2 angles.
    """
    feedback_q = np.asarray(feedback_q, dtype=np.float64)
    if robot == "g1":
        return feedback_q[FEEDBACK_UPPER].copy()
    local = h2_local_joints_from_g1_compatible_feedback(feedback_q)
    return np.array([local[H2_JOINT_NAMES_LOCAL.index(n)] for n in UPPER_NAMES])


def elbow_straight_angle(robot_model, side: str) -> float:
    """Elbow angle with the largest shoulder-wrist distance (the straight arm), default pose."""
    q = robot_model.default_body_pose.copy()
    elbow = robot_model.dof_index(f"{side}_elbow_joint")
    best, best_d = 0.0, -1.0
    for angle in np.radians(np.arange(-30.0, 150.0, 0.5)):
        q[elbow] = angle
        robot_model.cache_forward_kinematics(q, auto_clip=False)
        d = np.linalg.norm(robot_model.frame_placement(WRIST_FRAME[side]).translation
                           - robot_model.frame_placement(SHOULDER_FRAME[side]).translation)
        if d > best_d:
            best, best_d = angle, d
    return float(best)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _dls(a: np.ndarray, damping: float) -> np.ndarray:
    """Damped pseudo-inverse A^T (A A^T + l^2 I)^-1."""
    return a.T @ np.linalg.inv(a @ a.T + damping ** 2 * np.eye(a.shape[0]))


class ArmIK:
    """Both arms from palm targets, plus the waist angles given from outside (G1 or H2 model)."""

    def __init__(self, robot: str = "g1", robot_model=None, *, iterations: int = 3, damping: float = 0.04,
                 rot_weight: float = 0.3, elbow_gain: float = 0.3, posture_gain: float = 0.01,
                 max_joint_speed: float = 3.0, max_waist_speed: float = 0.5,
                 velocity_filter: float = 0.3):
        if robot not in ROBOTS:
            raise ValueError(f"ArmIK robot must be one of {ROBOTS}")
        if robot_model is None:
            if robot == "g1":
                from interface.kinematics.g1 import instantiate_g1_robot_model
                robot_model = instantiate_g1_robot_model()
            else:
                from interface.kinematics.h2 import instantiate_h2_robot_model
                robot_model = instantiate_h2_robot_model()
        self.robot = robot
        self.model = robot_model
        self.iterations = int(iterations)
        self.damping = float(damping)
        self.rot_weight = float(rot_weight)
        self.elbow_gain = float(elbow_gain)
        self.posture_gain = float(posture_gain)
        self.max_joint_speed = float(max_joint_speed)
        self.max_waist_speed = float(max_waist_speed)
        self.velocity_filter = float(velocity_filter)
        self.arm_idx = {s: np.array([robot_model.dof_index(n) for n in ARM_NAMES[s]]) for s in SIDES}
        self.waist_idx = np.array([robot_model.dof_index(n) for n in WAIST_NAMES])
        self.upper_idx = np.array([robot_model.dof_index(n) for n in UPPER_NAMES])
        self.lower = robot_model.lower_joint_limits.copy()
        self.upper = robot_model.upper_joint_limits.copy()
        self.elbow_max = {}
        for side in SIDES:
            elbow = robot_model.dof_index(f"{side}_elbow_joint")
            self.elbow_max[side] = elbow_straight_angle(robot_model, side) - ELBOW_MARGIN
            self.upper[elbow] = min(self.upper[elbow], self.elbow_max[side])
        self.neutral = robot_model.default_body_pose.copy()
        self.neutral[self.upper_idx] = UPPER_DEFAULT
        self.q = self.neutral.copy()
        self.velocity = np.zeros(len(UPPER))
        self.residual = {s: (0.0, 0.0) for s in SIDES}  # metres, degrees

    # -- state -------------------------------------------------------------------------------
    def reset(self, upper: np.ndarray | None = None) -> None:
        """Warm start from 17 measured angles (UPPER order), or the default pose."""
        self.q = self.neutral.copy()
        if upper is not None:
            upper = np.asarray(upper, dtype=np.float64)
            if upper.shape != (len(UPPER),) or not np.isfinite(upper).all():
                raise ValueError("upper body angles must be 17 finite values")
            self.q[self.upper_idx] = upper
        self.q = np.clip(self.q, self.lower, self.upper)
        self.velocity[:] = 0.0

    def upper_angles(self) -> np.ndarray:
        return self.q[self.upper_idx].copy()

    def palm_pose(self, side: str, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Palm point and wrist_yaw_link rotation matrix (pelvis frame)."""
        self.model.cache_forward_kinematics(self.q if q is None else q, auto_clip=False)
        wrist = self.model.frame_placement(WRIST_FRAME[side])
        return wrist.translation + wrist.rotation @ PALM_OFFSETS[side], wrist.rotation.copy()

    # -- solve -------------------------------------------------------------------------------
    def solve(self, targets: dict, dt: float, waist: np.ndarray | None = None,
              elbow_hints: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """One control tick.

        targets: side -> (palm position (3,), wrist orientation quaternion wxyz (4,)), pelvis frame.
        waist: yaw, roll, pitch (rad); None = 0 (upright).
        elbow_hints: side -> shoulder->elbow direction (pelvis frame) or None.
        Returns the 17 UPPER angles and their velocity (rad/s).
        """
        dt = min(max(float(dt), 1e-3), 0.05)  # a stream gap must not lift the speed limit
        previous = self.q.copy()
        q = self.q.copy()
        waist_target = np.zeros(3) if waist is None else np.asarray(waist, dtype=np.float64)
        step = np.clip(waist_target - q[self.waist_idx], -self.max_waist_speed * dt, self.max_waist_speed * dt)
        q[self.waist_idx] = q[self.waist_idx] + step
        q = np.clip(q, self.lower, self.upper)
        for side in SIDES:
            if side not in targets or targets[side] is None:
                continue
            position, quat = targets[side]
            target_pos = np.asarray(position, dtype=np.float64)
            target_rot = sRot.from_quat(np.asarray(quat, dtype=np.float64), scalar_first=True)
            hint = None if elbow_hints is None else elbow_hints.get(side)
            q = self._solve_arm(side, q, target_pos, target_rot, hint)
        # Joint speed limit against the previous output: the whole arm step is scaled, so the
        # arm stays on the solver's path (clipping joints one by one bends it into odd poses).
        limit = self.max_joint_speed * dt
        for side in SIDES:
            idx = self.arm_idx[side]
            step = q[idx] - previous[idx]
            largest = np.abs(step).max()
            if largest > limit:
                q[idx] = previous[idx] + step * (limit / largest)
        q = np.clip(q, self.lower, self.upper)
        raw_velocity = (q[self.upper_idx] - previous[self.upper_idx]) / dt
        a = self.velocity_filter
        self.velocity = (1.0 - a) * self.velocity + a * raw_velocity
        self.q = q
        for side in SIDES:
            if side in targets and targets[side] is not None:
                self.residual[side] = self._residual(side, *targets[side])
        return self.upper_angles(), self.velocity.copy()

    def _solve_arm(self, side, q, target_pos, target_rot, hint):
        idx = self.arm_idx[side]
        model = self.model
        for _ in range(self.iterations):
            model.cache_forward_kinematics(q, auto_clip=False)
            wrist = model.frame_placement(WRIST_FRAME[side])
            offset = wrist.rotation @ PALM_OFFSETS[side]
            palm = wrist.translation + offset
            e_pos = target_pos - palm
            norm = np.linalg.norm(e_pos)
            if norm > 0.1:  # keep each Gauss-Newton step local
                e_pos *= 0.1 / norm
            e_rot = (target_rot * sRot.from_matrix(wrist.rotation).inv()).as_rotvec()
            angle = np.linalg.norm(e_rot)
            if angle > 0.5:
                e_rot *= 0.5 / angle
            jac = model.frame_jacobian(WRIST_FRAME[side], q)[:, idx]
            j_palm_all = jac[:3] - _skew(offset) @ jac[3:]
            j_rot_all = jac[3:]
            # Per tick, not per iteration: a slow drift of the swivel, never a jump.
            secondary = (self.posture_gain / self.iterations) * (self.neutral[idx] - q[idx])
            if hint is not None:
                secondary = secondary + self._elbow_step(side, q, idx, palm, hint)
            at_lower = q[idx] <= self.lower[idx] + 1e-4
            at_upper = q[idx] >= self.upper[idx] - 1e-4
            free = np.ones(len(idx), dtype=bool)
            for _pass in range(3):
                # A joint at its limit that the step pushes further out is taken out of the
                # problem. Otherwise the wrist pitch (+-33 deg) sits at its stop, the solver keeps
                # counting on it, and the shoulder walks the arm backwards.
                j_palm = j_palm_all * free
                j_rot = j_rot_all * free
                # Task priority: palm position first, orientation in what is left. Weighting
                # both in one least-squares problem fell into arm-behind-the-back minima when a
                # far target with a large rotation arrived at once. The null-space projectors
                # are exact (undamped pseudo-inverse): a damped one leaks the orientation step
                # into the palm position.
                dq = _dls(j_palm, self.damping) @ e_pos
                null_p = np.eye(len(idx)) - np.linalg.pinv(j_palm, rcond=1e-4) @ j_palm
                dq = dq + null_p @ (_dls(j_rot @ null_p, self.damping / max(self.rot_weight, 1e-3))
                                    @ (e_rot - j_rot @ dq))
                a = np.vstack([j_palm, j_rot])
                null = np.eye(len(idx)) - np.linalg.pinv(a, rcond=1e-4) @ a
                dq = dq + null @ (secondary * free)
                blocked = free & ((at_lower & (dq < 0)) | (at_upper & (dq > 0)))
                if not blocked.any():
                    break
                free &= ~blocked
            q = q.copy()
            q[idx] = np.clip(q[idx] + dq, self.lower[idx], self.upper[idx])
        return q

    def _elbow_step(self, side, q, idx, palm, hint):
        """Joint step that turns the elbow about the shoulder->wrist line toward the hint."""
        model = self.model
        shoulder = model.frame_placement(SHOULDER_FRAME[side]).translation
        elbow = model.frame_placement(ELBOW_FRAME[side]).translation
        wrist = model.frame_placement(WRIST_FRAME[side]).translation
        axis = wrist - shoulder
        if np.linalg.norm(axis) < 1e-3:
            return np.zeros(len(idx))
        axis = axis / np.linalg.norm(axis)
        rel = elbow - shoulder
        along = rel @ axis
        current = rel - along * axis
        wanted = np.asarray(hint, dtype=np.float64)
        wanted = wanted - (wanted @ axis) * axis
        if np.linalg.norm(current) < 0.02 or np.linalg.norm(wanted) < 0.2 * np.linalg.norm(hint):
            return np.zeros(len(idx))  # arm nearly straight or hint along the line: no swivel
        wanted = wanted / np.linalg.norm(wanted) * np.linalg.norm(current)
        error = (shoulder + along * axis + wanted) - elbow
        j_elbow = model.frame_jacobian(ELBOW_FRAME[side], q)[:3, idx]
        return self.elbow_gain * (_dls(j_elbow, self.damping) @ error)

    def _residual(self, side, position, quat):
        palm, rot = self.palm_pose(side)
        target_rot = sRot.from_quat(np.asarray(quat, dtype=np.float64), scalar_first=True)
        angle = np.degrees((target_rot * sRot.from_matrix(rot).inv()).magnitude())
        return float(np.linalg.norm(np.asarray(position) - palm)), float(angle)


class SkeletonUpperBody:
    """Elbow directions and waist angles from the Meta body skeleton (24x7, XR frame)."""

    STALE_TICKS = 15  # identical skeletons in a row = body tracking frozen (~0.3 s at 50 Hz)

    def __init__(self, waist_mode: str = "fixed", deadband_deg: float = 5.0,
                 limits_deg=((-30.0, 30.0), (-10.0, 10.0), (-10.0, 25.0))):
        self.waist_mode = waist_mode
        self.deadband = np.radians(deadband_deg)
        self.limits = np.radians(np.asarray(limits_deg))
        self._waist_neutral: tuple[sRot, sRot] | None = None
        self._last_body: np.ndarray | None = None
        self._same = 0

    def reset(self) -> None:
        """Next skeleton defines the neutral (upright) waist."""
        self._waist_neutral = None

    def _fresh(self, body) -> bool:
        if body is None:
            return False
        body = np.asarray(body, dtype=np.float64)
        if body.shape != (24, 7) or not np.isfinite(body).all():
            return False
        if self._last_body is not None and np.array_equal(body, self._last_body):
            self._same += 1
        else:
            self._same = 0
        self._last_body = body
        return self._same < self.STALE_TICKS

    def update(self, body, frame_inv: sRot | None):
        """(elbow_hints, waist) for one tick; frame_inv = the VR_3PT heading frame inverse."""
        if not self._fresh(body):
            return {}, None
        body = self._last_body
        frame = frame_inv if frame_inv is not None else sRot.identity()
        hints = {}
        for side, (shoulder, elbow) in SKELETON_ARM.items():
            d = XRT_TO_ROBOT @ (body[elbow, :3] - body[shoulder, :3])
            if np.linalg.norm(d) > 0.05:
                hints[side] = frame.apply(d / np.linalg.norm(d))
        waist = self._waist(body, frame) if self.waist_mode == "skel" else None
        return hints, waist

    def _waist(self, body, frame: sRot):
        """Spine bend since the neutral sample, minus the pelvis turn, in the heading frame.

        World-frame deltas (R R0^-1) cancel the Meta joint-axis conventions, so no joint-frame
        calibration is needed.
        """
        def robot_rot(row):
            m = sRot.from_quat(body[row, 3:]).as_matrix()
            return sRot.from_matrix(XRT_TO_ROBOT @ m @ XRT_TO_ROBOT.T)
        pelvis, spine = robot_rot(PELVIS), robot_rot(SPINE3)
        if self._waist_neutral is None:
            self._waist_neutral = (pelvis, spine)
        pelvis0, spine0 = self._waist_neutral
        bend = (pelvis * pelvis0.inv()).inv() * (spine * spine0.inv())
        bend = frame * bend * frame.inv()
        # H2 waist chain: yaw (Z), then roll (X), then pitch (Y)
        angles = bend.as_euler("ZXY")
        angles = np.sign(angles) * np.maximum(np.abs(angles) - self.deadband, 0.0)
        return np.clip(angles, self.limits[:, 0], self.limits[:, 1])
