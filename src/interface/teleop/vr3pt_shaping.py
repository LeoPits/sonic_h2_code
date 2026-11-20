"""Shape the VR_3PT targets for third-person teleoperation (operator behind the robot).

SONIC's 3-point encoder was trained with the headset on the robot's head (first person): the
neck target says how the robot torso should bend and twist. Driving the robot from behind, the
operator looks at the object and at the robot, so the head pitches down and turns sideways
(2026-11-20 real sessions: pitch up to 41 deg, yaw down to -66 deg). The policy then bends and
twists the torso, and shifts the pelvis to keep its balance: the robot moves away from the object.

QUEST_NECK selects what the neck target follows:
  follow  the operator's head orientation (upstream behaviour)
  fixed   the calibration attitude: torso upright, never twisted by where the operator looks
  pitch   only looking down beyond a deadband, scaled by a gain: a deliberate forward bend
          for low objects; no yaw, no roll, no backward bend

QUEST_HAND_SCALE scales the operator's hand motion around the calibration point (wrist
targets only; the calibration instant is unchanged).

QUEST_REACH_CLAMP=1 keeps each wrist target inside a sphere around the robot shoulder (G1
geometry, the one the targets are expressed in). A target beyond the arm's reach can only be
reached by leaning or stepping, which the policy does to stay balanced; clamped, the hand stops at
the edge and the operator walks the robot closer with the stick.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation as sRot

NECK_MODES = ("follow", "fixed", "pitch")

# G1 shoulder_pitch_link origins in the pelvis frame (FK at zero waist) and the largest
# shoulder -> wrist key point distance (wrist key point = wrist_yaw_link + 0.18 m), sampled over
# the 7 arm joints within their limits (20000 samples) on the G1 URDF used for calibration.
# The arms hanging at rest are already at 0.559 m: the shoulder_pitch origin is not the centre of
# the shoulder, so the radius must stay above that or the clamp pulls the resting hands in.
G1_SHOULDERS = {
    "left": np.array([0.0, 0.100, 0.292]),
    "right": np.array([0.0, -0.100, 0.292]),
}
G1_MAX_REACH = 0.590


def neck_mode_from_env(value: str | None = None) -> str:
    mode = value if value is not None else os.environ.get("QUEST_NECK", "follow")
    if mode not in NECK_MODES:
        raise ValueError(f"Unsupported QUEST_NECK: {mode!r} (use {', '.join(NECK_MODES)})")
    return mode


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "")
    return float(value) if value.strip() else default


def hand_scale_from_env(value: float | None = None) -> float:
    """QUEST_HAND_SCALE: metres of wrist target motion per metre of operator hand motion.

    The targets are in G1 geometry (1.32 m) and the H2 (1.82 m) moves its wrist ~1.3 m per
    metre of target motion (analyze section 7, sim 2026-11-20). 0.75 gives ~1:1 on the real
    robot and maps the operator's arm reach onto the robot's. 1.0 = upstream.
    """
    scale = value if value is not None else _env_float("QUEST_HAND_SCALE", 1.0)
    if not 0.3 <= scale <= 1.5:
        raise ValueError("QUEST_HAND_SCALE must be within 0.3..1.5")
    return scale


class NeckShaper:
    """Turn the calibrated neck rotation (identity = attitude at calibration) into the target."""

    def __init__(self, mode: str | None = None, pitch_gain: float | None = None,
                 pitch_deadband_deg: float | None = None):
        self.mode = neck_mode_from_env(mode)
        self.pitch_gain = (pitch_gain if pitch_gain is not None
                           else _env_float("QUEST_NECK_PITCH_GAIN", 0.5))
        self.pitch_deadband_deg = (pitch_deadband_deg if pitch_deadband_deg is not None
                                   else _env_float("QUEST_NECK_PITCH_DEADBAND_DEG", 15.0))
        if not 0.0 <= self.pitch_gain <= 1.0:
            raise ValueError("QUEST_NECK_PITCH_GAIN must be within 0..1")
        if self.pitch_deadband_deg < 0.0:
            raise ValueError("QUEST_NECK_PITCH_DEADBAND_DEG must be >= 0")

    def describe(self) -> str:
        if self.mode == "follow":
            return "follow (neck follows the operator's head orientation, upstream)"
        if self.mode == "fixed":
            return "fixed (neck at the calibration attitude: robot torso upright, never twisted)"
        return (f"pitch (only looking down beyond {self.pitch_deadband_deg:.0f} deg, "
                f"gain {self.pitch_gain:.2f}; no yaw, no roll)")

    def __call__(self, neck_rot: sRot) -> sRot:
        if self.mode == "follow":
            return neck_rot
        if self.mode == "fixed":
            return sRot.identity()
        # Pitch about the robot Y axis, positive = looking down (head Z tips toward +X).
        _, pitch, _ = neck_rot.as_euler("ZYX", degrees=True)
        bend = max(pitch - self.pitch_deadband_deg, 0.0) * self.pitch_gain
        return sRot.from_euler("y", bend, degrees=True)


class ReachClamp:
    """Keep wrist targets inside the arm's reach sphere (G1 pelvis frame)."""

    def __init__(self, enabled: bool | None = None, radius: float | None = None):
        if enabled is None:
            enabled = os.environ.get("QUEST_REACH_CLAMP", "0").strip() == "1"
        self.enabled = bool(enabled)
        self.radius = (radius if radius is not None
                       else _env_float("QUEST_REACH_RADIUS", 0.97 * G1_MAX_REACH))
        if not 0.2 <= self.radius <= 1.0:
            raise ValueError("QUEST_REACH_RADIUS must be within 0.2..1.0 m")
        # Distance (m) each wrist target was pulled in at the last call; 0 when inside.
        self.last_excess = {"left": 0.0, "right": 0.0}

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return (f"on (wrist targets within {self.radius:.3f} m of the G1 shoulder; "
                f"max reach {G1_MAX_REACH:.3f} m)")

    def __call__(self, side: str, position: np.ndarray) -> np.ndarray:
        if not self.enabled:
            self.last_excess[side] = 0.0
            return position
        center = G1_SHOULDERS[side]
        offset = np.asarray(position, dtype=np.float64) - center
        distance = float(np.linalg.norm(offset))
        if distance <= self.radius:
            self.last_excess[side] = 0.0
            return position
        self.last_excess[side] = distance - self.radius
        return (center + offset * (self.radius / distance)).astype(np.asarray(position).dtype)
