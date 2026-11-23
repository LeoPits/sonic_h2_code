"""Wrist pivot for the Quest controllers in VR_3PT ($QUEST_WRIST_PIVOT=1).

The VR_3PT hand target is a point 0.18 m in front of the robot's wrist_yaw_link (the palm,
G1_KEY_FRAME_OFFSETS). Upstream (PICO) took the operator's hand from the body-tracking skeleton
wrist joint; with the Quest we take the controller grip pose, the centre of the fist. When the
operator bends the wrist, the grip point swings ~8 cm x angle around the anatomical wrist, while
a robot hand turning in place swings its palm point 18 cm x angle around the robot wrist. The
policy then gets a position and an orientation that no pure wrist rotation can satisfy, and
moves the elbow and shoulder instead: "the hand does not turn in place".

With the pivot on:
  1. the operator's hand point is the anatomical wrist, p_grip + R_grip * d (d fixed in the
     controller frame, measured once by `./start_simulation.sh quest-pivot-record`);
  2. the calibration maps it onto the robot wrist_yaw_link origin;
  3. the palm target is that point + R_target * k, k = the 0.18 m palm offset, so turning the
     hand moves the palm target exactly like a robot wrist turning in place.

At the calibration instant the target is the same as without the pivot.
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as sRot

# XR axes (OpenXR: X right, Y up, Z back) -> robot axes (X forward, Y left, Z up); same matrix
# as pico._process_xrt_3pt_pose.
XRT_TO_ROBOT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# Palm key point in the wrist_yaw_link frame (visualization.G1_KEY_FRAME_OFFSETS).
PALM_OFFSETS = {
    "left": np.array([0.18, -0.025, 0.0]),
    "right": np.array([0.18, 0.025, 0.0]),
}

DEFAULT_PIVOT_FILE = "/data/calib/quest_wrist_pivot.json"
SIDES = ("left", "right")


def solve_pivot(positions: np.ndarray, quats_xyzw: np.ndarray) -> dict:
    """Pivot calibration: the point fixed in the controller frame that stays still in space.

    Solves R_i d + p_i = c for d (controller frame) and c (space) by least squares.
    Returns offset, centre, rms/max residual (m) and the rotation spread (deg) of the samples.
    """
    positions = np.asarray(positions, dtype=np.float64)
    rots = sRot.from_quat(np.asarray(quats_xyzw, dtype=np.float64))
    mats = rots.as_matrix()
    n = len(positions)
    if n < 10:
        raise ValueError(f"pivot calibration needs at least 10 samples, got {n}")
    a = np.zeros((3 * n, 6))
    a[:, :3] = mats.reshape(3 * n, 3)
    a[:, 3:] = -np.tile(np.eye(3), (n, 1))
    b = -positions.reshape(3 * n)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    d, c = sol[:3], sol[3:]
    residual = np.linalg.norm(mats @ d + positions - c, axis=1)
    mean = rots.mean()
    spread = np.rad2deg((rots * mean.inv()).magnitude())
    return {
        "offset": d,
        "centre": c,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
        "residual_max": float(residual.max()),
        "spread_deg": float(np.percentile(spread, 95)),
    }


class WristPivot:
    """Move the controller hand point to the operator's wrist and add the robot palm back."""

    def __init__(self, enabled: bool | None = None, path: str | None = None,
                 offsets_xr: dict[str, np.ndarray] | None = None):
        if enabled is None:
            enabled = os.environ.get("QUEST_WRIST_PIVOT", "0").strip() == "1"
        self.enabled = bool(enabled)
        self.path = path or os.environ.get("QUEST_WRIST_PIVOT_FILE", DEFAULT_PIVOT_FILE)
        self.error = ""
        self.offsets_xr: dict[str, np.ndarray] = {}
        if not self.enabled:
            return
        if offsets_xr is None:
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                offsets_xr = {side: data[side]["offset_xr"] for side in SIDES}
            except (OSError, KeyError, ValueError) as exc:
                self.enabled = False
                self.error = f"cannot read {self.path} ({exc}); run quest-pivot-record"
                return
        self.offsets_xr = {s: np.asarray(offsets_xr[s], dtype=np.float64) for s in SIDES}
        for side, d in self.offsets_xr.items():
            if d.shape != (3,) or not 0.0 < np.linalg.norm(d) < 0.25:
                self.enabled = False
                self.error = f"{side} offset {d} is not a plausible wrist (0..25 cm)"
                return
        # Same offset in the robot-axes controller frame used after the frame change.
        self.offsets_robot = {s: XRT_TO_ROBOT @ d for s, d in self.offsets_xr.items()}

    def describe(self) -> str:
        if self.error:
            return f"OFF ({self.error})"
        if not self.enabled:
            return "off"
        cm = ", ".join(f"{s} {np.linalg.norm(d) * 100:.1f} cm" for s, d in self.offsets_xr.items())
        return f"on (hand point = your wrist, grip -> wrist {cm}; {self.path})"

    def to_wrist(self, vr_3pt_pose: np.ndarray) -> np.ndarray:
        """Robot-axes 3-point sample (rows L, R, head; [x,y,z,qw,qx,qy,qz]): grips -> wrists."""
        out = np.array(vr_3pt_pose, copy=True)
        for row, side in enumerate(SIDES):
            rot = sRot.from_quat(out[row, 3:].astype(np.float64), scalar_first=True)
            out[row, :3] = out[row, :3] + rot.apply(self.offsets_robot[side])
        return out

    @staticmethod
    def palm_from_wrist(side: str, wrist_pos: np.ndarray, hand_rot: sRot) -> np.ndarray:
        """Palm key point of a robot wrist at wrist_pos with orientation hand_rot."""
        return np.asarray(wrist_pos, dtype=np.float64) + hand_rot.apply(PALM_OFFSETS[side])
