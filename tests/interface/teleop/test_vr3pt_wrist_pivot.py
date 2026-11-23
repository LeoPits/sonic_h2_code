import json
import os
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from interface.teleop.h2_vr3pt_kinematics import G1_FEEDBACK_DEFAULT_ANGLES
from interface.teleop.pico import ThreePointPose
from interface.teleop.visualization import G1_KEY_FRAME_OFFSETS
from interface.teleop.wrist_pivot import (
    PALM_OFFSETS,
    XRT_TO_ROBOT,
    WristPivot,
    solve_pivot,
)

# Grip centre -> anatomical wrist, controller (XR) frame: roughly 8 cm, mostly along the handle.
OFFSETS_XR = {"left": np.array([0.01, -0.07, 0.04]), "right": np.array([-0.01, -0.07, 0.04])}


def _pose(pos, rot):
    return np.asarray([*pos, *rot.as_quat(scalar_first=True)], dtype=np.float64)


def _make(pivot: bool) -> ThreePointPose:
    p = ThreePointPose(robot_profile="g1", calib_mode="heading")
    p.reach_clamp.enabled = False
    p.wrist_pivot = WristPivot(enabled=pivot, offsets_xr=OFFSETS_XR if pivot else None)
    p.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
    return p


class WristPivotTargetTest(unittest.TestCase):
    """With the pivot, turning the controller about the operator's wrist = robot wrist turning in place."""

    def setUp(self):
        self.head = _pose([0, 0, 1.6], sRot.from_euler("ZYX", [15, 20, 0], degrees=True))
        self.rot = {"left": sRot.from_euler("xyz", [70, -40, 15], degrees=True),
                    "right": sRot.from_euler("xyz", [-60, 30, 160], degrees=True)}
        # Operator wrist centres (robot axes); the grip sits at wrist - R * d.
        self.wrist = {"left": np.array([0.3, 0.2, 1.0]), "right": np.array([0.3, -0.2, 1.0])}
        self.d = {s: XRT_TO_ROBOT @ OFFSETS_XR[s] for s in OFFSETS_XR}

    def _raw(self, rots):
        rows = [_pose(self.wrist[s] - rots[s].apply(self.d[s]), rots[s]) for s in ("left", "right")]
        return np.stack([*rows, self.head]).astype(np.float32)

    def test_calibration_instant_unchanged(self):
        with_pivot = _make(True).process_vr_pose(self._raw(self.rot))
        without = _make(False).process_vr_pose(self._raw(self.rot))
        np.testing.assert_allclose(with_pivot, without, atol=1e-5)

    def test_wrist_turn_keeps_robot_wrist_still(self):
        p = _make(True)
        cal = p.process_vr_pose(self._raw(self.rot))
        palm_moves = []
        for axis in ("x", "y", "z"):
            turn = sRot.from_euler(axis, 35, degrees=True)
            out = p.process_vr_pose(self._raw({s: turn * r for s, r in self.rot.items()}))
            for row, side in enumerate(("left", "right")):
                r_cal = sRot.from_quat(cal[row, 3:].astype(np.float64), scalar_first=True)
                r_out = sRot.from_quat(out[row, 3:].astype(np.float64), scalar_first=True)
                wrist_cal = cal[row, :3] - r_cal.apply(PALM_OFFSETS[side])
                wrist_out = out[row, :3] - r_out.apply(PALM_OFFSETS[side])
                np.testing.assert_allclose(wrist_out, wrist_cal, atol=1e-4, err_msg=f"{axis} {side}")
                palm_moves.append(np.linalg.norm(out[row, :3] - cal[row, :3]))
        # The palm target swings on the 18 cm robot lever (less about the forearm axis).
        self.assertGreater(max(palm_moves), 0.09)

    def test_without_pivot_grip_lever_moves_the_wrist(self):
        p = _make(False)
        cal = p.process_vr_pose(self._raw(self.rot))
        turn = sRot.from_euler("y", 35, degrees=True)
        out = p.process_vr_pose(self._raw({s: turn * r for s, r in self.rot.items()}))
        r_cal = sRot.from_quat(cal[0, 3:].astype(np.float64), scalar_first=True)
        r_out = sRot.from_quat(out[0, 3:].astype(np.float64), scalar_first=True)
        moved = (out[0, :3] - r_out.apply(PALM_OFFSETS["left"])) - (
            cal[0, :3] - r_cal.apply(PALM_OFFSETS["left"]))
        self.assertGreater(np.linalg.norm(moved), 0.03)

    def test_translation_is_unchanged(self):
        p, q = _make(True), _make(False)
        p.process_vr_pose(self._raw(self.rot))
        q.process_vr_pose(self._raw(self.rot))
        self.wrist["left"] = self.wrist["left"] + np.array([0.1, 0.0, 0.05])
        np.testing.assert_allclose(p.process_vr_pose(self._raw(self.rot)),
                                   q.process_vr_pose(self._raw(self.rot)), atol=1e-5)


class WristPivotSolveTest(unittest.TestCase):
    def test_recovers_offset_with_noise(self):
        rng = np.random.default_rng(0)
        d, c = np.array([0.01, -0.07, 0.04]), np.array([0.2, 1.1, -0.3])
        rots = sRot.from_rotvec(rng.normal(scale=0.5, size=(400, 3)))
        pos = c - rots.apply(d) + rng.normal(scale=0.003, size=(400, 3))
        res = solve_pivot(pos, rots.as_quat())
        np.testing.assert_allclose(res["offset"], d, atol=0.005)
        np.testing.assert_allclose(res["centre"], c, atol=0.005)
        self.assertLess(res["residual_rms"], 0.01)
        self.assertGreater(res["spread_deg"], 30)


class WristPivotConfigTest(unittest.TestCase):
    def test_palm_offsets_match_key_frames(self):
        for side in ("left", "right"):
            np.testing.assert_array_equal(PALM_OFFSETS[side], G1_KEY_FRAME_OFFSETS[f"{side}_wrist"])

    def test_missing_file_disables(self):
        w = WristPivot(enabled=True, path="/nonexistent/quest_wrist_pivot.json")
        self.assertFalse(w.enabled)
        self.assertIn("quest-pivot-record", w.describe())

    def test_reads_file_and_rejects_implausible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pivot.json")
            with open(path, "w") as f:
                json.dump({s: {"offset_xr": OFFSETS_XR[s].tolist()} for s in OFFSETS_XR}, f)
            self.assertTrue(WristPivot(enabled=True, path=path).enabled)
            with open(path, "w") as f:
                json.dump({s: {"offset_xr": [0.5, 0, 0]} for s in OFFSETS_XR}, f)
            self.assertFalse(WristPivot(enabled=True, path=path).enabled)

    def test_env_default_off(self):
        os.environ.pop("QUEST_WRIST_PIVOT", None)
        self.assertFalse(WristPivot().enabled)


if __name__ == "__main__":
    unittest.main()
