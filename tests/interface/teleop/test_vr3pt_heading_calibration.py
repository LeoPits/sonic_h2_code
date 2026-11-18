import unittest

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from interface.teleop.h2_vr3pt_kinematics import G1_FEEDBACK_DEFAULT_ANGLES
from interface.teleop.pico import ThreePointPose


def _pose(pos, rot):
    return np.asarray([*pos, *rot.as_quat(scalar_first=True)], dtype=np.float64)


class VR3PtHeadingCalibrationTest(unittest.TestCase):
    """VR3PT_CALIB=heading: operator motions map 1:1 in space, whatever the calibration posture."""

    def setUp(self):
        self.p = ThreePointPose(robot_profile="h2-native", calib_mode="heading")
        self.p.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
        # Head turned 20 deg and looking down 35 deg; controllers held at odd angles.
        self.head = sRot.from_euler("ZYX", [20, 35, 5], degrees=True)
        self.lc = sRot.from_euler("xyz", [70, -40, 15], degrees=True)
        self.rc = sRot.from_euler("xyz", [-60, 30, 160], degrees=True)
        self.lpos, self.rpos = np.array([0.3, 0.2, 1.0]), np.array([0.3, -0.2, 1.0])
        self.cal = self.p.process_vr_pose(self._raw(self.lpos, self.lc, self.rpos, self.rc))
        self.yaw = sRot.from_euler("z", 20, degrees=True)

    def _raw(self, lp, lr, rp, rr):
        return np.stack([_pose(lp, lr), _pose(rp, rr), _pose([0, 0, 1.6], self.head)]).astype(np.float32)

    def test_head_pitch_does_not_tilt_hand_translation(self):
        step = self.yaw.apply([0.1, 0.0, 0.0])  # 10 cm "forward" for the operator
        out = self.p.process_vr_pose(self._raw(self.lpos + step, self.lc, self.rpos, self.rc))
        np.testing.assert_allclose(out[0, :3] - self.cal[0, :3], [0.1, 0, 0], atol=1e-5)
        np.testing.assert_allclose(out[1, :3], self.cal[1, :3], atol=1e-5)

    def test_hand_rotation_in_space_is_robot_hand_rotation(self):
        for axis in ("x", "y", "z"):
            d_op = sRot.from_euler(axis, 30, degrees=True)  # in the operator heading frame
            d_world = self.yaw * d_op * self.yaw.inv()
            out = self.p.process_vr_pose(
                self._raw(self.lpos, d_world * self.lc, self.rpos, d_world * self.rc))
            for i in (0, 1):
                delta = (sRot.from_quat(out[i, 3:], scalar_first=True)
                         * sRot.from_quat(self.cal[i, 3:], scalar_first=True).inv())
                self.assertLess((delta * d_op.inv()).magnitude(), 1e-4, f"{axis} hand {i}")


class VR3PtHeadingNeckTest(unittest.TestCase):
    """heading: calibrating while looking down must not leave the robot neck/torso tilted."""

    def test_neck_upright_after_calibrating_looking_down(self):
        for profile in ("g1", "h2-native"):
            p = ThreePointPose(robot_profile=profile, calib_mode="heading")
            p.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
            head = sRot.from_euler("ZYX", [20, 25, 5], degrees=True)
            hands = [_pose([0.3, 0.2, 1.0], sRot.identity()), _pose([0.3, -0.2, 1.0], sRot.identity())]
            raw = lambda r: np.stack([*hands, _pose([0, 0, 1.6], r)]).astype(np.float32)
            cal = sRot.from_quat(p.process_vr_pose(raw(head))[2, 3:], scalar_first=True)
            if profile == "g1":
                self.assertLess(cal.magnitude(), 1e-4, "g1 neck not upright at calibration")
            # Nodding 10 deg further down (operator heading frame) pitches the neck by 10 deg.
            yaw = sRot.from_euler("z", 20, degrees=True)
            nod = sRot.from_euler("y", 10, degrees=True)
            out = sRot.from_quat(
                p.process_vr_pose(raw(yaw * nod * yaw.inv() * head))[2, 3:], scalar_first=True)
            self.assertAlmostEqual((out * cal.inv()).magnitude(), np.deg2rad(10), places=4, msg=profile)
            if profile == "g1":
                self.assertLess((out * nod.inv()).magnitude(), 1e-4)


if __name__ == "__main__":
    unittest.main()
