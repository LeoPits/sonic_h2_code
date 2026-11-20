import unittest

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from interface.teleop.h2_vr3pt_kinematics import G1_FEEDBACK_DEFAULT_ANGLES
from interface.teleop.pico import ThreePointPose
from interface.teleop.vr3pt_shaping import G1_SHOULDERS, NeckShaper, ReachClamp


def _pose(pos, rot):
    return np.asarray([*pos, *rot.as_quat(scalar_first=True)], dtype=np.float64)


class NeckShaperTest(unittest.TestCase):
    """QUEST_NECK: looking at the object from behind must not bend or twist the robot torso."""

    look = sRot.from_euler("ZYX", [60, 40, 10], degrees=True)  # turned 60, down 40, tilted 10

    def test_follow_is_unchanged(self):
        out = NeckShaper("follow")(self.look)
        self.assertLess((out * self.look.inv()).magnitude(), 1e-9)

    def test_fixed_is_upright(self):
        self.assertLess(NeckShaper("fixed")(self.look).magnitude(), 1e-9)

    def test_pitch_keeps_only_a_scaled_forward_bend(self):
        shaper = NeckShaper("pitch", pitch_gain=0.5, pitch_deadband_deg=15)
        pitch = self.look.as_euler("ZYX", degrees=True)[1]
        out = shaper(self.look)
        yaw, bend, roll = out.as_euler("ZYX", degrees=True)
        self.assertAlmostEqual(yaw, 0.0, places=6)
        self.assertAlmostEqual(roll, 0.0, places=6)
        self.assertAlmostEqual(bend, 0.5 * (pitch - 15), places=6)

    def test_pitch_deadband_and_no_backward_bend(self):
        shaper = NeckShaper("pitch", pitch_gain=0.5, pitch_deadband_deg=15)
        for deg in (10, -30):  # small nod; looking up
            self.assertLess(shaper(sRot.from_euler("y", deg, degrees=True)).magnitude(), 1e-9)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            NeckShaper("sideways")


class ReachClampTest(unittest.TestCase):
    def test_inside_is_unchanged_outside_is_projected(self):
        clamp = ReachClamp(enabled=True, radius=0.5)
        inside = G1_SHOULDERS["left"] + np.array([0.3, 0.0, -0.2])
        np.testing.assert_allclose(clamp("left", inside), inside)
        self.assertEqual(clamp.last_excess["left"], 0.0)
        far = G1_SHOULDERS["right"] + np.array([0.6, 0.0, -0.8])  # 1.0 m away
        out = clamp("right", far)
        self.assertAlmostEqual(np.linalg.norm(out - G1_SHOULDERS["right"]), 0.5, places=6)
        np.testing.assert_allclose((out - G1_SHOULDERS["right"]) / 0.5, [0.6, 0.0, -0.8], atol=1e-9)
        self.assertAlmostEqual(clamp.last_excess["right"], 0.5, places=6)

    def test_disabled_passes_through(self):
        far = np.array([2.0, 0.0, 0.0])
        np.testing.assert_allclose(ReachClamp(enabled=False)("left", far), far)


class ThreePointNeckModesTest(unittest.TestCase):
    """End to end through ThreePointPose with the g1 profile used on the robot."""

    def _run(self, mode, clamp=False):
        p = ThreePointPose(robot_profile="g1", calib_mode="heading")
        p.neck_shaper = NeckShaper(mode, pitch_gain=0.5, pitch_deadband_deg=15)
        p.reach_clamp = ReachClamp(enabled=clamp, radius=0.52)
        p.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
        hands = [_pose([0.3, 0.2, 1.0], sRot.identity()), _pose([0.3, -0.2, 1.0], sRot.identity())]
        raw = lambda r, h=hands: np.stack([*h, _pose([0, 0, 1.6], r)]).astype(np.float32)
        head = sRot.from_euler("ZYX", [5, 10, 0], degrees=True)
        cal = p.process_vr_pose(raw(head))
        # Operator turns 50 deg toward the object and looks 40 deg further down.
        look = sRot.from_euler("ZYX", [55, 50, 0], degrees=True)
        return p, cal, p.process_vr_pose(raw(look)), raw, hands

    def test_fixed_neck_stays_at_calibration(self):
        _, cal, out, _, _ = self._run("fixed")
        np.testing.assert_allclose(out[2], cal[2], atol=1e-5)

    def test_follow_neck_moves(self):
        _, cal, out, _, _ = self._run("follow")
        self.assertGreater(np.linalg.norm(out[2, :3] - cal[2, :3]), 0.2)

    def test_pitch_neck_bends_forward_without_twist(self):
        _, cal, out, _, _ = self._run("pitch")
        self.assertGreater(out[2, 0] - cal[2, 0], 0.05)        # forward
        self.assertAlmostEqual(float(out[2, 1]), float(cal[2, 1]), places=5)  # no sideways

    def test_clamp_limits_an_overreach(self):
        p, cal, _, raw, hands = self._run("fixed", clamp=True)
        reach = [hands[0].copy(), hands[1].copy()]
        reach[1][0] += 0.6  # right hand 60 cm further forward than at calibration
        out = p.process_vr_pose(raw(sRot.from_euler("ZYX", [5, 10, 0], degrees=True), reach))
        self.assertLessEqual(np.linalg.norm(out[1, :3] - G1_SHOULDERS["right"]), 0.52 + 1e-5)
        self.assertGreater(p.reach_clamp.last_excess["right"], 0.0)
        np.testing.assert_allclose(out[0, :3], cal[0, :3], atol=1e-5)


class HandScaleTest(unittest.TestCase):
    def test_scale_shrinks_motion_but_not_the_calibration_point(self):
        p = ThreePointPose(robot_profile="g1", calib_mode="heading")
        p.hand_scale = 0.75
        p.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
        head = sRot.from_euler("ZYX", [0, 10, 0], degrees=True)
        hands = [_pose([0.3, 0.2, 1.0], sRot.identity()), _pose([0.3, -0.2, 1.0], sRot.identity())]
        raw = lambda h: np.stack([*h, _pose([0, 0, 1.6], head)]).astype(np.float32)
        cal = p.process_vr_pose(raw(hands))
        ref = ThreePointPose(robot_profile="g1", calib_mode="heading")
        ref.reset_with_measured_q(G1_FEEDBACK_DEFAULT_ANGLES)
        np.testing.assert_allclose(cal[:2, :3], ref.process_vr_pose(raw(hands))[:2, :3], atol=1e-5)
        moved = [hands[0].copy(), hands[1]]
        moved[0][0] += 0.2  # 20 cm forward
        out = p.process_vr_pose(raw(moved))
        np.testing.assert_allclose(out[0, :3] - cal[0, :3], [0.15, 0, 0], atol=1e-5)


def test_default_radius_keeps_resting_arms_inside():
    # The robot's resting wrists (G1 FK of the default pose) must not be clamped.
    clamp = ReachClamp(enabled=True)
    rest = np.array([0.138, 0.159, -0.247])  # measured at a VR_3PT entry in sim, 2026-11-20
    np.testing.assert_allclose(clamp("left", rest), rest)


if __name__ == "__main__":
    unittest.main()
