import unittest

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from interface.teleop.arm_ik import (
    ARM_NAMES,
    SIDES,
    UPPER_NAMES,
    ArmIK,
    SkeletonUpperBody,
    upper_from_feedback,
)
from interface.teleop.h2_vr3pt_kinematics import G1_FEEDBACK_DEFAULT_ANGLES

DT = 0.02


def _pose_target(ik: ArmIK, side: str, q: np.ndarray):
    palm, rot = ik.palm_pose(side, q)
    return palm, sRot.from_matrix(rot).as_quat(scalar_first=True)


class ArmIKTest(unittest.TestCase):
    ROBOT = "g1"

    @classmethod
    def setUpClass(cls):
        cls.ik = ArmIK(cls.ROBOT)

    def setUp(self):
        self.ik.reset()

    def _reachable_q(self, deltas):
        q = self.ik.neutral.copy()
        for side in SIDES:
            q[self.ik.arm_idx[side]] += deltas
        return np.clip(q, self.ik.lower, self.ik.upper)

    def test_upper_names_match_bridge_order(self):
        self.assertEqual(UPPER_NAMES[:5], ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
                                           "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"))
        self.assertEqual(UPPER_NAMES[-2:], ("left_wrist_yaw_joint", "right_wrist_yaw_joint"))

    def test_feedback_default_is_default_pose(self):
        upper = upper_from_feedback(G1_FEEDBACK_DEFAULT_ANGLES, self.ROBOT)
        np.testing.assert_allclose(upper, self.ik.neutral[self.ik.upper_idx], atol=1e-9)

    def test_no_jump_at_the_measured_pose(self):
        """Warm start at the measured pose with targets = its FK: the output stays there."""
        q = self._reachable_q(np.array([-0.4, 0.2, 0.3, 0.5, 0.2, 0.1, -0.2]))
        upper = q[self.ik.upper_idx]
        targets = {s: _pose_target(self.ik, s, q) for s in SIDES}
        self.ik.reset(upper)
        out, vel = self.ik.solve(targets, DT)
        self.assertLess(np.abs(out - upper).max(), 0.01)  # only the slow swivel drift
        self.assertLess(np.abs(vel).max(), 0.5)
        for side in SIDES:
            self.assertLess(self.ik.residual[side][0], 0.002)

    def test_reaches_a_reachable_target(self):
        q = self._reachable_q(np.array([-0.7, 0.3, 0.4, 0.6, 0.3, 0.2, -0.3]))
        targets = {s: _pose_target(self.ik, s, q) for s in SIDES}
        for _ in range(150):  # 3 s at 50 Hz, speed limited
            self.ik.solve(targets, DT)
        for side in SIDES:
            pos_err, rot_err = self.ik.residual[side]
            self.assertLess(pos_err, 0.005, side)
            self.assertLess(rot_err, 2.0, side)

    def test_out_of_reach_stays_finite_and_in_limits(self):
        targets = {"left": (np.array([1.5, 0.5, 0.3]), np.array([1, 0, 0, 0.0])),
                   "right": (np.array([-0.2, -0.1, -0.9]), np.array([0, 1, 0, 0.0]))}
        for _ in range(100):
            out, vel = self.ik.solve(targets, DT)
        self.assertTrue(np.isfinite(out).all() and np.isfinite(vel).all())
        q = self.ik.q
        self.assertTrue((q >= self.ik.lower - 1e-9).all() and (q <= self.ik.upper + 1e-9).all())

    def test_elbow_never_hyperextends(self):
        """A target beyond reach straightens the arm, but not past straight."""
        targets = {"left": (np.array([0.2, 1.2, 0.4]), None), "right": (np.array([0.2, -1.2, 0.4]), None)}
        targets = {s: (p, np.array([1.0, 0, 0, 0])) for s, (p, _) in targets.items()}
        for _ in range(200):
            self.ik.solve(targets, DT)
        for side in SIDES:
            elbow = self.ik.q[self.ik.model.dof_index(f"{side}_elbow_joint")]
            self.assertLessEqual(elbow, self.ik.elbow_max[side] + 1e-9)
            self.assertGreater(elbow, self.ik.elbow_max[side] - np.radians(30))  # nearly straight

    def test_speed_limit(self):
        q = self._reachable_q(np.array([-1.2, 0.6, 0.6, 1.0, 0.0, 0.0, 0.0]))
        targets = {s: _pose_target(self.ik, s, q) for s in SIDES}
        before = self.ik.q.copy()
        self.ik.solve(targets, DT)
        arm = np.concatenate([self.ik.arm_idx[s] for s in SIDES])
        self.assertLessEqual(np.abs(self.ik.q[arm] - before[arm]).max(), self.ik.max_joint_speed * DT + 1e-9)

    def test_elbow_hint_swivels_the_elbow_keeping_the_hand(self):
        """The hint turns the elbow about the shoulder->wrist line; the hand pose stays.

        The swivel range left by the wrist limits is small (H2 wrist pitch +-33 deg), so the test
        asks for a clear move toward the hint, not for reaching it.
        """
        q = self._reachable_q(np.array([-0.3, 0.5, 0.3, 0.3, 0.0, 0.0, 0.0]))
        side = "left"
        targets = {side: _pose_target(self.ik, side, q)}
        self.ik.reset(q[self.ik.upper_idx])
        model = self.ik.model
        hint = np.array([0.0, 0.8, -0.6])  # elbow out to the side (+Y for the left arm) and down

        def swivel_error_deg():
            model.cache_forward_kinematics(self.ik.q, auto_clip=False)
            shoulder = model.frame_placement(f"{side}_shoulder_pitch_link").translation
            elbow = model.frame_placement(f"{side}_elbow_link").translation
            wrist = model.frame_placement(f"{side}_wrist_yaw_link").translation
            axis = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
            a = (elbow - shoulder) - ((elbow - shoulder) @ axis) * axis
            b = hint - (hint @ axis) * axis
            return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))

        start = swivel_error_deg()
        for _ in range(200):
            self.ik.solve(targets, DT, elbow_hints={side: hint})
        self.assertLess(swivel_error_deg(), 0.6 * start)
        pos_err, rot_err = self.ik.residual[side]
        self.assertLess(pos_err, 0.005)
        self.assertLess(rot_err, 2.0)

    def test_waist_is_rate_limited_and_used(self):
        q = self._reachable_q(np.zeros(7))
        targets = {s: _pose_target(self.ik, s, q) for s in SIDES}
        waist = np.array([0.3, 0.0, 0.2])
        out, _ = self.ik.solve(targets, DT, waist=waist)
        self.assertLessEqual(np.abs(out[:3]).max(), self.ik.max_waist_speed * DT + 1e-9)
        for _ in range(100):
            out, _ = self.ik.solve(targets, DT, waist=waist)
        np.testing.assert_allclose(out[:3], waist, atol=1e-6)
        # Hands stay on target in the pelvis frame although the torso turned
        for side in SIDES:
            self.assertLess(self.ik.residual[side][0], 0.01)


class ArmIKH2Test(ArmIKTest):
    """The same IK on the H2 model (robot="h2")."""
    ROBOT = "h2"


def _body(pelvis_rot=None, spine_rot=None, l_elbow=(0.0, 1.2, -0.25), r_elbow=(0.0, 1.2, 0.25)):
    """24x7 skeleton in the XR frame (OpenXR: X right, Y up, Z back), quats xyzw."""
    body = np.zeros((24, 7))
    body[:, 6] = 1.0
    body[16, :3] = (-0.18, 1.45, 0.0)  # left shoulder: XR -X = robot +Y (left)
    body[17, :3] = (0.18, 1.45, 0.0)
    body[18, :3] = (-0.2, 1.2, -0.05)
    body[19, :3] = (0.2, 1.2, -0.05)
    if pelvis_rot is not None:
        body[0, 3:] = pelvis_rot.as_quat()
    if spine_rot is not None:
        body[9, 3:] = spine_rot.as_quat()
    return body


class SkeletonUpperBodyTest(unittest.TestCase):
    def test_elbow_hints_in_robot_axes(self):
        skel = SkeletonUpperBody()
        hints, waist = skel.update(_body(), None)
        self.assertIsNone(waist)
        # Elbows below the shoulders and slightly forward (XR -Z = robot +X)
        for side in SIDES:
            self.assertLess(hints[side][2], -0.9)
            self.assertGreater(hints[side][0], 0.0)

    def test_stale_skeleton_gives_no_hints(self):
        skel = SkeletonUpperBody()
        body = _body()
        for _ in range(SkeletonUpperBody.STALE_TICKS + 1):
            hints, _ = skel.update(body, None)
        self.assertEqual(hints, {})

    def test_waist_pitch_from_spine_bend(self):
        skel = SkeletonUpperBody(waist_mode="skel")
        axes = sRot.from_euler("xyz", [30, -50, 80], degrees=True)  # arbitrary Meta joint axes
        skel.update(_body(spine_rot=axes), None)
        # Operator bends forward 20 deg: about robot +Y = XR -X
        bend_xr = sRot.from_rotvec(np.radians(20) * np.array([-1.0, 0.0, 0.0]))
        body = _body(spine_rot=bend_xr * axes)
        body[18, 0] += 1e-4  # not stale
        _, waist = skel.update(body, None)
        self.assertAlmostEqual(np.degrees(waist[2]), 15.0, delta=0.5)  # 20 - 5 deadband
        self.assertLess(np.abs(np.degrees(waist[:2])).max(), 0.5)


if __name__ == "__main__":
    unittest.main()


class PlannerStreamerIKTest(unittest.TestCase):
    """PlannerStreamer._ik_arms with the real ThreePointPose (h2-native) and no sockets."""

    def test_entry_at_measured_pose_sends_the_measured_arms(self):
        from interface.teleop.pico import PlannerStreamer, ThreePointPose, _process_xrt_3pt_pose

        tp = ThreePointPose(robot_profile="g1", calib_mode="heading")
        tp.reach_clamp.enabled = False
        s = object.__new__(PlannerStreamer)
        s.three_point, s.dt = tp, 0.02
        s.arm_ik, s.skeleton_upper = ArmIK("g1"), SkeletonUpperBody()
        s.last_ik_time, s.last_ik_report = None, 0.0
        measured = G1_FEEDBACK_DEFAULT_ANGLES
        tp.reset_with_measured_q(measured)
        s.arm_ik.reset(upper_from_feedback(measured, "g1"))
        head = [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]
        left = [-0.2, 1.0, -0.3, 0.0, 0.0, 0.0, 1.0]
        right = [0.2, 1.0, -0.3, 0.0, 0.0, 0.0, 1.0]
        pose = tp.process_vr_pose(_process_xrt_3pt_pose(left, right, head))
        upper, velocity = s._ik_arms(pose[:, :3].flatten().tolist(), pose[:, 3:].flatten().tolist(), None)
        self.assertEqual(len(upper), 17)
        np.testing.assert_allclose(upper, upper_from_feedback(measured, "g1"), atol=0.01)
        self.assertLess(np.abs(velocity).max(), 0.5)


class DiagIKRowsTest(unittest.TestCase):
    def test_ik_rows_at_rest_are_zero(self):
        from interface.teleop.h2_vr3pt_kinematics import H2_NATIVE_DEFAULT_ANGLES_POLICY
        from interface.teleop.teleop_diag import Kinematics

        kin = Kinematics()
        # Runtime state: H2 DDS joints at the default pose (policy order -> DDS, head 0)
        policy_to_dds = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 5, 11,
                                  16, 23, 4, 10, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
        dds = np.zeros(31)
        dds[policy_to_dds] = H2_NATIVE_DEFAULT_ANGLES_POLICY
        (g1_l, g1_r), _, _, g1_rot, _ = kin.wrists_and_feet(dds)
        ik = ArmIK("g1")
        target = []
        for side in SIDES:
            palm, rot = ik.palm_pose(side)
            target += list(palm) + list(sRot.from_matrix(rot).as_quat(scalar_first=True))
        row = kin.ik_rows(ik.upper_angles(), (g1_l, g1_r), g1_rot, target)
        for key in ("err_l", "err_r", "ikres_l", "cmd_r", "qerr_l", "qerr_w", "oerr_r"):
            self.assertLess(row[key], 0.2, key)
