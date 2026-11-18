import numpy as np
import pytest

from interface.teleop.hand_trigger_control import (
    LEFT_CLOSED_REFERENCE,
    RIGHT_CLOSED_REFERENCE,
    analog_closure,
    hand_control_mode,
    split_hand_target,
)


def test_mode_defaults_to_legacy_and_rejects_unknown(monkeypatch):
    monkeypatch.delenv("QUEST_HAND_CONTROL", raising=False)
    assert hand_control_mode() == "legacy"
    monkeypatch.setenv("QUEST_HAND_CONTROL", "split")
    assert hand_control_mode() == "split"
    with pytest.raises(ValueError):
        hand_control_mode("proportional")


def test_analog_closure_dead_zones_and_proportional_middle():
    assert analog_closure(0.0) == 0.0
    assert analog_closure(0.04) == 0.0          # resting finger / trigger noise
    assert analog_closure(0.5) == pytest.approx(0.5)
    assert analog_closure(0.96) == 1.0          # no need to squeeze to the end
    assert analog_closure(float("nan")) == 0.0


@pytest.mark.parametrize("hand,reference", [("left", LEFT_CLOSED_REFERENCE),
                                            ("right", RIGHT_CLOSED_REFERENCE)])
def test_both_pressed_equals_legacy_closed_target(hand, reference):
    # Legacy trigger path (G1 gripper IK, "middle" gesture) closes to exactly this pose,
    # the reference used by the runtime's Inspire mapping.
    target = split_hand_target(hand, 1.0, 1.0)
    assert target.shape == (1, 7) and target.dtype == np.float32
    np.testing.assert_allclose(target[0], reference, atol=1e-6)


def test_trigger_closes_fingers_and_grip_closes_thumb():
    fingers_only = split_hand_target("right", 1.0, 0.0)[0]
    np.testing.assert_allclose(fingers_only[:3], 0.0)
    np.testing.assert_allclose(fingers_only[3:], RIGHT_CLOSED_REFERENCE[3:], atol=1e-6)

    thumb_only = split_hand_target("left", 0.0, 1.0)[0]
    np.testing.assert_allclose(thumb_only[:3], LEFT_CLOSED_REFERENCE[:3], atol=1e-6)
    np.testing.assert_allclose(thumb_only[3:], 0.0)

    half = split_hand_target("left", 0.5, 0.0)[0]
    np.testing.assert_allclose(half[3:], 0.5 * LEFT_CLOSED_REFERENCE[3:], atol=1e-6)


def test_legacy_ik_closed_pose_matches_reference():
    from interface.teleop.ik.gripper import G1GripperInverseKinematicsSolver

    for side, reference in (("left", LEFT_CLOSED_REFERENCE), ("right", RIGHT_CLOSED_REFERENCE)):
        fingertips = np.zeros([25, 4, 4])
        fingertips[4, 0, 3] = 1.0       # thumb, as pico.generate_finger_data
        fingertips[14, 0, 3] = 1.0      # middle: trigger pressed
        q = G1GripperInverseKinematicsSolver(side)({"position": fingertips})
        np.testing.assert_allclose(np.asarray(q).reshape(-1), reference, atol=1e-9)
