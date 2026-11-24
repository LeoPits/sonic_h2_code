import numpy as np

from interface.teleop.bridge import UPPER, held_upper_reference, unpack
from interface.teleop.transport.packets import build_planner_message


def _lower():
    rng = np.random.default_rng(0)
    return {"joint_pos": rng.normal(size=(10, 29)), "joint_vel": rng.normal(size=(10, 29)),
            "root_quat": np.tile([1.0, 0, 0, 0], (10, 1))}


def test_blend_zero_holds_upper_body_like_frozen_mode():
    lower, upper = _lower(), np.linspace(-0.5, 0.5, len(UPPER))
    ref = held_upper_reference(lower, upper, 0.0)
    q, dq = np.asarray(ref["joint_pos"]), np.asarray(ref["joint_vel"])
    assert np.allclose(q[:, UPPER], upper)
    assert np.allclose(dq[:, UPPER], 0.0)
    legs = np.setdiff1d(np.arange(29), UPPER)
    assert np.allclose(q[:, legs], lower["joint_pos"][:, legs])


def test_blend_ramps_linearly_to_planner_pose():
    lower, upper = _lower(), np.zeros(len(UPPER))
    half = np.asarray(held_upper_reference(lower, upper, 0.5)["joint_pos"])
    assert np.allclose(half[:, UPPER], 0.5 * lower["joint_pos"][:, UPPER])
    full = held_upper_reference(lower, upper, 1.0)
    assert np.allclose(full["joint_pos"], lower["joint_pos"])
    assert np.allclose(full["joint_vel"], lower["joint_vel"])
    beyond = held_upper_reference(lower, upper, 3.0)  # clamped
    assert np.allclose(beyond["joint_pos"], lower["joint_pos"])


def test_planner_packet_carries_blend():
    message = build_planner_message(1, [0, 0, 0], [1, 0, 0], upper_body_position=[0.1] * 17,
                                    upper_body_blend=0.25)
    topic, data = unpack(message)
    assert topic == "planner"
    assert np.isclose(data["upper_body_blend"][0], 0.25)
    assert data["upper_body_position"].shape == (17,)
    _, plain = unpack(build_planner_message(1, [0, 0, 0], [1, 0, 0]))
    assert "upper_body_blend" not in plain


def test_ik_arms_velocity_extrapolates_consistently():
    """QUEST_ARMS=ik: frame 0 = the IK angles; later frames continue with a decaying velocity."""
    from interface.teleop.bridge import FRAME_DT, UPPER_TAU
    lower = _lower()
    upper = np.linspace(-0.5, 0.5, len(UPPER))
    velocity = np.linspace(-2.0, 2.0, len(UPPER))
    ref = held_upper_reference(lower, upper, 0.0, velocity)
    q, dq = np.asarray(ref["joint_pos"]), np.asarray(ref["joint_vel"])
    assert np.allclose(q[0, UPPER], upper)
    assert np.allclose(dq[0, UPPER], velocity)
    # bounded: never further than v * tau from the current angles
    assert np.all(np.abs(q[:, UPPER] - upper) <= np.abs(velocity) * UPPER_TAU + 1e-12)
    # consistent: the position change between frames matches the mean velocity
    mid = 0.5 * (dq[1:, UPPER] + dq[:-1, UPPER])
    assert np.all(np.abs(np.diff(q[:, UPPER], axis=0) - mid * FRAME_DT) <= 0.03)
    legs = np.setdiff1d(np.arange(29), UPPER)
    assert np.allclose(q[:, legs], lower["joint_pos"][:, legs])
    assert np.allclose(dq[:, legs], lower["joint_vel"][:, legs])


def test_ik_arms_packet_has_velocity_and_no_vr_points():
    message = build_planner_message(1, [0, 0, 0], [1, 0, 0], upper_body_position=[0.1] * 17,
                                    upper_body_velocity=[0.2] * 17, upper_body_blend=0.0)
    _, data = unpack(message)
    assert data["upper_body_velocity"].shape == (17,)
    assert "vr_position" not in data
