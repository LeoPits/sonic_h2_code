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

