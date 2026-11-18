from types import SimpleNamespace as NS

import numpy as np
import pytest

from interface.teleop.xr.isaac_xrt import IsaacXRoboToolkit, body_data_to_24x7


def _pose(p, q=(0.0, 0.0, 0.0, 1.0), valid=True):
    return NS(is_valid=valid, pose=NS(position=NS(x=p[0], y=p[1], z=p[2]),
                                      orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))


def _body(valid_indices=range(24)):
    joints = {i: _pose((i, i + 0.5, -i), (0.0, 0.0, 0.0, 1.0)) for i in valid_indices}
    return NS(joints=NS(joints=lambda i: joints.get(i, _pose((0, 0, 0), valid=False))))


def _controller(primary=0.0, secondary=0.0, trigger=0.0, stick=(0.0, 0.0), click=0.0, pos=(1, 2, 3)):
    inputs = NS(trigger_value=trigger, squeeze_value=0.25, thumbstick_x=stick[0],
                thumbstick_y=stick[1], thumbstick_click=click, primary_click=primary,
                secondary_click=secondary)
    return NS(inputs=inputs, aim_pose=_pose((9, 9, 9)), grip_pose=_pose(pos))


class FakeClock:
    def __init__(self):
        self.t = 1_000_000_000

    def __call__(self):
        return self.t


class FakeClient:
    def close(self):
        pass


def _xrt(clock=None):
    return IsaacXRoboToolkit(client=FakeClient(), clock_ns=clock or FakeClock())


def test_body_schema_a_shape_order_and_xyzw():
    poses = body_data_to_24x7(_body())
    assert poses.shape == (24, 7)
    np.testing.assert_allclose(poses[5], [5, 5.5, -5, 0, 0, 0, 1])


def test_body_schema_b_arrays():
    data = {"joint_positions": np.arange(72.0).reshape(24, 3),
            "joint_orientations": np.tile([0.0, 0.0, 0.0, 1.0], (24, 1))}
    poses = body_data_to_24x7(data)
    np.testing.assert_allclose(poses[1, :3], [3, 4, 5])


def test_body_without_valid_joints_is_none():
    assert body_data_to_24x7(_body(valid_indices=())) is None
    assert body_data_to_24x7(None) is None


def test_buttons_axes_and_poses_follow_pico_mapping():
    xrt = _xrt()
    xrt.ingest({
        "left_controller": _controller(primary=1.0, stick=(0.2, -0.4), click=1.0),
        "right_controller": _controller(secondary=1.0, trigger=0.9, pos=(4, 5, 6)),
        "head": _pose((0, 1.6, 0)),
        "full_body": None,
    })
    assert (xrt.get_A_button(), xrt.get_B_button(), xrt.get_X_button(), xrt.get_Y_button()) == (
        False, True, True, False)
    assert xrt.get_left_axis() == pytest.approx([0.2, -0.4])
    assert xrt.get_left_axis_click() and not xrt.get_right_axis_click()
    assert xrt.get_right_trigger() == pytest.approx(0.9) and xrt.get_left_grip() == pytest.approx(0.25)
    assert not xrt.get_left_menu_button()
    assert xrt.controllers_valid()
    assert xrt.get_headset_pose() == pytest.approx([0, 1.6, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(xrt.get_vr_3pt_poses()[1, :3], [4, 5, 6])
    assert xrt.is_vr_3pt_data_available()
    assert not xrt.is_body_data_available()


def test_body_availability_timestamp_and_staleness():
    clock = FakeClock()
    xrt = _xrt(clock)
    assert not xrt.is_body_data_available()
    xrt.ingest({"full_body": _body(), "head": _pose((0, 1.6, 0))})
    stamp = xrt.get_time_stamp_ns()
    assert xrt.is_body_data_available()
    assert np.asarray(xrt.get_body_joints_pose()).shape == (24, 7)

    clock.t += 10_000_000
    xrt.ingest({"full_body": None})          # no new body frame: timestamp must not advance
    assert xrt.get_time_stamp_ns() == stamp
    clock.t += 1_000_000_000                  # > stale timeout
    assert not xrt.is_body_data_available()


def test_pico_reader_accepts_isaac_backend(monkeypatch):
    from interface.teleop import pico

    xrt = _xrt()
    monkeypatch.setattr(pico, "xrt", xrt)
    assert not pico.is_direct_offline_vr()
    assert not pico.xr_tracking_data_available()
    xrt.ingest({"full_body": _body(), "head": _pose((0, 1.6, 0))})
    assert pico.xr_tracking_data_available()


def test_planner_gait_mode_not_changed_by_start_combo():
    from interface.teleop import pico

    streamer = pico.PlannerStreamer.__new__(pico.PlannerStreamer)
    streamer.mode = pico.LocomotionMode.SLOW_WALK
    streamer.prev_ab = streamer.prev_xy = streamer.ab_clean = streamer.xy_clean = False

    def press(*sequence):
        for buttons in sequence:
            streamer.update_gait_mode(*map(bool, buttons))

    # Start/stop combo pressed as A+B first, then X+Y, released in any order: no change
    press((1, 1, 0, 0), (1, 1, 1, 1), (1, 1, 0, 0), (0, 0, 0, 0))
    press((0, 0, 1, 1), (1, 1, 1, 1), (0, 0, 1, 1), (0, 0, 0, 0))
    assert streamer.mode == pico.LocomotionMode.SLOW_WALK
    # A+B alone -> next gait on release; X+Y alone -> previous
    press((1, 1, 0, 0), (0, 0, 0, 0))
    assert streamer.mode == pico.LocomotionMode.WALK
    press((0, 0, 1, 1), (0, 0, 0, 0))
    assert streamer.mode == pico.LocomotionMode.SLOW_WALK


def test_controllers_keep_stream_alive_during_body_dropout(monkeypatch):
    """Body-tracking dropout must not freeze VR_3PT (it runs on controllers + headset)."""
    from interface.teleop import pico

    clock = FakeClock()
    xrt = _xrt(clock)
    monkeypatch.setattr(pico, "xrt", xrt)
    frame = {"left_controller": _controller(), "right_controller": _controller(pos=(4, 5, 6)),
             "head": _pose((0, 1.6, 0))}
    xrt.ingest({**frame, "full_body": None})          # controllers before any body: not started
    assert xrt.get_time_stamp_ns() == 0 and not pico.xr_tracking_data_available()
    xrt.ingest({**frame, "full_body": _body()})
    stamp = xrt.get_time_stamp_ns()
    clock.t += 1_000_000_000                           # body now stale (> 0.5 s)
    xrt.ingest({**frame, "full_body": None})
    assert not xrt.is_body_data_available()
    assert xrt.get_time_stamp_ns() > stamp
    assert pico.xr_tracking_data_available()
    clock.t += 1_000_000_000                           # controllers stale too: stream stops
    assert not pico.xr_tracking_data_available()


def test_timestamp_strictly_increases_within_one_clock_tick():
    xrt = _xrt()
    frame = {"left_controller": _controller(), "right_controller": _controller(),
             "head": _pose((0, 1.6, 0)), "full_body": _body()}
    xrt.ingest(frame)
    first = xrt.get_time_stamp_ns()
    xrt.ingest(frame)
    assert xrt.get_time_stamp_ns() > first
