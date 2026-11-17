from interface.teleop.pico import LocomotionMode, PlannerStreamer, planner_speed_command


def _streamer(modes):
    """PlannerStreamer gait state only (no sockets, XR or feedback reader)."""
    s = object.__new__(PlannerStreamer)
    s.modes = sorted({LocomotionMode(m) for m in modes}) if modes else list(LocomotionMode)
    s.mode = LocomotionMode.SLOW_WALK if LocomotionMode.SLOW_WALK in s.modes else s.modes[0]
    s.prev_ab = s.prev_xy = s.ab_clean = s.xy_clean = False
    return s


def _tap(s, ab=False, xy=False):
    s.update_gait_mode(ab, ab, xy, xy)       # press
    s.update_gait_mode(False, False, False, False)  # release -> applied


def test_slow_walk_only_ignores_gait_buttons():
    s = _streamer([1])
    for _ in range(3):
        _tap(s, ab=True)
    assert s.mode == LocomotionMode.SLOW_WALK
    _tap(s, xy=True)
    assert s.mode == LocomotionMode.SLOW_WALK


def test_gaits_step_within_allowed_list_and_clamp():
    s = _streamer([0, 1, 2])
    _tap(s, ab=True)
    assert s.mode == LocomotionMode.WALK
    _tap(s, ab=True)
    assert s.mode == LocomotionMode.WALK      # RUN not allowed
    _tap(s, xy=True); _tap(s, xy=True); _tap(s, xy=True)
    assert s.mode == LocomotionMode.IDLE


def test_default_keeps_upstream_behaviour():
    s = _streamer(None)
    _tap(s, ab=True); _tap(s, ab=True)
    assert s.mode == LocomotionMode.RUN


def test_speed_cap_holds_for_full_stick():
    for mode in (LocomotionMode.SLOW_WALK, LocomotionMode.WALK, LocomotionMode.RUN):
        assert planner_speed_command(mode, 1.0, speed_scale=0.6, max_speed=0.3) <= 0.3
