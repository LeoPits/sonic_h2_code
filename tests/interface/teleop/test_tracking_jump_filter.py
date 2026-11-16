import numpy as np

from interface.teleop.tracking_jump_filter import TrackingJumpFilter


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make():
    clock = Clock()
    return TrackingJumpFilter(clock=clock, log=None), clock


POSE = np.array([[0.3, 0.2, 1.0], [0.3, -0.2, 1.0], [0.0, 0.0, 1.6]])


def test_normal_motion_passes():
    f, clock = make()
    assert f.accept(POSE)
    for i in range(1, 50):
        clock.t = i * 0.012
        assert f.accept(POSE + [0.01 * i, 0, 0])
    assert f.rejected == 0


def test_single_sample_glitch_is_rejected_then_tracking_continues():
    # Pattern seen in the Quest logs: one sample ~1 m away, the next one back in place
    f, clock = make()
    assert f.accept(POSE)
    clock.t = 0.012
    assert not f.accept(POSE + [-1.0, 0.1, -1.0])
    clock.t = 0.024
    assert f.accept(POSE + [0.005, 0, 0])
    assert f.rejected == 1 and f.resyncs == 0


def test_persistent_relocation_is_accepted_after_hold():
    f, clock = make()
    assert f.accept(POSE)
    moved = POSE + [0.0, 0.8, 0.0]
    t = 0.0
    accepted = False
    while t < 0.5 and not accepted:
        t += 0.012
        clock.t = t
        accepted = f.accept(moved)
    assert accepted and f.resyncs == 1
    assert 0.3 < t < 0.35


def test_long_gap_allows_proportionally_larger_motion():
    f, clock = make()
    assert f.accept(POSE)
    clock.t = 0.25  # Wi-Fi freeze: 250 ms without samples, hands moved 0.5 m meanwhile
    assert f.accept(POSE + [0.5, 0, 0])


def test_non_finite_sample_rejected():
    f, _ = make()
    assert f.accept(POSE)
    bad = POSE.copy(); bad[0, 0] = np.nan
    assert not f.accept(bad)
