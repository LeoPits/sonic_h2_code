import math

import pytest

from interface.teleop.squat_height import HEIGHT_MIN, HEIGHT_STANDING, HeadsetSquatHeight


def standing_at(head, **kwargs):
    control = HeadsetSquatHeight(**kwargs)
    assert control.set_standing(head)
    return control


def test_outside_squat_sends_planner_default():
    assert standing_at(1.7).update(False, 1.5) == -1.0


def test_standing_reference_is_stored_once():
    control = standing_at(1.70)
    assert not control.set_standing(1.40)
    assert control.head_drop(1.40) == pytest.approx(0.30)


def test_squat_follows_the_head_down_and_is_clamped():
    control = standing_at(1.70, smoothing=1.0)
    assert control.update(True, 1.70) == pytest.approx(HEIGHT_STANDING)
    assert control.update(True, 1.50) == pytest.approx(HEIGHT_STANDING - 0.20)
    assert control.update(True, 0.50) == pytest.approx(HEIGHT_MIN)
    assert control.update(True, 1.90) == pytest.approx(HEIGHT_STANDING)


def test_entering_squat_low_starts_from_standing_without_a_jump():
    control = standing_at(1.70, smoothing=0.1)
    first = control.update(True, 1.40)          # already 30 cm down
    assert HEIGHT_STANDING - 0.30 < first < HEIGHT_STANDING
    for _ in range(200):
        value = control.update(True, 1.40)
    assert value == pytest.approx(HEIGHT_STANDING - 0.30, abs=1e-3)


def test_auto_squat_hysteresis():
    control = standing_at(1.70)
    assert not control.wants_auto_squat(1.51, True)    # 19 cm: a torso bend, below enter
    assert control.wants_auto_squat(1.40, True)        # 30 cm: squat
    assert control.wants_auto_squat(1.58, True)        # 12 cm: still above exit
    assert not control.wants_auto_squat(1.62, True)    # 8 cm: exit


def test_auto_squat_starts_only_standing_still_but_the_stick_does_not_end_it():
    control = standing_at(1.70)
    assert not control.wants_auto_squat(1.40, False)   # stick pushed: no start
    assert control.wants_auto_squat(1.40, True)
    assert control.wants_auto_squat(1.40, False)       # stick touched (VR_3PT click): stays on
    assert not control.wants_auto_squat(1.65, False)   # standing up ends it


def test_pelvis_drop_follows_the_commanded_height():
    control = standing_at(1.70, smoothing=1.0)
    assert control.pelvis_drop() == 0.0
    control.update(True, 1.40)
    assert control.pelvis_drop() == pytest.approx(0.30)
    control.update(False, 1.40)
    assert control.pelvis_drop() == 0.0


def test_missing_headset_holds_and_never_sends_minus_one_in_squat():
    control = HeadsetSquatHeight(smoothing=1.0)
    assert control.update(True, None) == pytest.approx(HEIGHT_STANDING)  # no reference yet
    control.set_standing(1.70)
    held = control.update(True, 1.60)
    assert control.update(True, math.nan) == pytest.approx(held)
    assert control.wants_auto_squat(None, True) is False


def test_min_height_limits_the_depth():
    control = standing_at(1.70, smoothing=1.0, min_height=0.45)
    assert control.update(True, 1.00) == pytest.approx(0.45)    # 70 cm down: stops at 0.45
    assert control.update(True, 1.50) == pytest.approx(0.60)    # above the limit: follows


def test_scale_maps_a_smaller_pelvis_drop():
    control = standing_at(1.70, smoothing=1.0, scale=0.6)
    assert control.update(True, 1.44) == pytest.approx(HEIGHT_STANDING - 0.6 * 0.26)


def test_from_env_defaults_and_overrides(monkeypatch):
    for name in ("QUEST_SQUAT_SCALE", "QUEST_SQUAT_MIN", "QUEST_SQUAT_ENTER_CM", "QUEST_SQUAT_EXIT_CM"):
        monkeypatch.delenv(name, raising=False)
    control = HeadsetSquatHeight.from_env()
    assert (control.scale, control.min_height) == (1.0, pytest.approx(0.45))
    assert (control.enter, control.exit) == (pytest.approx(0.25), pytest.approx(0.10))
    monkeypatch.setenv("QUEST_SQUAT_SCALE", "0.6")
    monkeypatch.setenv("QUEST_SQUAT_MIN", "0.5")
    monkeypatch.setenv("QUEST_SQUAT_ENTER_CM", "30")
    monkeypatch.setenv("QUEST_SQUAT_EXIT_CM", "12")
    control = HeadsetSquatHeight.from_env()
    assert (control.scale, control.min_height) == (0.6, 0.5)
    assert (control.enter, control.exit) == (pytest.approx(0.30), pytest.approx(0.12))


@pytest.mark.parametrize("kwargs", [{"min_height": 0.2}, {"min_height": 0.8}, {"scale": 0.0}])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        HeadsetSquatHeight(**kwargs)
