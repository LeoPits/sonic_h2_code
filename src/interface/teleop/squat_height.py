"""Planner squat from the headset height (simulation only).

The planner ``height`` input (pelvis height in G1 metres) is followed continuously only by
IDLE_SQUAT (mode 4): 0.80 standing .. 0.30 deepest; ``-1`` means the mode's default, which for
Squat is the deepest pose. Same range as the keyboard planner's height keys
(interface/planner/keyboard.py).

The first headset sample after the start (A+B+X+Y, operator standing straight) is the standing
reference. Then:

(enter 25 cm / exit 10 cm: on 2026-11-20 bending the torso forward lowered the head by 12-19 cm
with the head pitched 20-37 deg down, real squats by 40-66 cm; 12 cm also caught the bends)

* auto squat: standing still (stick released) in IDLE / slow walk, a head drop of more than
  ``enter`` switches to Squat; only coming back within ``exit`` of standing ends it (hysteresis,
  so it does not flicker; touching the stick, e.g. the VR_3PT click, does not end it);
* in Squat (auto, or mode 4 chosen with A+B) the pelvis goes down as much as the head
  (``scale`` x the drop), clamped to the range and low-pass filtered. Outside Squat: -1, as before.
"""

from __future__ import annotations

import math

HEIGHT_STANDING = 0.80
HEIGHT_MIN = 0.30


class HeadsetSquatHeight:
    def __init__(self, scale: float = 1.0, smoothing: float = 0.1,
                 enter: float = 0.25, exit: float = 0.10):
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError("scale must be positive")
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must be in (0, 1]")
        if not 0.0 <= exit < enter:
            raise ValueError("need 0 <= exit < enter")
        self.scale = scale
        self.smoothing = smoothing      # per call; at 50 Hz 0.1 -> ~0.2 s time constant
        self.enter, self.exit = enter, exit
        self.standing = None            # headset height at the start (operator standing)
        self.value = None               # last height sent in Squat
        self.auto = False               # auto squat active

    @staticmethod
    def _valid(head_height: float | None) -> bool:
        return head_height is not None and math.isfinite(head_height)

    def set_standing(self, head_height: float | None) -> bool:
        """Store the standing reference once (first valid sample). True when just stored."""
        if self.standing is None and self._valid(head_height):
            self.standing = head_height
            return True
        return False

    def head_drop(self, head_height: float | None) -> float | None:
        """How far the headset is below standing (m), None if unknown."""
        if self.standing is None or not self._valid(head_height):
            return None
        return self.standing - head_height

    def wants_auto_squat(self, head_height: float | None, standing_still: bool) -> bool:
        """Hysteresis on the head drop. Starts only while standing still; once on, only
        standing up ends it. Holds on a missing sample."""
        drop = self.head_drop(head_height)
        if drop is None:
            return self.auto
        if not self.auto and standing_still and drop > self.enter:
            self.auto = True
        elif self.auto and drop < self.exit:
            self.auto = False
        return self.auto

    def pelvis_drop(self) -> float:
        """How far the commanded pelvis is below standing (m); 0 outside Squat."""
        return 0.0 if self.value is None else HEIGHT_STANDING - self.value

    def update(self, squat: bool, head_height: float | None) -> float:
        """Height for the planner message: -1 outside Squat, 0.30..0.80 inside."""
        if not squat:
            self.value = None
            return -1.0
        if self.value is None:
            self.value = HEIGHT_STANDING   # start from standing: no jump into the squat
        drop = self.head_drop(head_height)
        if drop is None:
            # No reference / sample: hold (never -1 in Squat, it would drop to the deepest pose)
            return round(self.value, 3)
        target = min(HEIGHT_STANDING, max(HEIGHT_MIN, HEIGHT_STANDING - self.scale * drop))
        self.value += self.smoothing * (target - self.value)
        return round(self.value, 3)
