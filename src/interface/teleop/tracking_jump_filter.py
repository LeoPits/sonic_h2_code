"""Reject physically impossible jumps in live three-point tracking (headset + controllers).

Quest/CloudXR occasionally delivers a single sample in which the controllers and the headset are
displaced by a metre or more and the next sample is back in place (tracking reset / controller
dropout). Forwarded as-is, such a sample commands the robot arms to jump for one control cycle.

The filter compares each new sample with the last accepted one. A sample is rejected (the caller
keeps the last good one) when any point moved farther than what a human can do in the elapsed
time. If samples keep being rejected for longer than ``max_hold_s`` the new position is accepted
anyway, so a genuine relocation (e.g. headset recentering) cannot freeze the stream.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np


class TrackingJumpFilter:
    def __init__(
        self,
        max_step_m: float = 0.30,
        max_speed_mps: float = 5.0,
        max_hold_s: float = 0.30,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = print,
    ):
        self.max_step_m = float(max_step_m)
        self.max_speed_mps = float(max_speed_mps)
        self.max_hold_s = float(max_hold_s)
        self._clock = clock
        self._log = log
        self._last: np.ndarray | None = None
        self._last_t: float | None = None
        self._prev_t: float | None = None   # time of the previous sample, accepted or not
        self._hold_since: float | None = None
        self.rejected = 0
        self.resyncs = 0

    def reset(self) -> None:
        self._last = self._last_t = self._prev_t = self._hold_since = None

    def accept(self, positions) -> bool:
        """Return True if the sample is plausible (and becomes the new reference)."""
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if not np.isfinite(pos).all():
            self.rejected += 1
            return False
        now = self._clock()
        prev_t, self._prev_t = self._prev_t, now
        if self._last is None or self._last.shape != pos.shape:
            self._last, self._last_t = pos, now
            return True
        # Speed allowance uses the gap since the previous sample (a Wi-Fi freeze legitimately
        # allows a larger step); rejected samples do not let the allowance grow.
        dt = max(0.0, now - (prev_t if prev_t is not None else self._last_t))
        limit = max(self.max_step_m, self.max_speed_mps * dt)
        step = float(np.linalg.norm(pos - self._last, axis=1).max())
        if step <= limit:
            self._last, self._last_t, self._hold_since = pos, now, None
            return True
        if self._hold_since is None:
            self._hold_since = now
        if now - self._hold_since > self.max_hold_s:
            self.resyncs += 1
            if self._log:
                self._log(f"[JumpFilter] tracking moved {step:.2f} m and stayed there "
                          f"> {self.max_hold_s:.1f} s: accepted (resync #{self.resyncs})")
            self._last, self._last_t, self._hold_since = pos, now, None
            return True
        self.rejected += 1
        if self._log:
            self._log(f"[JumpFilter] rejected tracking jump {step:.2f} m in {dt * 1000:.0f} ms "
                      f"(limit {limit:.2f} m), holding last good sample (total {self.rejected})")
        return False
