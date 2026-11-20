"""Quest controller trigger/grip -> Dex3-style 7-D hand target, split mode.

QUEST_HAND_CONTROL selects how the controllers drive the hands:

* ``legacy`` (default, upstream): trigger > 0.5 closes the whole hand (fingers and thumb)
  through the Dex3 IK solver; the grip button is ignored. Open/closed only.
* ``split``: the grip (middle finger) chooses where the thumb sits and the trigger
  (index finger) closes the hand, both proportionally. On the Inspire hands the runtime
  maps trigger -> four fingers + thumb bend, grip -> thumb rotation only (from the
  bridge's open-pose rotation to its closed-pose one, e.g. out of the palm -> opposing
  the index), see SplitTarget in inspire_hands.hpp.

The split target lies on the same segment as the legacy one: fingers = trigger x the
closed reference, thumb = grip x the closed reference. With both fully pressed it equals
the legacy closed target, so the Dex3 backend and the runtime's Inspire mapping
(src/runtime/include/inspire_hands.hpp) read it unchanged.
"""

import os

import numpy as np

HAND_CONTROL_MODES = ("legacy", "split")

# Dex3 7-D order: thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1.
# Same values as kLeftClosedReference / kRightClosedReference in inspire_hands.hpp.
LEFT_CLOSED_REFERENCE = np.array([0.0, 0.7, 0.7, -1.0, -1.5, -1.0, -1.5])
RIGHT_CLOSED_REFERENCE = -LEFT_CLOSED_REFERENCE
THUMB = slice(0, 3)
FINGERS = slice(3, 7)

# Analog travel actually used: below PRESS_START the hand stays open (resting finger,
# trigger noise), above PRESS_FULL it is fully closed (no need to squeeze to the end).
PRESS_START = 0.05
PRESS_FULL = 0.95


def hand_control_mode(value: str | None = None) -> str:
    """Return the hand control mode, from ``value`` or $QUEST_HAND_CONTROL."""
    mode = value if value is not None else os.environ.get("QUEST_HAND_CONTROL", "legacy")
    if mode not in HAND_CONTROL_MODES:
        raise ValueError(f"Unsupported QUEST_HAND_CONTROL: {mode!r} (use legacy or split)")
    return mode


def analog_closure(value: float) -> float:
    """Map a controller axis (0 released .. 1 pressed) to a closure in [0, 1]."""
    value = float(value)
    if not np.isfinite(value):
        return 0.0
    return float(np.clip((value - PRESS_START) / (PRESS_FULL - PRESS_START), 0.0, 1.0))


def split_hand_target(hand: str, trigger: float, grip: float) -> np.ndarray:
    """Dex3 7-D target, shape (1, 7): trigger closes the fingers, grip the thumb."""
    if hand == "left":
        reference = LEFT_CLOSED_REFERENCE
    elif hand == "right":
        reference = RIGHT_CLOSED_REFERENCE
    else:
        raise ValueError(f"hand must be 'left' or 'right', got {hand!r}")
    target = np.zeros(7, dtype=np.float64)
    target[FINGERS] = reference[FINGERS] * analog_closure(trigger)
    target[THUMB] = reference[THUMB] * analog_closure(grip)
    return target.astype(np.float32).reshape(1, 7)
