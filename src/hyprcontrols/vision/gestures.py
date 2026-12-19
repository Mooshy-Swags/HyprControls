"""Hand gesture pose classification and grab/release intent state machine.

Current gesture set: pointing (handled in pointing.py), grab (open palm ->
fist) and release (fist -> open palm). Swipe/scroll were trialled and removed
for now; add more gestures later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pointing import finger_extension
from .tracker import HandObservation

FOUR_FINGERS = ("index", "middle", "ring", "pinky")
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_TIP, RING_TIP, PINKY_MCP, PINKY_TIP = 12, 16, 17, 20

# Informational only: spread ratio (mean adjacent-tip gap / palm width).
SPREAD_SEPARATED = 0.60


@dataclass
class HandPose:
    # 'point' | 'fist' | 'open_palm' | 'other'
    pose: str
    fingers_separated: bool
    extended: dict[str, bool]
    spread: float
    palm_tilt_deg: float

    @property
    def label(self) -> str:
        return self.pose


def _spread_ratio(hand: HandObservation) -> float:
    """Mean gap between adjacent fingertips / palm width (3D world coords)."""
    if hand.world_landmarks:
        pts = hand.world_landmarks
    else:
        pts = [(p[0], p[1]) for p in hand.landmarks]

    def d(a: int, b: int) -> float:
        return math.dist(pts[a], pts[b])

    palm = d(INDEX_MCP, PINKY_MCP)
    if palm <= 1e-6:
        return 0.0
    gaps = (d(INDEX_TIP, MIDDLE_TIP), d(MIDDLE_TIP, RING_TIP), d(RING_TIP, PINKY_TIP))
    return (sum(gaps) / 3.0) / palm


def _palm_tilt_deg(hand: HandObservation) -> float:
    """0° = palm vertical (normal horizontal), 90° = palm horizontal."""
    if not hand.world_landmarks:
        return 90.0
    w = hand.world_landmarks
    ww, wi, wp = w[0], w[5], w[17]
    a = (wi[0] - ww[0], wi[1] - ww[1], wi[2] - ww[2])
    b = (wp[0] - ww[0], wp[1] - ww[1], wp[2] - ww[2])
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    n = math.sqrt(cx * cx + cy * cy + cz * cz)
    if n <= 1e-9:
        return 90.0
    return math.degrees(math.asin(min(1.0, abs(cy / n))))


def classify_pose(hand: HandObservation) -> HandPose:
    """Classify static hand pose: point / fist / open_palm / other."""
    _angles, _reaches, extended = finger_extension(hand)
    ext_four = {f: extended[f] for f in FOUR_FINGERS}
    count = sum(ext_four.values())
    spread = _spread_ratio(hand)
    tilt = _palm_tilt_deg(hand)

    if ext_four["index"] and count == 1:
        pose = "point"
    elif count == 0:
        pose = "fist"
    elif count == 4:
        pose = "open_palm"
    else:
        pose = "other"

    return HandPose(
        pose=pose,
        fingers_separated=spread >= SPREAD_SEPARATED,
        extended=ext_four,
        spread=spread,
        palm_tilt_deg=tilt,
    )


@dataclass
class GestureOutput:
    pose: HandPose
    stable_pose: str
    intent: str  # 'neutral' | 'point' | 'open' | 'grabbing' | 'fist'
    event: str | None  # 'grab' | 'release'


class GestureRecognizer:
    """Turns per-frame pose into grab/release intents/events.

      - open palm closing into a fist -> grab
      - leaving the grabbing state (fist -> open palm / point, or hand lost
        reset) -> release (every grab is paired with a release)
      - index-only pose -> point
    """

    def __init__(self, debounce_frames: int = 2) -> None:
        self.debounce_frames = debounce_frames
        self._cand = "other"
        self._cand_count = 0
        self._stable_pose = "other"
        self._last_major: str | None = None
        self._intent = "neutral"

    @property
    def intent(self) -> str:
        return self._intent

    def reset(self) -> str | None:
        """Clear state; returns 'release' if a grab was still active."""
        event = "release" if self._intent == "grabbing" else None
        self._cand = "other"
        self._cand_count = 0
        self._stable_pose = "other"
        self._last_major = None
        self._intent = "neutral"
        return event

    def update(self, now: float, hand: HandObservation) -> GestureOutput:
        hp = classify_pose(hand)

        # Debounce the pose label.
        if hp.pose == self._cand:
            self._cand_count += 1
        else:
            self._cand = hp.pose
            self._cand_count = 1
        if self._cand_count >= self.debounce_frames:
            self._stable_pose = hp.pose

        event: str | None = None
        pose = self._stable_pose

        # Pose transitions on the major poses (ignore 'other' flicker).
        if pose in ("point", "fist", "open_palm"):
            prev = self._last_major
            if pose != prev:
                # Invariant: every grab is paired with a release whenever the
                # grabbing state ends, no matter which pose we leave it for.
                if self._intent == "grabbing" and pose != "fist":
                    event = "release"
                if pose == "fist":
                    if prev in ("open_palm", "point") and self._intent != "grabbing":
                        event = "grab"
                        self._intent = "grabbing"
                    elif self._intent != "grabbing":
                        self._intent = "fist"
                elif pose == "open_palm":
                    self._intent = "open"
                elif pose == "point":
                    self._intent = "point"
                self._last_major = pose

        return GestureOutput(
            pose=hp,
            stable_pose=self._stable_pose,
            intent=self._intent,
            event=event,
        )
