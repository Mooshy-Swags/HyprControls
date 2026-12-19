"""Pointing-pose detection and pointing-direction features from hand landmarks.

Landmark indices (MediaPipe Hands):
  0 wrist
  1-4 thumb (CMC, MCP, IP, TIP)
  5-8 index (MCP, PIP, DIP, TIP)
  9-12 middle, 13-16 ring, 17-20 pinky.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .tracker import HandObservation

WRIST = 0
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger chains (MCP, PIP, DIP, TIP) for extension estimation.
# Thumb uses (CMC, MCP, IP, TIP) = landmarks 1,2,3,4.
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

# Pose thresholds on the extension angle = mean of 3D PIP and DIP joint angles
# (degrees, 180 = perfectly straight). Averaging two joints makes the pose
# estimate tolerant of one noisy joint when the finger points toward the
# camera (foreshortening). Empirically calibrated on MediaPipe samples:
# straight index ~150-160°, curled fingers ~60-115°.
EXTENDED_ANGLE = 135.0
CURLED_ANGLE = 115.0
# Secondary extension cue: tip-to-MCP distance normalized by the common hand
# scale (wrist -> middle MCP) in 3D. Straight finger ~0.65-0.95, curled ~0.2-0.4.
# Used only for the index finger: its joint angle can drop when it overlaps the
# curled fingers in projection or points toward the camera. The other fingers
# use the joint angle alone — reach is noisy for them when the palm is held
# edge-on/horizontally, which turned open palms into "other".
REACH_EXTENDED_INDEX = 0.45


@dataclass
class PointingState:
    pointing: bool
    # Extension score per finger in degrees (mean of PIP/DIP angles, 180 = straight).
    finger_angles: dict[str, float]
    # Index reach ratio: dist(tip, MCP) / dist(MCP, wrist) in 3D.
    index_reach: float
    # Normalized image-space fingertip (x, y) and index-base (x, y).
    fingertip: tuple[float, float]
    index_base: tuple[float, float]
    # Unit pointing vector in image space (dx, dy), raw camera orientation.
    direction: tuple[float, float]
    # Pixel length of the base->tip vector in normalized-image units.
    direction_length: float
    # Hand scale in normalized-image units (wrist -> index MCP).
    hand_scale: float
    # Pointing direction from 3D world landmarks (unit vector; world landmarks
    # use metric camera/image-aligned axes, origin at hand centre).
    world_direction: tuple[float, float, float]
    # Hand scale in metres (wrist -> index MCP, world landmarks).
    world_hand_scale: float
    # Palm normal in world-landmark axes (unit vector) and tilt: 0° = palm
    # vertical (thumb-up style, normal horizontal), 90° = palm horizontal
    # (normal pointing up/down toward camera vertical axis).
    palm_normal: tuple[float, float, float]
    palm_tilt_deg: float
    # Inverse-depth proxy: apparent hand size / real hand size (normalized-image
    # units per metre). Proportional to 1/Z (camera focal length unknown).
    inv_depth_proxy: float
    # Image-landmark z of fingertip minus index base (same units as x/y,
    # relative to wrist; rough in-hand depth difference, negative = toward cam).
    tip_z_delta: float
    # 'world' (3D, orientation-invariant) or 'image' (2D fallback).
    angle_source: str


def _angle_deg(a, b, c) -> float:
    """Angle ABC in degrees between vectors BA and BC."""
    bax, bay, baz = a[0] - b[0], a[1] - b[1], (a[2] - b[2]) if len(a) > 2 else 0.0
    bcx, bcy, bcz = c[0] - b[0], c[1] - b[1], (c[2] - b[2]) if len(c) > 2 else 0.0
    dot = bax * bcx + bay * bcy + baz * bcz
    na = math.sqrt(bax * bax + bay * bay + baz * baz)
    nb = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    if na == 0 or nb == 0:
        return 0.0
    cosv = max(-1.0, min(1.0, dot / (na * nb)))
    return math.degrees(math.acos(cosv))


def _finger_angles(landmarks, use_z: bool) -> dict[str, float]:
    pts = landmarks if use_z else [(p[0], p[1]) for p in landmarks]
    out = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        pip_angle = _angle_deg(pts[mcp], pts[pip], pts[tip])
        dip_angle = _angle_deg(pts[pip], pts[dip], pts[tip])
        out[name] = 0.5 * (pip_angle + dip_angle)
    return out


def _unit2(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n else (0.0, 0.0)


def _unit3(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (dx / n, dy / n, dz / n) if n else (0.0, 0.0, 0.0)


POINTING_POSES = ("index", "index+middle", "strict")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def finger_extension(hand: HandObservation) -> tuple[dict[str, float], dict[str, float], dict[str, bool]]:
    """Per-finger extension cues from 3D world landmarks (2D fallback).

    Returns (angles, reaches, extended):
      angles   - mean PIP/DIP joint angle in degrees (180 = straight)
      reaches  - tip-to-MCP / MCP-to-wrist distance ratio
      extended - bool per finger: angle >= EXTENDED_ANGLE OR reach >= REACH_EXTENDED
    """
    # Judged in 3D from world landmarks: 2D image angles shrink when a finger
    # is foreshortened (e.g. pointing toward the screen/camera), which made
    # detection depend on hand orientation.
    if hand.world_landmarks:
        pts = hand.world_landmarks
        use_z = True
    else:
        pts = [(p[0], p[1]) for p in hand.landmarks]
        use_z = False
    angles = _finger_angles(pts, use_z=use_z)

    wrist_pt = pts[WRIST]
    middle_mcp = pts[MIDDLE_MCP]
    hand_scale = math.dist((middle_mcp[0], middle_mcp[1]), (wrist_pt[0], wrist_pt[1]))
    reaches: dict[str, float] = {}
    for name, (mcp, _pip, _dip, tip) in FINGERS.items():
        d_tip = math.dist((pts[tip][0], pts[tip][1]), (pts[mcp][0], pts[mcp][1]))
        reaches[name] = d_tip / hand_scale if hand_scale > 1e-6 else 0.0

    extended = {
        "index": (
            angles["index"] >= EXTENDED_ANGLE or reaches["index"] >= REACH_EXTENDED_INDEX
        ),
    }
    for name in ("middle", "ring", "pinky"):
        extended[name] = angles[name] >= EXTENDED_ANGLE
    return angles, reaches, extended


def analyze_pointing(hand: HandObservation, pose: str = "index") -> PointingState:
    """Derive pointing pose + pointing-direction features for one hand.

    pose selects how the pointing gesture is defined:
      'index'        - index extended, other three fingers not extended [default]
      'index+middle' - index and middle extended, ring/pinky not extended
      'strict'       - legacy angle-only check (index straight, others curled)
    """
    lms = hand.landmarks
    angles, reaches, extended = finger_extension(hand)

    if pose == "index":
        pointing = (
            extended["index"]
            and not extended["middle"]
            and not extended["ring"]
            and not extended["pinky"]
        )
    elif pose == "index+middle":
        pointing = (
            extended["index"]
            and extended["middle"]
            and not extended["ring"]
            and not extended["pinky"]
        )
    elif pose == "strict":
        pointing = (
            angles["index"] >= EXTENDED_ANGLE
            and angles["middle"] <= CURLED_ANGLE
            and angles["ring"] <= CURLED_ANGLE
            and angles["pinky"] <= CURLED_ANGLE
        )
    else:
        raise ValueError(f"unknown pointing pose: {pose!r} (expected {POINTING_POSES})")

    tip = lms[INDEX_TIP]
    base = lms[INDEX_MCP]
    fingertip = (tip[0], tip[1])
    index_base = (base[0], base[1])
    direction = _unit2(tip[0] - base[0], tip[1] - base[1])
    direction_length = math.hypot(tip[0] - base[0], tip[1] - base[1])

    wrist = lms[WRIST]
    hand_scale = math.hypot(base[0] - wrist[0], base[1] - wrist[1])

    world_dir = (0.0, 0.0, 0.0)
    world_scale = 0.0
    palm_normal = (0.0, 0.0, 0.0)
    palm_tilt = 0.0
    if hand.world_landmarks:
        w = hand.world_landmarks
        wb, wt, ww = w[INDEX_MCP], w[INDEX_TIP], w[WRIST]
        world_dir = _unit3(wt[0] - wb[0], wt[1] - wb[1], wt[2] - wb[2])
        world_scale = math.sqrt(
            (wb[0] - ww[0]) ** 2 + (wb[1] - ww[1]) ** 2 + (wb[2] - ww[2]) ** 2
        )
        # Palm plane from wrist, index MCP, pinky MCP.
        wi, wp = w[INDEX_MCP], w[PINKY_MCP]
        a = (wi[0] - ww[0], wi[1] - ww[1], wi[2] - ww[2])
        b = (wp[0] - ww[0], wp[1] - ww[1], wp[2] - ww[2])
        cx = a[1] * b[2] - a[2] * b[1]
        cy = a[2] * b[0] - a[0] * b[2]
        cz = a[0] * b[1] - a[1] * b[0]
        palm_normal = _unit3(cx, cy, cz)
        palm_tilt = math.degrees(math.asin(min(1.0, abs(palm_normal[1]))))

    inv_depth = hand_scale / world_scale if world_scale > 0 else 0.0
    tip_z_delta = tip[2] - base[2]

    return PointingState(
        pointing=pointing,
        finger_angles=angles,
        index_reach=reaches["index"],
        fingertip=fingertip,
        index_base=index_base,
        direction=direction,
        direction_length=direction_length,
        hand_scale=hand_scale,
        world_direction=world_dir,
        world_hand_scale=world_scale,
        palm_normal=palm_normal,
        palm_tilt_deg=palm_tilt,
        inv_depth_proxy=inv_depth,
        tip_z_delta=tip_z_delta,
        angle_source="world" if hand.world_landmarks else "image",
    )


class PointingGate:
    """Temporal hysteresis around the raw per-frame pointing flag.

    Entering/leaving 'pointing' requires several consecutive frames, so a
    landmark glitch while pointing toward the camera (or a quick pose change)
    does not flip the output. Call reset() when the hand disappears.
    """

    def __init__(self, enter_frames: int = 3, exit_frames: int = 5) -> None:
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.active = False
        self._on = 0
        self._off = 0

    def reset(self) -> None:
        self.active = False
        self._on = 0
        self._off = 0

    def update(self, state: PointingState) -> bool:
        if state.pointing:
            self._on += 1
            self._off = 0
        else:
            self._off += 1
            self._on = 0
        if not self.active and self._on >= self.enter_frames:
            self.active = True
        elif self.active and self._off >= self.exit_frames:
            self.active = False
        return self.active
