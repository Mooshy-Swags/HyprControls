"""Hand landmark tracking (MediaPipe HandLandmarker wrapper).

Coordinates are kept in *raw camera space*: x grows to the right of the
unmirrored camera image, y grows downward, both normalized to [0, 1].
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Default model location relative to the repository root.
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_MODEL = MODELS_DIR / "hand_landmarker.task"
DEFAULT_FACE_MODEL = MODELS_DIR / "face_landmarker.task"


@dataclass
class HandObservation:
    """One detected hand in one frame."""

    # 'Left' or 'Right' as the *physical* hand (corrected for image mirroring).
    handedness: str
    handedness_score: float
    # Label as reported by MediaPipe before mirroring correction.
    raw_handedness: str
    # 21 normalized image landmarks: (x, y, z)
    landmarks: list[tuple[float, float, float]]
    # 21 world landmarks in metres, origin at hand geometric centre.
    world_landmarks: list[tuple[float, float, float]]
    timestamp_ms: int


class HandTracker:
    """Wraps MediaPipe's HandLandmarker in VIDEO mode."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        swap_handedness: bool = False,
        image_mode: bool = False,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand landmarker model not found at {model_path}. "
                "Download hand_landmarker.task into models/."
            )
        # Off by default: MediaPipe's raw labelled handedness is used as the
        # physical hand. Set swap_handedness=True if labels read reversed.
        self.swap_handedness = swap_handedness
        self.image_mode = image_mode
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, bgr_frame, timestamp_ms: int | None = None) -> list[HandObservation]:
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_ts:
            timestamp_ms = self._last_ts + 1
        self._last_ts = timestamp_ms

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.image_mode:
            result = self._landmarker.detect(image)
        else:
            result = self._landmarker.detect_for_video(image, timestamp_ms)

        observations: list[HandObservation] = []
        for i, image_lms in enumerate(result.hand_landmarks):
            category = result.handedness[i][0]
            raw_label = category.category_name or "Unknown"
            label = raw_label
            if self.swap_handedness:
                if label == "Left":
                    label = "Right"
                elif label == "Right":
                    label = "Left"
            world_lms = (
                result.hand_world_landmarks[i] if i < len(result.hand_world_landmarks) else []
            )
            observations.append(
                HandObservation(
                    handedness=label,
                    handedness_score=float(category.score),
                    raw_handedness=raw_label,
                    landmarks=[(lm.x, lm.y, lm.z) for lm in image_lms],
                    world_landmarks=[(lm.x, lm.y, lm.z) for lm in world_lms],
                    timestamp_ms=timestamp_ms,
                )
            )
        return observations

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def hand_plausibility(obs: HandObservation) -> tuple[bool, str]:
    """Cheap geometry sanity check to reject face/background false positives.

    Uses 3D world landmarks for the palm-shape checks so that the result is
    independent of hand rotation in the image (a vertical palm seen edge-on
    collapses in 2D projection). Handedness score is deliberately NOT checked:
    MediaPipe's handedness is unreliable when the palm faces sideways, which
    is exactly the pointing pose we want.

    Returns (ok, reason). Reasons are for debug output only.
    """
    lms = obs.landmarks
    xs = [p[0] for p in lms]
    ys = [p[1] for p in lms]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    if bw < 0.025 or bh < 0.025:
        return False, "too-small"
    pts = obs.world_landmarks if obs.world_landmarks else obs.landmarks
    wrist, idx_mcp, mid_mcp, pinky_mcp = pts[0], pts[5], pts[9], pts[17]
    d_mid = math.dist((mid_mcp[0], mid_mcp[1], mid_mcp[2]),
                       (wrist[0], wrist[1], wrist[2]))
    d_idx = math.dist((idx_mcp[0], idx_mcp[1], idx_mcp[2]),
                       (wrist[0], wrist[1], wrist[2]))
    if d_mid <= 1e-6 or not (0.6 <= d_idx / d_mid <= 1.5):
        return False, "palm-shape"
    # Normalized palm spread: |(index-wrist) x (pinky-wrist)| / d_mid^2.
    # A real palm reads ~0.3-0.8; collinear/degenerate detections read ~0.
    ax, ay = idx_mcp[0] - wrist[0], idx_mcp[1] - wrist[1]
    bx, by = pinky_mcp[0] - wrist[0], pinky_mcp[1] - wrist[1]
    spread = abs(ax * by - ay * bx) / (d_mid * d_mid)
    if spread < 0.10:
        return False, "collinear"
    return True, "ok"


@dataclass
class HeadObservation:
    box: tuple[float, float, float, float]  # normalized x0, y0, x1, y1
    eye_dist_norm: float  # outer-eye distance in width-normalized image units
    depth_m: float | None = None  # approximate distance from camera


class FaceGuard:
    """Head tracking via MediaPipe FaceLandmarker (478 landmarks).

    Used to reject hand false positives on a face, while *keeping* a real hand
    that is in front of the head: overlap with the face box alone is not
    enough — the hand must also be at ~the same depth as the face. A hand
    closer to the camera than the face (by > depth_margin) is accepted.
    """

    EYE_OUTER_L, EYE_OUTER_R = 33, 263
    FACE_EYE_DIST_M = 0.09  # typical outer-canthus distance in metres

    def __init__(self, model_path: str | Path = DEFAULT_FACE_MODEL,
                 min_face_detection_confidence: float = 0.5,
                 min_face_presence_confidence: float = 0.5) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found at {model_path}. "
                "Download face_landmarker.task into models/."
            )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def detect_heads(self, bgr_frame, cam=None) -> list[HeadObservation]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(image)
        h, w = bgr_frame.shape[:2]
        aspect = h / w if w else 1.0
        heads: list[HeadObservation] = []
        for lms in result.face_landmarks:
            if len(lms) <= self.EYE_OUTER_R:
                continue
            xs = [p.x for p in lms]
            ys = [p.y for p in lms]
            box = (min(xs), min(ys), max(xs), max(ys))
            e1, e2 = lms[self.EYE_OUTER_L], lms[self.EYE_OUTER_R]
            dx = e1.x - e2.x
            dy = (e1.y - e2.y) * aspect
            eye_dist = math.hypot(dx, dy)
            depth = None
            if cam is not None and eye_dist > 1e-5:
                depth = float(cam.f_norm * self.FACE_EYE_DIST_M / eye_dist)
            heads.append(HeadObservation(box=box, eye_dist_norm=eye_dist, depth_m=depth))
        return heads

    # Kept for simple callers (e.g. the debug spike): boxes only.
    def detect_boxes(self, bgr_frame) -> list[tuple[float, float, float, float]]:
        return [hd.box for hd in self.detect_heads(bgr_frame)]

    @staticmethod
    def _inside_fraction(obs: HandObservation, box, expand: float) -> float:
        x0, y0, x1, y1 = box
        mx = (x1 - x0) * expand
        my = (y1 - y0) * expand
        x0, y0, x1, y1 = x0 - mx, y0 - my, x1 + mx, y1 + my
        lms = obs.landmarks
        inside = sum(1 for p in lms if x0 <= p[0] <= x1 and y0 <= p[1] <= y1)
        return inside / max(len(lms), 1)

    @classmethod
    def overlaps(cls, obs: HandObservation, heads: list[HeadObservation],
                 expand: float = 0.05, min_inside: float = 0.75) -> bool:
        return any(cls._inside_fraction(obs, hd.box, expand) >= min_inside
                   for hd in heads)

    @classmethod
    def is_face_hand(cls, obs: HandObservation, heads: list[HeadObservation],
                     hand_depth_m: float | None,
                     expand: float = 0.05, min_inside: float = 0.75,
                     depth_margin_m: float = 0.12) -> bool:
        """True if the detection is a face false positive.

        If it overlaps a head box but is clearly *in front* of the face
        (hand closer to camera), it is treated as a real hand instead.
        """
        for hd in heads:
            if cls._inside_fraction(obs, hd.box, expand) < min_inside:
                continue
            if (hd.depth_m is not None and hand_depth_m is not None
                    and hand_depth_m < hd.depth_m - depth_margin_m):
                continue  # real hand in front of the face -> keep
            return True
        return False

    # Simple box-only fallback API (no depth information).
    @classmethod
    def is_face(cls, obs: HandObservation,
                boxes: list[tuple[float, float, float, float]],
                expand: float = 0.05, min_inside: float = 0.75) -> bool:
        heads = [HeadObservation(box=b, eye_dist_norm=0.0, depth_m=None) for b in boxes]
        return cls.overlaps(obs, heads, expand, min_inside)

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "FaceGuard":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
