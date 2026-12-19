"""Background camera -> hand -> pointing/pose snapshot for the UI apps."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .capture import Camera
from .geometry import (CameraModel, Ray, RayFilter, compute_hand_ray,
                       compute_ray_from_landmarks, palm_center_ray)
from .gestures import GestureRecognizer, HandPose, classify_pose
from .pointing import PointingGate, PointingState, analyze_pointing
from .tracker import FaceGuard, HandObservation, HandTracker


class LandmarkSmoother:
    """Adaptive temporal smoothing of a hand's image + world landmarks.

    At distance the landmark jitter is large relative to the hand size, which
    shows up as noisy bones and noisy pointing angles/rays. Small frame-to-
    frame changes (jitter) are heavily damped; real hand motion raises alpha
    so tracking stays responsive. Resets on a large jump, hand change or gap.
    """

    def __init__(self, min_alpha: float = 0.10, max_alpha: float = 0.90,
                 scale_abs: float = 0.05, reset_gap: float = 0.35,
                 max_jump: float = 0.18) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.scale_abs = scale_abs
        self.reset_gap = reset_gap
        self.max_jump = max_jump
        self._img: np.ndarray | None = None
        self._world: np.ndarray | None = None
        self._label: str | None = None
        self._t = 0.0

    def reset(self) -> None:
        self._img = None
        self._world = None
        self._label = None
        self._t = 0.0

    def update(self, hand: HandObservation, now: float) -> HandObservation:
        img = np.array(hand.landmarks, dtype=np.float64)
        world = (np.array(hand.world_landmarks, dtype=np.float64)
                 if hand.world_landmarks else None)
        if (self._img is None or self._label != hand.handedness
                or now - self._t > self.reset_gap
                or float(np.linalg.norm(img[0, :2] - self._img[0, :2])) > self.max_jump):
            self._img = img
            self._world = world
            self._label = hand.handedness
            self._t = now
            return hand
        delta = float(np.mean(np.linalg.norm(img[:, :2] - self._img[:, :2], axis=1)))
        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * min(
            1.0, delta / self.scale_abs
        )
        dt = max(now - self._t, 1e-3)
        alpha = 1.0 - (1.0 - alpha) ** min(2.0, dt / (1.0 / 30.0))
        self._img = self._img + alpha * (img - self._img)
        if self._world is not None and world is not None and world.shape == self._world.shape:
            self._world = self._world + alpha * (world - self._world)
        self._t = now
        smooth_img = [(float(p[0]), float(p[1]), float(p[2])) for p in self._img]
        if self._world is not None:
            smooth_world = [(float(p[0]), float(p[1]), float(p[2])) for p in self._world]
        else:
            smooth_world = list(hand.world_landmarks)
        return replace(hand, landmarks=smooth_img, world_landmarks=smooth_world)


@dataclass
class Snapshot:
    ts: float
    hand_present: bool = False
    hand_label: str | None = None
    pointing: bool = False  # debounced pointing state (PointingGate)
    raw_pointing: bool = False
    fingertip: tuple[float, float] | None = None
    state: PointingState | None = None
    pose: HandPose | None = None
    ray: Ray | None = None
    # Latest camera frame (BGR numpy) and accepted hands for the debug preview.
    frame_bgr: object | None = None
    hands: list[tuple[str, list[tuple[float, float, float]]]] | None = None
    # Camera-centre ray through the palm centre (usable while making a fist).
    palm_ray: Ray | None = None
    # Palm-facing ray (3D palm centre + palmar normal) for palm-pointing.
    palm_facing_ray: Ray | None = None
    # Gesture recognizer state/events (grab/release etc.).
    intent: str = "neutral"
    gesture_event: str | None = None
    event_id: int = 0
    error: str | None = None


class LiveTracker:
    """Runs camera + hand tracking in a background thread.

    Keeps the latest Snapshot and a short rolling buffer of pointing samples
    (timestamp, fingertip) for keypress-confirmed calibration captures.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        hand: str = "right",
        swap_handedness: bool = False,
        face_guard: bool = True,
        min_confidence: float = 0.4,
        sample_window: float = 0.35,
        hfov_deg: float = 60.0,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.wanted_hand = {"right": "Right", "left": "Left", "any": None}[hand]
        self.swap_handedness = swap_handedness
        self.face_guard_enabled = face_guard
        self.min_confidence = min_confidence
        self.sample_window = sample_window
        self.hfov_deg = hfov_deg

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = Snapshot(ts=time.monotonic())
        self._samples: deque[dict] = deque()
        self._palm_samples: deque[dict] = deque()
        self._actual_size: tuple[int, int] | None = None
        self._frame_count = 0
        self._fps_estimate = 0.0
        self._ray_filter = RayFilter()
        self._event_id = 0

    # ------------------------------------------------------------------ public
    def start(self) -> "LiveTracker":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="LiveTracker", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    @property
    def fps_estimate(self) -> float:
        with self._lock:
            return self._fps_estimate

    @property
    def actual_size(self) -> tuple[int, int] | None:
        with self._lock:
            return self._actual_size

    def median_ray_sample(self, window: float | None = None) -> dict | None:
        """Median fingertip + camera-frame ray + landmarks over recent samples."""
        window = self.sample_window if window is None else window
        now = time.monotonic()
        with self._lock:
            rows = [r for r in self._samples if now - r["ts"] <= window]
        if len(rows) < 2:
            return None

        def med(vals):
            vals = sorted(vals)
            mid = len(vals) // 2
            return float(vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid]))

        def med_lms(key):
            out = []
            for j in range(21):
                out.append((
                    med([r[key][j][0] for r in rows]),
                    med([r[key][j][1] for r in rows]),
                    med([r[key][j][2] for r in rows]),
                ))
            return out

        fx = med([r["fingertip"][0] for r in rows])
        fy = med([r["fingertip"][1] for r in rows])
        ox = med([r["ray"].origin[0] for r in rows])
        oy = med([r["ray"].origin[1] for r in rows])
        oz = med([r["ray"].origin[2] for r in rows])
        dx = med([r["ray"].direction[0] for r in rows])
        dy = med([r["ray"].direction[1] for r in rows])
        dz = med([r["ray"].direction[2] for r in rows])
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dn > 1e-9:
            dx /= dn; dy /= dn; dz /= dn
        return {
            "fingertip": (fx, fy),
            "origin": (ox, oy, oz),
            "direction": (dx, dy, dz),
            "image_landmarks": med_lms("landmarks"),
            "world_landmarks": med_lms("world_landmarks"),
        }

    def sample_count(self, window: float | None = None) -> int:
        window = self.sample_window if window is None else window
        now = time.monotonic()
        with self._lock:
            return sum(1 for r in self._samples if now - r["ts"] <= window)

    def median_palm_ray_sample(self, window: float | None = None) -> dict | None:
        """Median palm-facing ray + landmarks over recent open-palm samples."""
        window = self.sample_window if window is None else window
        now = time.monotonic()
        with self._lock:
            rows = [r for r in self._palm_samples if now - r["ts"] <= window]
        if len(rows) < 2:
            return None

        def med(vals):
            vals = sorted(vals)
            mid = len(vals) // 2
            return float(vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid]))

        def med_lms(key):
            return [(
                med([r[key][j][0] for r in rows]),
                med([r[key][j][1] for r in rows]),
                med([r[key][j][2] for r in rows]),
            ) for j in range(21)]

        ox = med([r["ray"].origin[0] for r in rows])
        oy = med([r["ray"].origin[1] for r in rows])
        oz = med([r["ray"].origin[2] for r in rows])
        dx = med([r["ray"].direction[0] for r in rows])
        dy = med([r["ray"].direction[1] for r in rows])
        dz = med([r["ray"].direction[2] for r in rows])
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dn > 1e-9:
            dx /= dn; dy /= dn; dz /= dn
        return {
            "origin": (ox, oy, oz),
            "direction": (dx, dy, dz),
            "image_landmarks": med_lms("landmarks"),
            "world_landmarks": med_lms("world_landmarks"),
        }

    def palm_sample_count(self, window: float | None = None) -> int:
        window = self.sample_window if window is None else window
        now = time.monotonic()
        with self._lock:
            return sum(1 for r in self._palm_samples if now - r["ts"] <= window)

    # ------------------------------------------------------------------- loop
    def _set_snapshot(self, snap: Snapshot) -> None:
        with self._lock:
            self._snapshot = snap

    def _run(self) -> None:
        tracker = cam = face_guard = None
        try:
            tracker = HandTracker(
                num_hands=2,
                swap_handedness=self.swap_handedness,
                min_detection_confidence=self.min_confidence,
                min_presence_confidence=self.min_confidence,
                min_tracking_confidence=self.min_confidence,
            )
            cam = Camera(self.camera_index, width=self.width, height=self.height, fps=self.fps)
            if self.face_guard_enabled:
                try:
                    face_guard = FaceGuard()
                except FileNotFoundError:
                    face_guard = None

            gate = PointingGate(enter_frames=3, exit_frames=8)
            recognizer = GestureRecognizer()
            ray_filter = self._ray_filter
            landmark_smoother = LandmarkSmoother()
            last_gated_t = -999.0
            last_sel_pos: tuple[float, float] | None = None
            last_hand_seen_t = -999.0
            fps_t0 = time.monotonic()

            while not self._stop.is_set():
                frame = cam.read()
                if frame is None:
                    self._set_snapshot(Snapshot(ts=time.monotonic(), error="camera read failed"))
                    time.sleep(0.05)
                    continue
                now = time.monotonic()
                fh, fw = frame.shape[:2]
                with self._lock:
                    self._actual_size = (fw, fh)

                raw_hands = tracker.process(frame)
                cam_model = CameraModel(fw, fh, self.hfov_deg)
                if face_guard is not None and raw_hands:
                    heads = face_guard.detect_heads(frame, cam_model)
                    filtered = []
                    for h in raw_hands:
                        if heads and face_guard.overlaps(h, heads):
                            # Overlaps the head: keep only if the hand is
                            # clearly in front of the face (depth check).
                            ray_guess = compute_ray_from_landmarks(
                                h.landmarks, h.world_landmarks, cam_model
                            )
                            hand_depth = ray_guess.origin[2] if ray_guess is not None else None
                            if face_guard.is_face_hand(h, heads, hand_depth):
                                continue
                        filtered.append(h)
                    hands = filtered
                else:
                    hands = list(raw_hands)

                hand: HandObservation | None = None
                for h in hands:
                    if self.wanted_hand is None or h.handedness == self.wanted_hand:
                        hand = h
                        break
                if (hand is None and self.wanted_hand is not None
                        and last_sel_pos is not None and hands):
                    best, best_d = None, 1e9
                    for h in hands:
                        wx, wy = h.landmarks[0][0], h.landmarks[0][1]
                        d = math.hypot(wx - last_sel_pos[0], wy - last_sel_pos[1])
                        if d < best_d:
                            best, best_d = h, d
                    if best is not None and best_d <= 0.25:
                        hand = best
                if hand is not None:
                    last_sel_pos = (hand.landmarks[0][0], hand.landmarks[0][1])
                    last_hand_seen_t = now
                elif not hands or now - last_hand_seen_t > 0.5:
                    last_sel_pos = None

                if hand is not None:
                    raw_hand = hand
                    hand = landmark_smoother.update(raw_hand, now)
                    state = analyze_pointing(hand, pose="index")
                    gated = gate.update(state)
                    gout = recognizer.update(now, hand)
                    pose = gout.pose
                    palm_ray = palm_center_ray(hand.landmarks, cam_model)
                    # Palm detection is disabled for now; only finger pointing is used.
                    palm_facing_ray = None
                    gesture_event = gout.event
                    if gesture_event is not None:
                        self._event_id += 1
                    ray = None
                    if gated and state.pointing:
                        last_gated_t = now
                        raw_ray = compute_hand_ray(hand, cam_model)
                        if raw_ray is not None:
                            ray = ray_filter.update(raw_ray, now)
                        elif ray_filter.last is not None and now - last_gated_t < 0.30:
                            ray = ray_filter.last
                    else:
                        if now - last_gated_t > 0.25:
                            ray_filter.reset()
                    snap = Snapshot(
                        ts=now,
                        hand_present=True,
                        hand_label=hand.handedness,
                        pointing=gated,
                        raw_pointing=state.pointing,
                        fingertip=state.fingertip,
                        state=state,
                        pose=pose,
                        ray=ray,
                        frame_bgr=frame,
                        hands=[(h.handedness,
                                hand.landmarks if h is raw_hand else h.landmarks)
                               for h in hands],
                        palm_ray=palm_ray,
                        palm_facing_ray=palm_facing_ray,
                        intent=gout.intent,
                        gesture_event=gesture_event,
                        event_id=self._event_id,
                    )
                    if gated and ray is not None and hand.world_landmarks:
                        with self._lock:
                            self._samples.append({
                                "ts": now,
                                "fingertip": state.fingertip,
                                "ray": ray,
                                "landmarks": list(hand.landmarks),
                                "world_landmarks": list(hand.world_landmarks),
                            })
                else:
                    reset_event = None
                    if now - last_hand_seen_t > 0.5:
                        gate.reset()
                        ray_filter.reset()
                        landmark_smoother.reset()
                        reset_event = recognizer.reset()
                        if reset_event is not None:
                            self._event_id += 1
                    snap = Snapshot(
                        ts=now, hand_present=False, frame_bgr=frame,
                        hands=[(h.handedness, h.landmarks) for h in hands],
                        intent=recognizer.intent,
                        gesture_event=reset_event,
                        event_id=self._event_id,
                    )

                with self._lock:
                    cutoff = now - self.sample_window
                    while self._samples and self._samples[0]["ts"] < cutoff:
                        self._samples.popleft()
                    while self._palm_samples and self._palm_samples[0]["ts"] < cutoff:
                        self._palm_samples.popleft()
                self._set_snapshot(snap)

                self._frame_count += 1
                if now - fps_t0 >= 0.5:
                    with self._lock:
                        self._fps_estimate = self._frame_count / (now - fps_t0)
                    self._frame_count = 0
                    fps_t0 = now
        except Exception as exc:  # pragma: no cover - surface in UI
            self._set_snapshot(Snapshot(ts=time.monotonic(), error=f"tracker error: {exc}"))
        finally:
            if tracker is not None:
                tracker.close()
            if cam is not None:
                cam.close()
            if face_guard is not None:
                face_guard.close()
