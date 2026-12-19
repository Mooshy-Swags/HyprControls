"""P1.0 tracker/debug spike: camera -> landmarks -> pointing-pose debug view."""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from ..vision.capture import Camera, DEFAULT_CAMERA
from ..vision.gestures import GestureRecognizer, classify_pose
from ..vision.pointing import POINTING_POSES, PointingGate, analyze_pointing
from ..vision.tracker import FaceGuard, HAND_CONNECTIONS, HandTracker, hand_plausibility

INDEX_TIP = 8
INDEX_MCP = 5


def _mirror_x(x: float) -> float:
    return 1.0 - x


def _text_panel(display, lines, x=8, y=8, scale=0.52, line_h=20):
    """Draw lines of white text on a translucent dark panel (single pass)."""
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(max(lines, key=len), font, scale, 1)
    pad = 8
    x2 = min(display.shape[1] - 1, x + tw + 2 * pad)
    y2 = min(display.shape[0] - 1, y + len(lines) * line_h + 2 * pad)
    if x2 <= x or y2 <= y:
        return
    roi = display[y:y2, x:x2]
    cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, roi)
    for i, line in enumerate(lines):
        cv2.putText(display, line, (x + pad, y + pad + th + i * line_h), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _draw_hand(display, hand, mirror_display: bool, color, highlight: bool = False):
    h, w = display.shape[:2]

    def to_px(lm_xy):
        x, y = lm_xy[0], lm_xy[1]
        if mirror_display:
            x = _mirror_x(x)
        return int(x * w), int(y * h)

    pts = [to_px(lm) for lm in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(display, pts[a], pts[b], color, 2 if highlight else 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        c = (0, 255, 255) if (highlight and i in (5, 8)) else color
        cv2.circle(display, p, 3, c, -1, cv2.LINE_AA)
    return pts


def _describe_hand(h, state) -> str:
    wd = state.world_direction
    angles = {k: round(v) for k, v in state.finger_angles.items()}
    hp = classify_pose(h)
    return (
        f"{h.handedness}(raw={h.raw_handedness},score={h.handedness_score:.2f}) "
        f"pose={hp.label} spread={hp.spread:.2f} "
        f"pointing={state.pointing} angles={angles} idx_reach={state.index_reach:.2f} "
        f"palm_tilt={state.palm_tilt_deg:.0f} "
        f"world_dir=({wd[0]:+.2f},{wd[1]:+.2f},{wd[2]:+.2f}) "
        f"inv_depth={state.inv_depth_proxy:.2f} "
        f"tip=({state.fingertip[0]:.3f},{state.fingertip[1]:.3f}) "
        f"dir=({state.direction[0]:+.2f},{state.direction[1]:+.2f}) "
        f"hand_scale={state.hand_scale:.3f} world_scale={state.world_hand_scale:.3f} "
        f"tip_z={state.tip_z_delta:+.3f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hand tracking debug view (P1.0)")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA)
    parser.add_argument("--width", type=int, default=640, help="capture width (default 640)")
    parser.add_argument("--height", type=int, default=480, help="capture height (default 480)")
    parser.add_argument("--fps", type=int, default=30, help="capture fps (default 30)")
    parser.add_argument("--hand", choices=["right", "left", "any"], default="right",
                        help="which physical hand is the pointing hand (default: right)")
    parser.add_argument("--max-hands", type=int, default=2,
                        help="max hands to detect per frame (default 2)")
    parser.add_argument("--point-pose", choices=POINTING_POSES, default="index",
                        help="pointing gesture definition (default: index extended, others not)")
    parser.add_argument("--no-mirror", action="store_true",
                        help="show raw camera view instead of mirrored selfie view")
    parser.add_argument("--swap-handedness", action="store_true",
                        help="swap MediaPipe's Left/Right labels")
    parser.add_argument("--image-mode", action="store_true",
                        help="run tracker in IMAGE mode instead of VIDEO tracking mode")
    parser.add_argument("--min-det", type=float, default=0.5,
                        help="min hand detection confidence (default 0.5)")
    parser.add_argument("--min-presence", type=float, default=0.5,
                        help="min hand presence confidence (default 0.5)")
    parser.add_argument("--min-tracking", type=float, default=0.5,
                        help="min hand tracking confidence (default 0.5)")
    parser.add_argument("--plausibility", action="store_true",
                        help="enable geometry plausibility filter (off by default: it can reject real hands at odd angles)")
    parser.add_argument("--no-face-guard", action="store_true",
                        help="disable rejecting 'hand' detections that overlap a detected face")
    parser.add_argument("--idle-fps", type=float, default=0.0,
                        help="tracker poll rate when no hand is visible; 0 = disabled (default)")
    parser.add_argument("--log", default="/tmp/hyprcontrols-spike.log",
                        help="log file path (default /tmp/hyprcontrols-spike.log)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="also print detection lines to the terminal")
    args = parser.parse_args(argv)

    idle_period = 1.0 / args.idle_fps if args.idle_fps > 0 else 0.0
    mirror_display = not args.no_mirror
    wanted_hand = {"right": "Right", "left": "Left", "any": None}[args.hand]

    log_f = open(args.log, "w", buffering=1)  # line-buffered

    def log(msg: str) -> None:
        log_f.write(f"{datetime.now().strftime('%H:%M:%S.%f')[:-3]} {msg}\n")

    log(f"--- HyprControls tracker spike start | argv={argv} | args={vars(args)}")

    face_guard = None
    if not args.no_face_guard:
        try:
            face_guard = FaceGuard()
        except FileNotFoundError as exc:
            print(f"Face guard disabled: {exc}")
            log(f"face guard unavailable: {exc}")

    with HandTracker(
        num_hands=args.max_hands,
        swap_handedness=args.swap_handedness,
        image_mode=args.image_mode,
        min_detection_confidence=args.min_det,
        min_presence_confidence=args.min_presence,
        min_tracking_confidence=args.min_tracking,
    ) as tracker, Camera(args.camera, width=args.width, height=args.height, fps=args.fps) as cam:
        frame_times: list[float] = []
        infer_times: list[float] = []
        last_pose = "NO HAND"
        last_pointing = False
        frames = 0
        t_start = time.perf_counter()
        active = False
        next_idle_detect = 0.0
        last_console_t = -1.0
        last_log_t = -1.0
        last_sel_pos: tuple[float, float] | None = None
        last_hand_seen_t = -999.0
        gate = PointingGate()
        recognizer = GestureRecognizer()
        last_event = ""
        last_event_t = 0.0
        event_history: deque[str] = deque(maxlen=6)

        print(f"Debug window: q/ESC to quit. Pointing hand: {args.hand}. Log: {args.log}")
        while True:
            frame = cam.read()
            if frame is None:
                print("Camera read failed")
                log("camera read failed")
                break
            brightness = float(frame.mean())
            now = time.perf_counter()

            # Idle backoff (disabled by default in the spike; reserved for the
            # final daemon). Preview always runs every frame.
            do_detect = active or not idle_period or now >= next_idle_detect
            hands = []
            rejected = []
            states = {}
            if do_detect:
                t0 = time.perf_counter()
                raw_hands = tracker.process(frame)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                infer_times.append(infer_ms)

                face_boxes = face_guard.detect_boxes(frame) if face_guard else []
                for h in raw_hands:
                    if face_guard is not None and face_guard.is_face(h, face_boxes):
                        rejected.append((h, "face"))
                        continue
                    ok, reason = hand_plausibility(h) if args.plausibility else (True, "ok")
                    (hands if ok else rejected).append((h, reason))
                hands = [h for h, _ in hands]
                states = {id(h): analyze_pointing(h, pose=args.point_pose) for h in hands}

                # Select the pointing hand. MediaPipe's handedness label can
                # flip for a frame or two when the hand closes into a fist, so
                # if no hand matches the wanted label, keep tracking the hand
                # nearest the previously selected wrist position instead.
                hand = None
                for h in hands:
                    if wanted_hand is None or h.handedness == wanted_hand:
                        hand = h
                        break
                if hand is None and wanted_hand is not None and last_sel_pos is not None and hands:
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
                elif now - last_hand_seen_t > 0.5:
                    last_sel_pos = None
                active = len(hands) > 0
                next_idle_detect = 0.0 if active else now + idle_period
            else:
                hand = None

            # Periodic log + optional console line (independent of -v).
            if do_detect and (now - last_log_t >= 0.25 or args.verbose and now - last_console_t >= 0.5):
                if hand is None:
                    sel = "none"
                elif wanted_hand is not None and hand.handedness != wanted_hand:
                    sel = f"{wanted_hand}(continuity:{hand.handedness})"
                else:
                    sel = hand.handedness
                parts = [f"selected={sel}"]
                for h in hands:
                    parts.append("ACCEPT " + _describe_hand(h, states[id(h)]))
                for h, reason in rejected:
                    parts.append(
                        f"REJECT({reason}) {h.handedness}(raw={h.raw_handedness},"
                        f"score={h.handedness_score:.2f})"
                    )
                if not hands and not rejected:
                    parts.append("no hands")
                line = " | ".join(parts) + f" | luma={brightness:.0f}"
                if now - last_log_t >= 0.25:
                    last_log_t = now
                    log(line)
                if args.verbose and now - last_console_t >= 0.5:
                    last_console_t = now
                    print(line)
            if not do_detect and now - last_log_t >= 1.0:
                last_log_t = now
                log(f"tracker idle-skip | luma={brightness:.0f}")

            display = cv2.flip(frame, 1) if mirror_display else frame.copy()
            h, w = display.shape[:2]

            # Draw rejected detections in red with reason.
            for other, reason in rejected:
                _draw_hand(display, other, mirror_display, (0, 0, 180), highlight=False)
                p = other.landmarks[0]
                lx = _mirror_x(p[0]) if mirror_display else p[0]
                cv2.putText(display, f"rejected:{reason}", (int(lx * w), int(p[1] * h) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1, cv2.LINE_AA)

            # Draw all other accepted hands in grey with their physical label.
            for other in hands:
                if other is hand:
                    continue
                _draw_hand(display, other, mirror_display, (130, 130, 130), highlight=False)
                p = other.landmarks[0]
                lx = _mirror_x(p[0]) if mirror_display else p[0]
                cv2.putText(display, f"{other.handedness} (ignored)",
                            (int(lx * w), int(p[1] * h) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

            if hand is not None:
                state = states[id(hand)]
                gated = gate.update(state)
                gout = recognizer.update(now, hand)
                hp = gout.pose
                if gout.event is not None:
                    last_event = gout.event
                    last_event_t = now
                    event_line = (f"EVENT {gout.event.upper()} pose={hp.label} "
                                  f"spread={hp.spread:.2f} palm_tilt={hp.palm_tilt_deg:.0f}")
                    log(event_line)
                    print(event_line)
                    event_history.append(f"{datetime.now().strftime('%H:%M:%S')}  {gout.event.upper()}")
                event_tag = ""
                if last_event:
                    age = now - last_event_t
                    event_tag = f" last_event={last_event}" + ("" if age < 1.5 else f" ({age:.0f}s ago)")
                last_pointing = gated
                last_pose = (
                    f"POINTING ({hand.handedness})" if gated
                    else f"HAND ({hand.handedness}) pose={hp.label} intent={gout.intent}"
                )

                pts = _draw_hand(display, hand, mirror_display, (0, 200, 0), highlight=True)

                # Fingertip + pointing direction arrow.
                tip_px = pts[INDEX_TIP]
                base_px = pts[INDEX_MCP]
                cv2.circle(display, tip_px, 8, (0, 0, 255) if gated else (120, 120, 120), 2)
                if gated:
                    dx, dy = state.direction
                    if mirror_display:
                        dx = -dx
                    scale = 90
                    end = (int(tip_px[0] + dx * scale), int(tip_px[1] + dy * scale))
                    cv2.arrowedLine(display, tip_px, end, (255, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(display, base_px, 4, (255, 255, 0), -1)

                # Feature readout.
                lines = [
                    f"hand={hand.handedness} raw={hand.raw_handedness} ({hand.handedness_score:.2f}) "
                    f"pose={hp.label} intent={gout.intent} spread={hp.spread:.2f}{event_tag}",
                    f"angles({state.angle_source}): th={state.finger_angles['thumb']:.0f} "
                    f"idx={state.finger_angles['index']:.0f} "
                    f"mid={state.finger_angles['middle']:.0f} "
                    f"ring={state.finger_angles['ring']:.0f} "
                    f"pnk={state.finger_angles['pinky']:.0f} "
                    f"palm_tilt={state.palm_tilt_deg:.0f}deg reach={state.index_reach:.2f} "
                    f"raw={state.pointing}",
                    f"tip=({state.fingertip[0]:.3f},{state.fingertip[1]:.3f}) "
                    f"dir=({state.direction[0]:+.2f},{state.direction[1]:+.2f})",
                    f"hand_scale={state.hand_scale:.3f} "
                    f"world_dir=({state.world_direction[0]:+.2f},"
                    f"{state.world_direction[1]:+.2f},{state.world_direction[2]:+.2f})",
                    f"world_scale={state.world_hand_scale:.3f} "
                    f"inv_depth={state.inv_depth_proxy:.2f} "
                    f"tip_z={state.tip_z_delta:+.3f}",
                ]
                _text_panel(display, lines, x=8, y=8)
            else:
                # Brief dropouts (motion blur, a frame lost while closing or
                # opening the hand) must not wipe the gesture state; only reset
                # after the hand has been gone for a short while.
                if now - last_hand_seen_t > 0.5:
                    gate.reset()
                    ev = recognizer.reset()
                    if ev is not None:
                        last_event = ev
                        last_event_t = now
                        event_line = f"EVENT {ev.upper()} pose=lost (hand gone)"
                        log(event_line)
                        print(event_line)
                        event_history.append(f"{datetime.now().strftime('%H:%M:%S')}  {ev.upper()}")
                last_pose = "NO HAND" if not hands else "HAND FILTERED OUT"
                if hands and wanted_hand is not None:
                    last_pose = f"NO {wanted_hand.upper()} HAND (saw {hands[0].handedness})"

            # FPS + latency overlay.
            frames += 1
            frame_times.append(now)
            if len(frame_times) > 30:
                frame_times.pop(0)
            if len(infer_times) > 30:
                infer_times.pop(0)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0
            avg_infer = sum(infer_times) / len(infer_times)
            state_tag = (" [idle backoff: tracker off]" if not do_detect
                         else (f" [idle {args.idle_fps:g}Hz]" if not active and idle_period else ""))
            status = (f"{last_pose}  |  {w}x{h}  fps={fps:4.1f}  infer={avg_infer:4.1f}ms  "
                      f"luma={brightness:3.0f}{state_tag}")
            _text_panel(display, [status], x=8, y=h - 38, scale=0.52, line_h=20)
            if event_history:
                ev_lines = ["EVENT LOG (newest last):"] + list(event_history)
                ev_h = len(ev_lines) * 20 + 16
                _text_panel(display, ev_lines, x=8, y=h - 38 - ev_h - 6, scale=0.52, line_h=20)

            cv2.imshow("HyprControls - tracker spike", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

        elapsed = time.perf_counter() - t_start
        summary = (f"frames={frames} elapsed={elapsed:.1f}s avg_fps={frames / max(elapsed, 1e-6):.1f} "
                   f"avg_infer={sum(infer_times) / max(len(infer_times), 1):.1f}ms")
        print(summary)
        log("--- end " + summary)
        log_f.close()
        if face_guard is not None:
            face_guard.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
