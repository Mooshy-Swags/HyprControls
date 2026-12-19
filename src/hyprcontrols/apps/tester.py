"""Pointing tester: live crosshair showing where the calibration thinks you point."""

from __future__ import annotations

import argparse
import math
import sys
import time

from ..calibration.model import CalibrationProfile, Prediction, default_profile_path
from ..vision.live import LiveTracker
from ..hypr.monitors import Monitor, get_monitors
from ..ui.overlay import (OverlayWindow, draw_camera_preview, draw_centered_text,
                          draw_crosshair, draw_panel)

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QApplication


class PointSmoother:
    """Adaptive screen-space smoother: heavy damping for jitter, responsive
    for real motion. Resets on monitor change or after a gap."""

    def __init__(self, min_alpha: float = 0.04, max_alpha: float = 0.80,
                 scale_px: float = 60.0, deadzone_px: float = 2.0,
                 reset_gap: float = 0.35) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.scale_px = scale_px
        self.deadzone_px = deadzone_px
        self.reset_gap = reset_gap
        self.monitor: str | None = None
        self.pos: tuple[float, float] | None = None
        self.last_t = 0.0

    def reset(self) -> None:
        self.monitor = None
        self.pos = None
        self.last_t = 0.0

    def update(self, now: float, monitor: str, x: float, y: float) -> tuple[float, float]:
        if (self.pos is None or self.monitor != monitor
                or now - self.last_t > self.reset_gap or now < self.last_t):
            self.monitor = monitor
            self.pos = (x, y)
            self.last_t = now
            return x, y
        px, py = self.pos
        dx, dy = x - px, y - py
        dist = math.hypot(dx, dy)
        if dist < self.deadzone_px:
            alpha = self.min_alpha
        else:
            alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * min(
                1.0, dist / self.scale_px
            )
        dt = max(now - self.last_t, 1e-3)
        alpha = 1.0 - (1.0 - alpha) ** (dt / (1.0 / 30.0))
        px += alpha * dx
        py += alpha * dy
        self.pos = (px, py)
        self.last_t = now
        return px, py


class TesterController:
    def __init__(self, profile: CalibrationProfile, tracker: LiveTracker,
                 monitors: list[Monitor], mode: str = "finger") -> None:
        self.profile = profile
        self.tracker = tracker
        self.mode = mode  # 'finger' or 'palm'
        self.hfov_deg = float(profile.camera.get("hfov_deg", 60.0))
        self.monitors = monitors
        self.prediction: Prediction | None = None
        self.predicted_at = 0.0
        self.snapshot_ts = 0.0
        self.windows: list[TesterWindow] = []
        self.warnings: list[str] = []
        self.smoother = PointSmoother()
        self.mon_by_name = {m.name: m for m in profile.monitors}

        by_name = {m.name: m for m in monitors}
        for pm in profile.monitors:
            cm = by_name.get(pm.name)
            if cm is None:
                self.warnings.append(f"calibrated monitor {pm.name} is not connected")
            elif (cm.x, cm.y, cm.w, cm.h) != (pm.x, pm.y, pm.w, pm.h):
                self.warnings.append(
                    f"{pm.name} layout changed since calibration "
                    f"({pm.x},{pm.y} {pm.w}x{pm.h} -> {cm.x},{cm.y} {cm.w}x{cm.h})"
                )
        for m in monitors:
            if all(pm.name != m.name for pm in profile.monitors):
                self.warnings.append(f"monitor {m.name} has no calibration")

    def poll(self) -> None:
        snap = self.tracker.latest()
        self.snapshot_ts = snap.ts
        active = False
        ray = None
        if self.mode == "palm":
            if (snap.hand_present and snap.palm_facing_ray is not None
                    and snap.pose is not None and snap.pose.pose == "open_palm"):
                active = True
                ray = snap.palm_facing_ray
        else:
            if snap.hand_present and snap.pointing and snap.ray is not None:
                active = True
                ray = snap.ray
        if active and ray is not None:
            try:
                raw = self.profile.predict(ray.origin, ray.direction, mode=self.mode)
                sx, sy = self.smoother.update(snap.ts, raw.monitor, raw.local_px[0], raw.local_px[1])
                mc = self.mon_by_name.get(raw.monitor)
                if mc is not None:
                    self.prediction = Prediction(
                        monitor=raw.monitor,
                        local_norm=(sx / mc.w, sy / mc.h),
                        local_px=(sx, sy),
                        global_px=(mc.x + sx, mc.y + sy),
                        inside=raw.inside,
                        margin=raw.margin,
                        ray_t=raw.ray_t,
                    )
                else:
                    self.prediction = raw
                self.predicted_at = snap.ts
            except Exception as exc:
                self.warnings = [w for w in self.warnings if not w.startswith("predict error")]
                self.warnings.append(f"predict error: {exc}")
        else:
            # keep prediction briefly to avoid flicker, then clear
            if time.monotonic() - self.predicted_at > 0.50:
                self.prediction = None
                self.smoother.reset()

    def status_lines(self, monitor_name: str) -> list[str]:
        snap = self.tracker.latest()
        lines = [f"HyprControls {self.mode} tester  |  {monitor_name}"]
        if snap.error:
            lines.append(f"tracker error: {snap.error}")
        elif snap.hand_present and snap.pose is not None:
            label = snap.pose.label
            if self.mode == "palm":
                active = (label == "open_palm" and snap.palm_facing_ray is not None)
                lines.append(f"hand: {snap.hand_label}  pose: {label}  "
                             f"palm facing: {'YES' if active else 'no'}")
                if snap.palm_facing_ray is not None:
                    d = snap.palm_facing_ray.direction
                    o = snap.palm_facing_ray.origin
                    lines.append(f"palm ray: o=({o[0]:+.2f},{o[1]:+.2f},{o[2]:+.2f}) "
                                 f"d=({d[0]:+.2f},{d[1]:+.2f},{d[2]:+.2f})")
            else:
                lines.append(f"hand: {snap.hand_label}  pose: {label}  "
                             f"pointing: {'YES' if snap.pointing else 'no'}")
        else:
            lines.append("hand: not detected")
        if self.prediction is None:
            wait = "open palm facing target" if self.mode == "palm" else "pointing pose"
            lines.append(f"prediction: waiting for {wait}...")
        else:
            pr = self.prediction
            lines.append(f"predicted monitor: {pr.monitor}  "
                         f"{'(inside)' if pr.inside else '(outside)'}")
            lines.append(f"local px: ({pr.local_px[0]:.0f}, {pr.local_px[1]:.0f})   "
                         f"global: ({pr.global_px[0]:.0f}, {pr.global_px[1]:.0f})   "
                         f"t={pr.ray_t:.2f}m")
            lines.append(f"handedness/calibration: {self.profile.hand} hand")
        lines.append(f"fps: {self.tracker.fps_estimate:.0f}   samples: {self.tracker.sample_count()}")
        for wmsg in self.warnings:
            lines.append(f"WARNING: {wmsg}")
        lines.append("ESC / Q = quit")
        return lines


class TesterWindow(OverlayWindow):
    def __init__(self, monitor: Monitor, controller: TesterController) -> None:
        super().__init__(monitor, f"HyprControls Tester [{monitor.name}]")
        self.controller = controller

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            QApplication.instance().quit()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(6, 12, 16))

        # Subtle grid every 100 logical px for visual reference.
        p.setPen(QPen(QColor(24, 36, 44), 1))
        for x in range(0, w, 100):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, 100):
            p.drawLine(0, y, w, y)

        ctrl = self.controller
        mon = self.monitor
        lines = ctrl.status_lines(mon.name)
        draw_panel(p, 12, 12, lines, font_size=14)

        pr = ctrl.prediction
        if pr is not None and pr.monitor == mon.name:
            px, py = pr.local_px
            cx = min(max(px, 0), w - 1)
            cy = min(max(py, 0), h - 1)
            draw_crosshair(p, cx, cy, radius=24, color=QColor(80, 255, 120))
            label = f"{mon.name}  local=({px:.0f},{py:.0f})  global=({pr.global_px[0]:.0f},{pr.global_px[1]:.0f})"
            draw_centered_text(p, label, w // 2, 90, 18, QColor(80, 255, 120))
            if not pr.inside:
                draw_centered_text(p, "intersection is outside the monitor bounds", w // 2, 122, 14,
                                   QColor(255, 180, 60))
        elif pr is not None:
            draw_centered_text(p, f"Predicted on {pr.monitor}", w // 2, 80, 16,
                               QColor(130, 140, 150))
        else:
            draw_centered_text(p, "Waiting for pointing pose...", w // 2, h - 70, 15,
                               QColor(130, 140, 150))

        snap = ctrl.tracker.latest()
        pw = min(360, max(220, w // 4))
        ph = int(pw * 9 / 16) + 22
        draw_camera_preview(p, snap.frame_bgr, snap.hands, snap.hand_label,
                             x=w - 12 - pw, y=12, width=pw, height=ph,
                             palm_ray=snap.palm_facing_ray,
                             hfov_deg=ctrl.hfov_deg)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HyprControls pointing tester")
    parser.add_argument("--profile", default=str(default_profile_path()),
                        help="calibration profile JSON path")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hand", choices=["right", "left"], default=None,
                        help="override calibration hand (default: profile's hand)")
    parser.add_argument("--swap-handedness", action="store_true")
    parser.add_argument("--no-face-guard", action="store_true")
    parser.add_argument("--fov", type=float, default=None,
                        help="override calibration's horizontal webcam FOV in degrees")
    args = parser.parse_args(argv)

    try:
        profile = CalibrationProfile.load(args.profile)
    except Exception as exc:
        print(f"Could not load calibration profile {args.profile}: {exc}", file=sys.stderr)
        print("Run `hyprcontrols-calibrate` first.", file=sys.stderr)
        sys.exit(1)
    try:
        monitors = get_monitors()
    except Exception as exc:
        print(f"Could not query Hyprland monitors: {exc}", file=sys.stderr)
        sys.exit(1)

    hand = (args.hand or profile.hand).lower()
    if hand not in ("right", "left"):
        hand = "right"
    hfov = args.fov if args.fov is not None else float(profile.camera.get("hfov_deg", 60.0))

    tracker = LiveTracker(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        hand=hand,
        swap_handedness=args.swap_handedness,
        face_guard=not args.no_face_guard,
        hfov_deg=hfov,
    ).start()

    app = QApplication(sys.argv[:1])
    app.aboutToQuit.connect(tracker.close)

    controller = TesterController(profile, tracker, monitors, mode="finger")
    for m in monitors:
        win = TesterWindow(m, controller)
        controller.windows.append(win)
    for win in controller.windows:
        win.show_on_monitor()
    if controller.windows:
        QTimer.singleShot(400, controller.windows[0].focus)

    print(f"Finger tester using profile {args.profile} (hand={hand}, "
          f"fov={hfov:.1f}deg, created={profile.created}, "
          f"monitors={[m.name for m in profile.monitors]})")
    for wmsg in controller.warnings:
        print(f"WARNING: {wmsg}")

    def tick() -> None:
        controller.poll()
        for win in controller.windows:
            win.update()

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(33)
    app.exec()
    timer.stop()
    tracker.close()


if __name__ == "__main__":
    main()
