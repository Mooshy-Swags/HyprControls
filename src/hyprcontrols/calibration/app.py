"""Point calibration app: point at target markers on real monitors, press Space.

Flow: each monitor shows an N x N grid of targets. Point with the right index
finger at the highlighted target and press SPACE to capture the fingertip
sample. Backspace undoes the previous target, Esc quits. When all targets are
captured, per-monitor homographies are fitted and saved to a profile file.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .model import CalibrationProfile, build_profile, default_profile_path, make_grid
from ..vision.live import LiveTracker
from ..hypr.monitors import Monitor, get_monitors
from ..ui.overlay import (
    OverlayWindow,
    draw_camera_preview,
    draw_centered_text,
    draw_panel,
)

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QApplication


class CalibrationController:
    def __init__(self, monitors: list[Monitor], grid_n: int, margin: float,
                 tracker: LiveTracker, profile_path: str, hand: str,
                 camera_info: dict, readings_per_target: int = 3,
                 mode: str = "finger",
                 existing_profile: CalibrationProfile | None = None) -> None:
        self.monitors = monitors
        self.mode = mode  # 'finger' or 'palm'
        self.tracker = tracker
        self.profile_path = profile_path
        self.hand = hand
        self.camera_info = camera_info
        self.grid_by_monitor: dict[str, list[tuple[float, float]]] = {
            m.name: make_grid(grid_n, margin) for m in monitors
        }
        self.targets: list[tuple[Monitor, float, float]] = [
            (m, u, v) for m in monitors for (u, v) in self.grid_by_monitor[m.name]
        ]
        self.readings = readings_per_target
        self.target_index = 0
        self.reading_index = 0
        self.samples_by_monitor: dict[str, list[dict]] = {m.name: [] for m in monitors}
        self.skipped_targets: list[dict] = []
        self.done = False
        self.profile: CalibrationProfile | None = None
        self.save_path: str = ""
        self.fit_error: str | None = None
        self.message = ""
        self.message_until = 0.0
        self.windows: list[CalibrationWindow] = []
        # Selective re-calibration state.
        self.existing_profile = existing_profile
        self.selecting = False
        self.calibrating_single = False
        self.highlight_idx = 0
        self._target_backup: list[dict] = []
        self._backup_monitor: str | None = None
        if existing_profile is not None and existing_profile.monitors and mode == "finger":
            for mc in existing_profile.monitors:
                if mc.name in self.samples_by_monitor:
                    self.samples_by_monitor[mc.name] = [dict(x) for x in mc.samples]
            if any(self.samples_by_monitor.values()):
                self.selecting = True

    def set_message(self, msg: str, seconds: float = 2.0) -> None:
        self.message = msg
        self.message_until = time.monotonic() + seconds

    def current_target(self) -> tuple[Monitor, float, float] | None:
        if self.done or self.selecting or self.target_index >= len(self.targets):
            return None
        return self.targets[self.target_index]

    @staticmethod
    def _key(u: float, v: float) -> tuple[float, float]:
        return (round(u, 6), round(v, 6))

    def target_reading_count(self, idx: int) -> int:
        m, u, v = self.targets[idx]
        key = self._key(u, v)
        return sum(1 for s in self.samples_by_monitor[m.name]
                   if self._key(s["target_norm"][0], s["target_norm"][1]) == key)

    def start_target(self, idx: int) -> None:
        if self.done or idx < 0 or idx >= len(self.targets):
            return
        self.selecting = False
        self.calibrating_single = True
        self.target_index = idx
        self.reading_index = 0
        self.highlight_idx = idx
        self.fit_error = None
        m, u, v = self.targets[idx]
        key = self._key(u, v)
        old = [s for s in self.samples_by_monitor[m.name]
               if self._key(s["target_norm"][0], s["target_norm"][1]) == key]
        self._target_backup = [dict(x) for x in old]
        self._backup_monitor = m.name
        self.samples_by_monitor[m.name] = [
            s for s in self.samples_by_monitor[m.name]
            if self._key(s["target_norm"][0], s["target_norm"][1]) != key
        ]
        self.set_message(f"Recalibrating {m.name} target — point and press SPACE (ESC cancels)")

    def cancel_single(self) -> bool:
        if not self.calibrating_single:
            return False
        if self._backup_monitor is not None:
            self.samples_by_monitor[self._backup_monitor].extend(self._target_backup)
        self._target_backup = []
        self._backup_monitor = None
        self.calibrating_single = False
        self.selecting = True
        self.reading_index = 0
        self.set_message("Cancelled recalibration; previous readings kept")
        return True

    def start_fresh_all(self) -> None:
        self.samples_by_monitor = {m.name: [] for m in self.monitors}
        self.skipped_targets = []
        self.selecting = False
        self.calibrating_single = False
        self.target_index = 0
        self.reading_index = 0
        self.done = False
        self.fit_error = None
        self.set_message("Recalibrating all targets from scratch")

    def highlight_move(self, delta: int) -> None:
        if self.targets:
            self.highlight_idx = (self.highlight_idx + delta) % len(self.targets)

    def on_space(self) -> None:
        if self.done:
            return
        target = self.current_target()
        if target is None:
            return
        m, u, v = target
        if self.mode == "palm":
            sample = self.tracker.median_palm_ray_sample()
            if sample is None:
                self.set_message("No palm-ray sample — hold your OPEN PALM facing the target, then press SPACE")
                return
        else:
            sample = self.tracker.median_ray_sample()
            if sample is None:
                self.set_message("No pointing ray sample — point with your index finger, then press SPACE")
                return
        self.samples_by_monitor[m.name].append({
            "target_norm": [u, v],
            "target_px": [u * m.w, v * m.h],
            "reading_index": self.reading_index,
            "ray_origin": list(sample["origin"]),
            "ray_direction": list(sample["direction"]),
            "fingertip": list(sample.get("fingertip", (0.0, 0.0))),
            "image_landmarks": [list(p) for p in sample.get("image_landmarks", [])],
            "world_landmarks": [list(p) for p in sample.get("world_landmarks", [])],
        })
        self.reading_index += 1
        if self.reading_index >= self.readings:
            self.reading_index = 0
            if self.calibrating_single:
                self.finish_single_target()
                return
            self.target_index += 1
        self.set_message(
            f"Captured {m.name} target {self.target_index + 1}"
            f" reading {self.reading_index if self.reading_index > 0 else self.readings}/{self.readings}",
            1.0,
        )
        if self.target_index >= len(self.targets):
            self.finish()

    def _undo_last(self) -> bool:
        if self.calibrating_single:
            if self.reading_index == 0:
                return False
            self.reading_index -= 1
            m = self.targets[self.target_index][0]
            if self.samples_by_monitor[m.name]:
                self.samples_by_monitor[m.name].pop()
            return True
        if self.target_index >= len(self.targets):
            self.target_index = len(self.targets) - 1
            self.reading_index = self.readings - 1
        elif self.reading_index > 0:
            self.reading_index -= 1
        elif self.target_index > 0:
            self.target_index -= 1
            self.reading_index = self.readings - 1
        else:
            return False
        m, _u, _v = self.targets[self.target_index]
        if self.samples_by_monitor[m.name]:
            self.samples_by_monitor[m.name].pop()
        return True

    def on_backspace(self) -> None:
        if self.done:
            return
        if self._undo_last():
            self.set_message("Undid previous reading", 1.5)

    def skip_target(self) -> None:
        """Discard the current target (all its captured readings) and move on."""
        if self.done:
            return
        if self.calibrating_single:
            if self.cancel_single():
                self.set_message("Skipped recalibration; previous readings kept", 1.5)
            return
        target = self.current_target()
        if target is None:
            return
        m, u, v = target
        key = (round(u, 6), round(v, 6))
        lst = self.samples_by_monitor[m.name]
        self.samples_by_monitor[m.name] = [
            s for s in lst
            if (round(s["target_norm"][0], 6), round(s["target_norm"][1], 6)) != key
        ]
        self.skipped_targets.append({"monitor": m.name, "target_norm": [u, v]})
        self.target_index += 1
        self.reading_index = 0
        self.set_message(
            f"Skipped {m.name} target ({len(self.skipped_targets)} skipped total)", 1.5
        )
        if self.target_index >= len(self.targets):
            self.finish()

    def finish_single_target(self) -> None:
        """Rebuild & save the profile using old samples + the recalibrated target."""
        try:
            existing = self.existing_profile
            if existing is None:
                existing = CalibrationProfile.load(self.profile_path)
            cam = dict(existing.camera) if existing is not None and existing.camera else dict(self.camera_info)
            actual = self.tracker.actual_size
            if actual is not None:
                cam["width"], cam["height"] = actual
            profile = build_profile(
                self.monitors,
                self.samples_by_monitor,
                hand=self.hand,
                camera=cam,
                estimate_fov=False,
            )
            if existing is not None and existing.palm_monitors:
                profile.palm_monitors = existing.palm_monitors
            path = profile.save(self.profile_path)
            self.profile = profile
            self.existing_profile = profile
            self.save_path = str(path)
            idx = self.target_index
            self._target_backup = []
            self._backup_monitor = None
            self.calibrating_single = False
            self.selecting = True
            self.highlight_idx = idx
            self.fit_error = None
            errs = "; ".join(f"{mc.name} train {mc.train_error_px:.1f}px / "
                             f"LOO {mc.loo_error_px:.1f}px" for mc in profile.monitors)
            self.set_message(f"Target recalibrated & saved ({path}) — {errs}", 5.0)
            print(f"Target recalibrated & saved to {path}: {errs}")
        except Exception as exc:
            if self._backup_monitor is not None:
                self.samples_by_monitor[self._backup_monitor].extend(self._target_backup)
            self._target_backup = []
            self._backup_monitor = None
            self.calibrating_single = False
            self.selecting = True
            self.reading_index = 0
            self.fit_error = str(exc)
            self.set_message("Target recalibration fit failed — previous readings restored")

    def finish(self) -> None:
        try:
            cam = dict(self.camera_info)
            actual = self.tracker.actual_size
            if actual is not None:
                cam["width"], cam["height"] = actual
            existing = None
            try:
                existing = CalibrationProfile.load(self.profile_path)
            except Exception:
                existing = None
            if self.mode == "palm":
                if existing is None or not existing.monitors:
                    raise ValueError(
                        "palm calibration needs an existing finger calibration profile; "
                        "run finger calibration (--mode finger) first"
                    )
                palm_prof = build_profile(
                    self.monitors,
                    self.samples_by_monitor,
                    hand=self.hand,
                    camera=existing.camera or cam,
                    estimate_fov=False,
                )
                existing.palm_monitors = palm_prof.monitors
                profile = existing
                fitted = profile.palm_monitors
            else:
                profile = build_profile(
                    self.monitors,
                    self.samples_by_monitor,
                    hand=self.hand,
                    camera=cam,
                )
                # Preserve existing palm calibration, if any.
                if existing is not None and existing.palm_monitors:
                    profile.palm_monitors = existing.palm_monitors
                fitted = profile.monitors
            path = profile.save(self.profile_path)
            self.profile = profile
            self.save_path = str(path)
            self.done = True
            print(f"{self.mode.capitalize()} calibration saved to {path}")
            for mc in fitted:
                print(f"  {mc.name}: train error {mc.train_error_px:.1f}px, "
                      f"leave-one-out {mc.loo_error_px:.1f}px, "
                      f"plane RMS {mc.plane_rms_m * 1000:.1f}mm ({len(mc.samples)} readings)")
        except Exception as exc:
            self.fit_error = str(exc)
            # Drop the last capture and return to that reading so the user can
            # redo it (the fit did not succeed).
            self._undo_last()
            self.set_message("Calibration fit failed — redo the reading, or press S / SKIP TARGET")

    def status_lines(self, monitor_name: str) -> list[str]:
        snap = self.tracker.latest()
        lines = [f"monitor: {monitor_name}"]
        if snap.error:
            lines.append(f"tracker error: {snap.error}")
        else:
            if snap.hand_present and snap.pose is not None:
                lines.append(f"hand: {snap.hand_label}  pose: {snap.pose.label}")
                if self.mode == "palm":
                    lines.append("palm ray: " + ("YES" if snap.palm_facing_ray is not None else "no"))
                else:
                    lines.append("pointing: " + ("YES" if snap.pointing else "no"))
            else:
                lines.append("hand: not detected")
                lines.append("palm ray: no" if self.mode == "palm" else "pointing: no")
            if self.mode == "palm":
                lines.append(f"palm samples buffered: {self.tracker.palm_sample_count()}")
            else:
                lines.append(f"pointing samples buffered: {self.tracker.sample_count()}")
            lines.append(f"camera fps: {self.tracker.fps_estimate:.0f}")
        target = self.current_target()
        if target is not None:
            tm, tu, tv = target
            count = sum(
                1 for s in self.samples_by_monitor[tm.name]
                if round(s["target_norm"][0], 6) == round(tu, 6)
                and round(s["target_norm"][1], 6) == round(tv, 6)
            )
            lines.append(f"current target readings: {count}/{self.readings}  "
                         f"skipped targets: {len(self.skipped_targets)}")
        elif self.selecting and self.targets:
            calibrated = sum(1 for i in range(len(self.targets))
                             if self.target_reading_count(i) > 0)
            hm, hu, hv = self.targets[self.highlight_idx]
            lines.append(f"edit mode: {calibrated}/{len(self.targets)} targets calibrated  "
                         f"| highlighted: {hm.name} ({hu:.2f},{hv:.2f})")
        if self.message and time.monotonic() < self.message_until:
            lines.append(f"» {self.message}")
        if self.fit_error:
            lines.append(f"fit error: {self.fit_error}")
        return lines


class CalibrationWindow(OverlayWindow):
    def __init__(self, monitor: Monitor, controller: CalibrationController) -> None:
        super().__init__(monitor, f"HyprControls Calibrate [{monitor.name}]")
        self.controller = controller

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        ctrl = self.controller
        if ctrl.selecting:
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
                ctrl.highlight_move(-1)
            elif key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
                ctrl.highlight_move(1)
            elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                ctrl.start_target(ctrl.highlight_idx)
            elif key == Qt.Key.Key_A:
                ctrl.start_fresh_all()
            elif key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
                QApplication.instance().quit()
            else:
                super().keyPressEvent(event)
        else:
            if key == Qt.Key.Key_Space:
                ctrl.on_space()
            elif key == Qt.Key.Key_Backspace:
                ctrl.on_backspace()
            elif key == Qt.Key.Key_S:
                ctrl.skip_target()
            elif key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
                if ctrl.calibrating_single:
                    ctrl.cancel_single()
                else:
                    QApplication.instance().quit()
            else:
                super().keyPressEvent(event)
        for w in ctrl.windows:
            w.update()

    def _skip_button_rect(self):
        w, h = self.width(), self.height()
        return (w - 280, h - 72, 268, 46)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        ctrl = self.controller
        if ctrl.selecting and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            w, h = self.width(), self.height()
            best = None
            for idx, (tm, u, v) in enumerate(ctrl.targets):
                if tm.name != self.monitor.name:
                    continue
                d = ((u * w - pos.x()) ** 2 + (v * h - pos.y()) ** 2) ** 0.5
                if d <= 90 and (best is None or d < best[0]):
                    best = (d, idx)
            if best is not None:
                ctrl.start_target(best[1])
                for win in ctrl.windows:
                    win.update()
                return
            super().mousePressEvent(event)
            return
        target = ctrl.current_target()
        if (target is not None and target[0].name == self.monitor.name
                and event.button() == Qt.MouseButton.LeftButton):
            x, y, bw, bh = self._skip_button_rect()
            pos = event.position()
            if x <= pos.x() <= x + bw and y <= pos.y() <= y + bh:
                ctrl.skip_target()
                for win in ctrl.windows:
                    win.update()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(8, 13, 18))

        ctrl = self.controller
        mon = self.monitor

        if ctrl.done:
            self._paint_done(p, w, h)
            return
        if ctrl.selecting:
            self._paint_select(p, w, h)
            return

        target = ctrl.current_target()
        total = len(ctrl.targets)

        # Header.
        header = (f"HyprControls {ctrl.mode} calibration  |  {mon.name}  ({mon.w}x{mon.h})  "
                  f"|  target {ctrl.target_index + 1}/{total}  "
                  f"reading {ctrl.reading_index + 1}/{ctrl.readings}")
        draw_panel(p, 12, 12, [header], font_size=15)

        if target is None:
            draw_centered_text(p, "No target", w // 2, h // 2, 24)
            return
        tm, tu, tv = target
        grid = ctrl.grid_by_monitor[mon.name]
        completed = ctrl.samples_by_monitor[mon.name]
        readings_by_target: dict[tuple[float, float], int] = {}
        for s in completed:
            key = (round(s["target_norm"][0], 6), round(s["target_norm"][1], 6))
            readings_by_target[key] = readings_by_target.get(key, 0) + 1

        if tm.name == mon.name:
            # Faint dots for the whole grid on this monitor.
            p.setPen(QPen(QColor(90, 100, 110), 1))
            for u, v in grid:
                px, py = u * w, v * h
                p.drawEllipse(int(px - 3), int(py - 3), 6, 6)
            # Green dots for targets with all readings captured.
            p.setPen(QPen(QColor(80, 220, 120), 2))
            p.setBrush(QColor(80, 220, 120))
            for u, v in grid:
                key = (round(u, 6), round(v, 6))
                if readings_by_target.get(key, 0) >= ctrl.readings:
                    px, py = u * w, v * h
                    p.drawEllipse(int(px - 6), int(py - 6), 12, 12)
            p.setBrush(Qt.BrushStyle.NoBrush)

            # Active target marker.
            tx, ty = tu * w, tv * h
            p.setPen(QPen(QColor(255, 220, 60), 3))
            p.drawEllipse(int(tx - 28), int(ty - 28), 56, 56)
            p.drawEllipse(int(tx - 6), int(ty - 6), 12, 12)
            p.drawLine(int(tx - 44), int(ty), int(tx + 44), int(ty))
            p.drawLine(int(tx), int(ty - 44), int(tx), int(ty + 44))
            marker = "PALM HERE" if ctrl.mode == "palm" else "POINT HERE"
            draw_centered_text(p, marker, tx, ty - 62, 20, QColor(255, 220, 60))
            if ctrl.mode == "palm":
                if ctrl.reading_index == 0:
                    instr = (f"target {ctrl.target_index + 1}/{total} · reading 1/{ctrl.readings} — "
                             f"hold your OPEN PALM facing the target, press SPACE")
                else:
                    instr = (f"target {ctrl.target_index + 1}/{total} · reading "
                             f"{ctrl.reading_index + 1}/{ctrl.readings} — move your palm to a "
                             f"DIFFERENT position/angle, keep it facing here, press SPACE")
            elif ctrl.reading_index == 0:
                instr = (f"target {ctrl.target_index + 1}/{total} · reading 1/{ctrl.readings} — "
                         f"point at the target, then press SPACE")
            else:
                instr = (f"target {ctrl.target_index + 1}/{total} · reading "
                         f"{ctrl.reading_index + 1}/{ctrl.readings} — move your hand to a "
                         f"DIFFERENT angle/position, keep pointing here, press SPACE")
            draw_centered_text(p, instr, w // 2, h - 70, 15, QColor(230, 232, 235))
            bx, by, bw, bh = self._skip_button_rect()
            p.fillRect(bx, by, bw, bh, QColor(70, 45, 30, 220))
            p.setPen(QPen(QColor(255, 170, 90), 2))
            p.drawRect(bx, by, bw, bh)
            draw_centered_text(p, "SKIP TARGET (S)", bx + bw // 2, by + bh // 2, 14,
                               QColor(255, 200, 140))
        else:
            draw_centered_text(p, f"Target on {tm.name}", w // 2, h // 2, 28,
                               QColor(150, 160, 170))
            draw_centered_text(p, "Look at the other monitor and point there",
                               w // 2, h // 2 + 44, 15, QColor(120, 130, 140))

        lines = ctrl.status_lines(mon.name)
        lines.append("SPACE = capture reading   BACKSPACE = undo   S / button = skip target   ESC = quit")
        draw_panel(p, 12, h - 12 - (len(lines) * 23 + 24), lines, font_size=14)

        snap = ctrl.tracker.latest()
        pw = min(360, max(220, w // 4))
        ph = int(pw * 9 / 16) + 22
        draw_camera_preview(p, snap.frame_bgr, snap.hands, snap.hand_label,
                             x=w - 12 - pw, y=12, width=pw, height=ph,
                             palm_ray=snap.palm_facing_ray,
                             hfov_deg=float(ctrl.camera_info.get("hfov_deg", 60.0)))

    def _paint_select(self, p: QPainter, w: int, h: int) -> None:
        ctrl = self.controller
        mon = self.monitor
        total = len(ctrl.targets)
        calibrated = sum(1 for i in range(total) if ctrl.target_reading_count(i) > 0)
        header = (f"HyprControls calibration (edit mode)  |  {mon.name}  ({mon.w}x{mon.h})  "
                  f"|  {calibrated}/{total} targets calibrated")
        draw_panel(p, 12, 12, [header], font_size=15)
        draw_centered_text(
            p, "Click a target marker (or arrows + ENTER) to recalibrate ONLY that target. "
               "A = recalibrate all from scratch.  ESC = quit",
            w // 2, 64, 13, QColor(220, 225, 230),
        )
        highlight = ctrl.targets[ctrl.highlight_idx] if ctrl.targets else None
        for idx, (tm, u, v) in enumerate(ctrl.targets):
            if tm.name != mon.name:
                continue
            px, py = u * w, v * h
            count = ctrl.target_reading_count(idx)
            if count > 0:
                color = QColor(80, 220, 120)
                p.setPen(QPen(color, 2))
                p.setBrush(color)
                p.drawEllipse(int(px - 8), int(py - 8), 16, 16)
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.setPen(QPen(QColor(150, 110, 90), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(int(px - 8), int(py - 8), 16, 16)
            if count == 0 or (highlight is not None and highlight[0].name == mon.name
                              and ctrl.highlight_idx == idx):
                pass
            if highlight is not None and highlight[0].name == mon.name and ctrl.highlight_idx == idx:
                p.setPen(QPen(QColor(255, 220, 60), 3))
                p.drawEllipse(int(px - 26), int(py - 26), 52, 52)
                p.drawLine(int(px - 36), int(py), int(px + 36), int(py))
                p.drawLine(int(px), int(py - 36), int(px), int(py + 36))
                draw_centered_text(p, f"TARGET {idx + 1}", px, py - 52, 14,
                                   QColor(255, 220, 60))
        lines = ctrl.status_lines(mon.name)
        lines.append("CLICK / ENTER = recalibrate this target   Arrows = move highlight   A = all   ESC = quit")
        draw_panel(p, 12, h - 12 - (len(lines) * 23 + 24), lines, font_size=14)
        snap = ctrl.tracker.latest()
        pw = min(360, max(220, w // 4))
        ph = int(pw * 9 / 16) + 22
        draw_camera_preview(p, snap.frame_bgr, snap.hands, snap.hand_label,
                             x=w - 12 - pw, y=12, width=pw, height=ph)

    def _paint_done(self, p: QPainter, w: int, h: int) -> None:
        ctrl = self.controller
        profile = ctrl.profile
        draw_centered_text(p, f"{ctrl.mode.capitalize()} calibration complete", w // 2, h // 2 - 140, 32,
                           QColor(80, 235, 130))
        lines = [f"saved: {ctrl.save_path}", ""]
        if profile is not None and profile.camera:
            fov = profile.camera.get("hfov_deg")
            est = profile.camera.get("fov_estimated", False)
            if fov is not None:
                lines.append(f"camera FOV: {float(fov):.1f} deg"
                             + (" (estimated from calibration)" if est else " (assumed)"))
                lines.append("")
        if profile is not None:
            for mc in profile.monitors:
                lines.append(
                    f"{mc.name}: train {mc.train_error_px:.1f}px   "
                    f"leave-one-out {mc.loo_error_px:.1f}px   "
                    f"plane RMS {mc.plane_rms_m * 1000:.0f}mm   "
                    f"({len(mc.samples)} readings)"
                )
        if ctrl.skipped_targets:
            lines.append("")
            lines.append(f"skipped targets: {len(ctrl.skipped_targets)}")
        lines.append("")
        lines.append("Press ESC to quit, then run the tester: hyprcontrols-test")
        draw_panel(p, max(12, w // 2 - 420), h // 2 - 70, lines, font_size=16)
        draw_centered_text(p, "Press ESC to quit", w // 2, h - 80, 16,
                           QColor(180, 190, 200))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HyprControls pointing calibration app")
    parser.add_argument("--profile", default=str(default_profile_path()),
                        help="calibration profile JSON path")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hand", choices=["right", "left"], default="right",
                        help="which hand is used for pointing (default right)")
    parser.add_argument("--swap-handedness", action="store_true")
    parser.add_argument("--no-face-guard", action="store_true")
    parser.add_argument("--grid", type=int, default=3,
                        help="N x N calibration targets per monitor (default 3)")
    parser.add_argument("--margin", type=float, default=0.12,
                        help="fractional margin from monitor edges (default 0.12)")
    parser.add_argument("--readings", type=int, default=3,
                        help="readings from different hand angles per target (default 3)")
    parser.add_argument("--fov", type=float, default=None,
                        help="override camera horizontal FOV in degrees (default: existing profile's FOV, or 60 for fresh calibration)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore an existing profile and recalibrate every target from scratch")
    args = parser.parse_args(argv)
    if args.readings < 2:
        parser.error("--readings must be at least 2 (needed for triangulation)")

    try:
        monitors = get_monitors()
    except Exception as exc:
        print(f"Could not query Hyprland monitors: {exc}", file=sys.stderr)
        sys.exit(1)
    if not monitors:
        print("No monitors found", file=sys.stderr)
        sys.exit(1)

    existing = None
    if not args.fresh and os.path.exists(args.profile):
        try:
            existing = CalibrationProfile.load(args.profile)
        except Exception as exc:
            print(f"Note: existing profile not loaded ({exc}); starting fresh.")
            existing = None
    existing_fov = None
    if existing is not None and existing.camera:
        try:
            existing_fov = float(existing.camera.get("hfov_deg"))
        except (TypeError, ValueError):
            existing_fov = None
    # Selective recalibration preserves the profile's camera FOV and its old
    # rays, so the tracker MUST use the same FOV as the stored samples.
    hfov = args.fov if args.fov is not None else (existing_fov if existing_fov is not None else 60.0)

    tracker = LiveTracker(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        hand=args.hand,
        swap_handedness=args.swap_handedness,
        face_guard=not args.no_face_guard,
        hfov_deg=hfov,
    ).start()

    app = QApplication(sys.argv[:1])
    app.aboutToQuit.connect(tracker.close)

    camera_info = {
        "index": args.camera,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "hand": args.hand,
        "hfov_deg": hfov,
    }
    controller = CalibrationController(
        monitors=monitors,
        grid_n=args.grid,
        margin=args.margin,
        tracker=tracker,
        profile_path=args.profile,
        hand="Right" if args.hand == "right" else "Left",
        camera_info=camera_info,
        readings_per_target=args.readings,
        mode="finger",
        existing_profile=existing,
    )
    for m in monitors:
        win = CalibrationWindow(m, controller)
        controller.windows.append(win)
    for win in controller.windows:
        win.show_on_monitor()

    # Focus the first target's monitor window so SPACE works immediately.
    first_monitor = controller.targets[0][0].name
    for win in controller.windows:
        if win.monitor.name == first_monitor:
            QTimer.singleShot(400, win.focus)
            break

    timer = QTimer()
    timer.timeout.connect(lambda: [w.update() for w in controller.windows])
    timer.start(33)

    if controller.selecting:
        print(f"Existing calibration loaded (using FOV {hfov:.1f} deg): edit mode — "
              "click/ENTER a target to recalibrate just that target "
              "(A = all from scratch, ESC = quit).")
    else:
        print(f"Finger calibration: grid {args.grid}x{args.grid} per monitor, "
              f"{len(controller.targets)} targets x {args.readings} readings. Profile: {args.profile}")
    app.exec()
    timer.stop()
    tracker.close()


if __name__ == "__main__":
    main()
