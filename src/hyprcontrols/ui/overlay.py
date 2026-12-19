"""Shared Qt overlay-window helpers for calibration/tester apps.

Uses the native Wayland Qt platform: each window is bound to its QScreen and
shown fullscreen, so Hyprland treats it as a proper fullscreen surface on that
monitor (no tiling, borders, gaps or window-manager placement).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "wayland")

import numpy as np

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QScreen
from PyQt6.QtWidgets import QWidget

from ..hypr.monitors import Monitor
from ..vision.tracker import HAND_CONNECTIONS


def find_screen(monitor: Monitor) -> QScreen | None:
    screens = QGuiApplication.screens()
    for s in screens:
        if s.name() == monitor.name:
            return s
    # Fallback: match by geometry (top-left position).
    for s in screens:
        g = s.geometry()
        if g.x() == monitor.x and g.y() == monitor.y:
            return s
    return None


class OverlayWindow(QWidget):
    """Frameless fullscreen overlay bound to a specific monitor."""

    def __init__(self, monitor: Monitor, title: str) -> None:
        super().__init__()
        self.monitor = monitor
        self.qscreen = find_screen(monitor)
        self.setWindowTitle(title)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.resize(monitor.w, monitor.h)

    def show_on_monitor(self) -> None:
        # Create the platform window first so we can assign it to the right
        # QScreen before mapping + requesting fullscreen.
        self.winId()
        handle = self.windowHandle()
        if handle is not None:
            if self.qscreen is not None:
                handle.setScreen(self.qscreen)
            else:
                handle.setScreen(QGuiApplication.primaryScreen())
            g = handle.screen().geometry() if handle.screen() is not None else self.geometry()
            self.setGeometry(g)
        self.showFullScreen()

    def place(self) -> None:
        """Re-assert fullscreen state/geometry after mapping."""
        handle = self.windowHandle()
        if handle is not None and handle.screen() is not None:
            self.setGeometry(handle.screen().geometry())
        self.showFullScreen()

    def focus(self) -> None:
        self.activateWindow()
        handle = self.windowHandle()
        if handle is not None:
            handle.requestActivate()
        self.setFocus()
        QTimer.singleShot(50, self.setFocus)


def draw_panel(painter: QPainter, x: int, y: int, lines: list[str],
               font_size: int = 15, color: QColor | None = None) -> int:
    """Draw lines of text on a translucent dark panel; returns bottom y."""
    if not lines:
        return y
    font = QFont("monospace", font_size)
    font.setStyleHint(QFont.StyleHint.Monospace)
    painter.setFont(font)
    fm = painter.fontMetrics()
    line_h = fm.height() + 4
    text_w = max(fm.horizontalAdvance(line) for line in lines)
    pad = 10
    rect = (x, y, text_w + 2 * pad, len(lines) * line_h + 2 * pad)
    painter.fillRect(*rect, QColor(0, 0, 0, 190))
    painter.setPen(color or QColor(235, 240, 245))
    ty = y + pad + fm.ascent()
    for line in lines:
        painter.drawText(x + pad, ty, line)
        ty += line_h
    return y + rect[3]


def draw_centered_text(painter: QPainter, text: str, cx: int, cy: int,
                       font_size: int = 22, color: QColor | None = None) -> None:
    font = QFont("monospace", font_size)
    font.setBold(True)
    painter.setFont(font)
    fm = painter.fontMetrics()
    w = fm.horizontalAdvance(text)
    painter.setPen(color or QColor(235, 240, 245))
    painter.drawText(int(cx - w / 2), int(cy + fm.ascent() / 2), text)


def draw_crosshair(painter: QPainter, x: float, y: float, radius: int = 22,
                   color: QColor | None = None) -> None:
    color = color or QColor(80, 255, 120)
    pen = QPen(color, 2)
    painter.setPen(pen)
    painter.drawEllipse(int(x - radius), int(y - radius), 2 * radius, 2 * radius)
    painter.drawLine(int(x - radius * 1.5), int(y), int(x + radius * 1.5), int(y))
    painter.drawLine(int(x), int(y - radius * 1.5), int(x), int(y + radius * 1.5))
    painter.setBrush(color)
    painter.drawEllipse(int(x - 3), int(y - 3), 6, 6)
    painter.setBrush(Qt.BrushStyle.NoBrush)


def draw_camera_preview(painter: QPainter, frame_bgr, hands, selected_label: str | None,
                        x: int, y: int, width: int = 360, height: int = 202,
                        palm_ray=None, hfov_deg: float = 60.0) -> tuple[int, int]:
    """Draw the raw (unmirrored) camera preview with hand skeletons in the corner.

    Returns (width, height) actually used (preserves frame aspect ratio).
    """
    if frame_bgr is None:
        return 0, 0
    fh, fw = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = QImage(rgb.data, fw, fh, 3 * fw, QImage.Format.Format_RGB888).copy()
    scale = min(width / fw, height / fh)
    dw, dh = int(fw * scale), int(fh * scale)
    painter.drawImage(QRectF(x, y, dw, dh), image)
    painter.setPen(QPen(QColor(70, 90, 100), 2))
    painter.drawRect(x, y, dw, dh)

    # Hand skeletons in raw camera coordinates (matching the unmirrored frame).
    for idx, item in enumerate(hands or []):
        label, lms = item
        if len(lms) < 21:
            continue
        is_sel = selected_label is not None and label == selected_label
        color = QColor(80, 235, 120) if is_sel else QColor(140, 150, 160)
        pts = [(x + lm[0] * dw, y + lm[1] * dh) for lm in lms]
        painter.setPen(QPen(color, 2 if is_sel else 1))
        for a, b in HAND_CONNECTIONS:
            painter.drawLine(int(pts[a][0]), int(pts[a][1]), int(pts[b][0]), int(pts[b][1]))
        painter.setBrush(color)
        for i, (px, py) in enumerate(pts):
            r = 4 if (is_sel and i == 8) else 2
            if is_sel and i == 8:
                painter.setBrush(QColor(255, 230, 80))
            else:
                painter.setBrush(color)
            painter.drawEllipse(int(px - r), int(py - r), 2 * r, 2 * r)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(color)
        painter.drawText(int(pts[0][0] + 6), int(pts[0][1] + 14), label)

    # Palm-facing vector: 3D palm centre + palmar normal rendered into the
    # preview as an arrow (magenta), showing where the palm is facing.
    if palm_ray is not None:
        import math as _math
        f_norm = 0.5 / _math.tan(_math.radians(hfov_deg) / 2.0)
        aspect = fw / fh if fh else 1.0
        ox, oy, oz = palm_ray.origin
        dx, dy, dz = palm_ray.direction

        def project(P):
            px, py, pz = P
            if pz <= 0.02:
                return None
            u = 0.5 + f_norm * px / pz
            v = 0.5 + f_norm * aspect * py / pz
            return (x + u * dw, y + v * dh)

        length = 0.08
        if dz < 0 and oz + length * dz <= 0.03:
            length = max(0.01, 0.8 * (oz - 0.03) / max(-dz, 1e-6))
        p0 = project((ox, oy, oz))
        p1 = project((ox + dx * length, oy + dy * length, oz + dz * length))
        if p0 is not None and p1 is not None:
            painter.setPen(QPen(QColor(255, 80, 220), 3))
            painter.drawLine(int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1]))
            # arrow head
            ang = _math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            hl = 10
            for da in (2.6, -2.6):
                painter.drawLine(int(p1[0]), int(p1[1]),
                                 int(p1[0] + hl * _math.cos(ang + da)),
                                 int(p1[1] + hl * _math.sin(ang + da)))
            painter.setBrush(QColor(255, 80, 220))
            painter.drawEllipse(int(p0[0] - 4), int(p0[1] - 4), 8, 8)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor(255, 120, 230))
        font2 = QFont("monospace", 10)
        painter.setFont(font2)
        painter.drawText(x + 6, y + dh - 22,
                         f"palm_vec=({dx:+.2f},{dy:+.2f},{dz:+.2f})")

    painter.setPen(QColor(200, 210, 220))
    font = QFont("monospace", 11)
    painter.setFont(font)
    painter.drawText(x + 6, y + dh - 6, "camera — bones")
    return dw, dh
