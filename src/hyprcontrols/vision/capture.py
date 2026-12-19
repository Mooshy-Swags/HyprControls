"""Webcam frame capture with sane defaults for hand tracking."""

from __future__ import annotations

import shutil
import subprocess

import cv2

DEFAULT_CAMERA = 0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30


def _disable_dynamic_framerate(device: int) -> None:
    """Ask V4L2 not to drop fps in dim light (exposure lengthens instead)."""
    node = f"/dev/video{device}"
    ctl = shutil.which("v4l2-ctl")
    if ctl is None:
        return
    try:
        subprocess.run(
            [ctl, "-d", node, "-c", "exposure_dynamic_framerate=0"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


class Camera:
    """Thin wrapper around cv2.VideoCapture tuned for hand tracking."""

    def __init__(
        self,
        device: int = DEFAULT_CAMERA,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
    ) -> None:
        self.device = device
        _disable_dynamic_framerate(device)
        self._cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {device}")
        # MJPG keeps USB webcams at full rate at 640x480.
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        """Return the next BGR frame, or None on failure."""
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
