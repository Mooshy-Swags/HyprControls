"""3D camera geometry: hand pose (solvePnP) -> camera-frame pointing ray."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .tracker import HandObservation

INDEX_MCP = 5
INDEX_TIP = 8


@dataclass
class CameraModel:
    width: int
    height: int
    hfov_deg: float = 60.0

    @property
    def f_norm(self) -> float:
        # focal length in units of image width (assuming centered principal point)
        return 0.5 / math.tan(math.radians(self.hfov_deg) / 2.0)

    def camera_matrix(self) -> np.ndarray:
        f_px = self.f_norm * self.width
        return np.array([
            [f_px, 0.0, self.width / 2.0],
            [0.0, f_px, self.height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)


@dataclass
class Ray:
    # Camera coordinates: x right, y down, z forward (positive depth).
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]  # unit vector


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _pnp_pose(landmarks, world_landmarks, cam: CameraModel):
    """Solve hand pose from landmarks -> (R, t, rms_px) or None."""
    if world_landmarks is None or len(world_landmarks) < 21 or len(landmarks) < 21:
        return None
    world = np.array(world_landmarks, dtype=np.float64)
    img = np.array([[lm[0] * cam.width, lm[1] * cam.height] for lm in landmarks],
                   dtype=np.float64)
    if not (np.all(np.isfinite(world)) and np.all(np.isfinite(img))):
        return None
    K = cam.camera_matrix()
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvec, tvec = cv2.solvePnP(world, img, K, None, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        t = tvec.ravel()
        if not np.all(np.isfinite(t)) or t[2] <= 0.0:
            continue
        proj, _ = cv2.projectPoints(world, rvec, tvec, K, None)
        proj = proj.reshape(-1, 2)
        rms_px = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
        if rms_px > 0.12 * cam.width:
            continue
        # Refine with Levenberg-Marquardt if it does not worsen the fit.
        if hasattr(cv2, "solvePnPRefineLM"):
            try:
                rr, tt = rvec.copy(), tvec.copy()
                cv2.solvePnPRefineLM(world, img, K, None, rr, tt)
                t_ref = tt.ravel()
                if np.all(np.isfinite(t_ref)) and t_ref[2] > 0:
                    proj2, _ = cv2.projectPoints(world, rr, tt, K, None)
                    proj2 = proj2.reshape(-1, 2)
                    rms2 = float(np.sqrt(np.mean(np.sum((proj2 - img) ** 2, axis=1))))
                    if rms2 <= rms_px * 1.05:
                        rvec, tvec, rms_px = rr, tt, rms2
            except cv2.error:
                pass
        R, _ = cv2.Rodrigues(rvec)
        return R, tvec.ravel(), rms_px
    return None


def _pose_to_ray(R: np.ndarray, t: np.ndarray, world_landmarks) -> Ray | None:
    world = np.array(world_landmarks, dtype=np.float64)
    base_cam = R @ world[INDEX_MCP] + t
    tip_cam = R @ world[INDEX_TIP] + t
    # Pointing direction = principal axis of the index finger chain
    # (MCP, PIP, DIP, TIP) in camera coordinates, oriented toward the tip.
    idx_pts = np.array([R @ world[i] + t for i in (5, 6, 7, 8)], dtype=np.float64)
    centered = idx_pts - idx_pts.mean(axis=0)
    try:
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        if float(np.dot(axis, tip_cam - base_cam)) < 0.0:
            axis = -axis
        direction = _normalize(axis)
    except np.linalg.LinAlgError:
        direction = _normalize(tip_cam - base_cam)
    if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < 0.5:
        return None
    return Ray(
        origin=(float(tip_cam[0]), float(tip_cam[1]), float(tip_cam[2])),
        direction=(float(direction[0]), float(direction[1]), float(direction[2])),
    )


def compute_ray_from_landmarks(landmarks, world_landmarks, cam: CameraModel) -> Ray | None:
    pose = _pnp_pose(landmarks, world_landmarks, cam)
    if pose is None:
        return None
    return _pose_to_ray(pose[0], pose[1], world_landmarks)


def pnp_reproj_rms(landmarks, world_landmarks, cam: CameraModel) -> float | None:
    pose = _pnp_pose(landmarks, world_landmarks, cam)
    return None if pose is None else float(pose[2])


def _fallback_ray(landmarks, world_landmarks, cam: CameraModel) -> Ray | None:
    """Rough ray used only if PnP fails: depth from apparent hand size,
    direction from world landmarks (approximately camera-aligned)."""
    if world_landmarks is None or len(world_landmarks) < 21 or len(landmarks) < 21:
        return None
    img = np.array(landmarks, dtype=np.float64)
    w = np.array(world_landmarks, dtype=np.float64)
    aspect = cam.height / cam.width
    dx = img[9, 0] - img[0, 0]
    dy = (img[9, 1] - img[0, 1]) * aspect
    s_img = math.hypot(dx, dy)
    w_scale = float(np.linalg.norm(w[9] - w[0]))
    if s_img < 1e-6 or w_scale <= 0:
        return None
    Z = cam.f_norm * w_scale / s_img
    if not math.isfinite(Z) or Z <= 0:
        return None
    x_n = img[8, 0] - 0.5
    y_n = (img[8, 1] - 0.5) * aspect
    origin = (x_n * Z / cam.f_norm, y_n * Z / cam.f_norm, Z)
    d = _normalize(w[8] - w[5])
    if not np.all(np.isfinite(d)) or np.linalg.norm(d) < 0.5:
        return None
    return Ray(origin=origin, direction=(float(d[0]), float(d[1]), float(d[2])))


def compute_hand_ray(hand: HandObservation, cam: CameraModel) -> Ray | None:
    """Estimate pointing ray (fingertip position + finger direction) in camera
    3D coordinates using solvePnP (fallback: hand-size depth + world dir)."""
    ray = compute_ray_from_landmarks(hand.landmarks, hand.world_landmarks, cam)
    if ray is not None:
        return ray
    return _fallback_ray(hand.landmarks, hand.world_landmarks, cam)


class RayFilter:
    """Adaptive low-pass + outlier rejection for camera-frame rays.

    Responsive when moving, strongly damped when nearly still (removes
    frame-to-frame jitter in the fingertip depth/direction). Very large
    one-frame jumps (tracking glitches) are ignored.
    """

    def __init__(self, min_alpha_origin: float = 0.06, min_alpha_dir: float = 0.08,
                 max_alpha: float = 0.85, scale_origin: float = 0.04,
                 scale_dir: float = 0.15, max_jump_m: float = 0.25,
                 max_angle_deg: float = 45.0, reset_gap: float = 0.30) -> None:
        self.min_alpha_origin = min_alpha_origin
        self.min_alpha_dir = min_alpha_dir
        self.max_alpha = max_alpha
        self.scale_origin = scale_origin
        self.scale_dir = scale_dir
        self.max_jump_m = max_jump_m
        self.max_angle_deg = max_angle_deg
        self.reset_gap = reset_gap
        self._origin: np.ndarray | None = None
        self._dir: np.ndarray | None = None
        self._t = 0.0

    def reset(self) -> None:
        self._origin = None
        self._dir = None
        self._t = 0.0

    def update(self, ray: Ray, now: float) -> Ray | None:
        o_raw = np.array(ray.origin, dtype=np.float64)
        d_raw = np.array(ray.direction, dtype=np.float64)
        d_raw = _normalize(d_raw)
        if self._origin is None or self._dir is None or now - self._t > self.reset_gap:
            self._origin = o_raw
            self._dir = d_raw
            self._t = now
            return Ray(tuple(self._origin), tuple(self._dir))

        jump = float(np.linalg.norm(o_raw - self._origin))
        cos_ang = float(np.clip(np.dot(d_raw, self._dir), -1.0, 1.0))
        angle = math.degrees(math.acos(cos_ang))
        if jump > self.max_jump_m or angle > self.max_angle_deg:
            # glitch frame: keep previous output, don't advance time
            return Ray(tuple(self._origin), tuple(self._dir))

        dt = max(now - self._t, 1e-3)
        frame_factor = min(1.0, dt / (1.0 / 30.0))
        # Adaptive alpha: small for small changes (jitter), large for motion.
        a_o = self.min_alpha_origin + (self.max_alpha - self.min_alpha_origin) * min(
            1.0, jump / self.scale_origin
        )
        a_d = self.min_alpha_dir + (self.max_alpha - self.min_alpha_dir) * min(
            1.0, angle / self.scale_dir
        )
        a_o = 1.0 - (1.0 - a_o) ** frame_factor
        a_d = 1.0 - (1.0 - a_d) ** frame_factor
        self._origin = self._origin + a_o * (o_raw - self._origin)
        self._dir = _normalize(self._dir + a_d * (d_raw - self._dir))
        self._t = now
        return Ray(tuple(self._origin), tuple(self._dir))

    @property
    def last(self) -> Ray | None:
        if self._origin is None or self._dir is None:
            return None
        return Ray(tuple(self._origin), tuple(self._dir))


def palm_center_ray(landmarks, cam: CameraModel) -> Ray | None:
    """Camera-centre ray through the image-space palm centre (for dragging
    when the hand is a fist and no pointing ray exists)."""
    if len(landmarks) < 21:
        return None
    pts = (0, 5, 9, 13, 17)
    x = sum(landmarks[i][0] for i in pts) / len(pts)
    y = sum(landmarks[i][1] for i in pts) / len(pts)
    aspect = cam.height / cam.width
    x_iso = (x - 0.5) * 1.0  # already width-normalized
    y_iso = (y - 0.5) * aspect
    d = np.array([x_iso, y_iso, cam.f_norm], dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.linalg.norm(d) < 1e-9:
        return None
    d = _normalize(d)
    return Ray(origin=(0.0, 0.0, 0.0),
               direction=(float(d[0]), float(d[1]), float(d[2])))


def _palm_plane_normal_camera(img: np.ndarray, aspect: float,
                              is_right_hand: bool) -> np.ndarray | None:
    """Fit a 3D plane to the palm landmarks in camera-aligned image coordinates
    (x right, y down, z depth; MediaPipe image landmarks x/y/z are in the image
    frame) and return its normal, oriented out of the palm for the given hand.

    Uses the right-hand fact: for a right hand the 2D winding of
    wrist -> index_mcp -> pinky_mcp tells whether the palm or the back faces
    the camera, which fixes the sign of the 3D plane normal.
    """
    # (x, y) in width-normalized isotropic units; z is MediaPipe relative
    # depth in the same width-normalized scale (+z away from camera).
    pts = np.column_stack((
        img[:, 0] - 0.5,
        (img[:, 1] - 0.5) * aspect,
        img[:, 2],
    ))
    palm = pts[[0, 5, 9, 13, 17]]
    centered = palm - palm.mean(axis=0)
    try:
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]  # plane normal (arbitrary sign)
    except np.linalg.LinAlgError:
        return None
    # Initial sign from the 3D cross product of palm vectors.
    cross3 = np.cross(palm[1] - palm[0], palm[4] - palm[0])
    if float(np.linalg.norm(cross3)) < 1e-12:
        return None
    if float(np.dot(normal, cross3)) < 0.0:
        normal = -normal
    # Final sign from 2D winding + right-hand rule (robust to z noise).
    a = img[5, :2] - img[0, :2]
    b = img[17, :2] - img[0, :2]
    c2 = float(a[0] * b[1] - a[1] * b[0])
    if abs(c2) > 1e-7:
        # Right hand: palm toward camera -> c2 < 0 and normal z < 0, so
        # normal_z and c2 have the same sign. Left hand: opposite.
        same_sign = (normal[2] * c2) > 0.0
        want_same = is_right_hand
        if same_sign != want_same:
            normal = -normal
    elif not is_right_hand:
        # Edge-on: fall back to flipping for left hand.
        normal = -normal
    n = float(np.linalg.norm(normal))
    if n < 1e-12:
        return None
    return normal / n


def compute_palm_ray_from_landmarks(landmarks, world_landmarks, cam: CameraModel,
                                    is_right_hand: bool = True) -> Ray | None:
    """Palm-facing pointing ray: origin at the 3D palm centre, direction =
    normal of the plane fitted through the palm landmarks (out of the palm).

    The plane is fitted directly in camera-aligned coordinates from the image
    landmarks (which carry relative depth in the image frame), so it rotates
    naturally with the palm and avoids the planar-PnP flip entirely.
    """
    if world_landmarks is None or len(world_landmarks) < 21 or len(landmarks) < 21:
        return None
    img = np.array(landmarks, dtype=np.float64)
    w = np.array(world_landmarks, dtype=np.float64)
    if not (np.all(np.isfinite(img)) and np.all(np.isfinite(w))):
        return None
    aspect = cam.height / cam.width if cam.width else 1.0
    normal = _palm_plane_normal_camera(img, aspect, is_right_hand)
    if normal is None:
        return None

    # Palm centre origin: image ray through the palm centre at a depth from
    # apparent hand size (median ratio over several palm segments).
    px = float(np.mean(img[[0, 5, 9, 13, 17], 0]))
    py = float(np.mean(img[[0, 5, 9, 13, 17], 1]))
    x_iso = px - 0.5
    y_iso = (py - 0.5) * aspect
    ratios = []
    for ia, ib in ((0, 9), (0, 5), (0, 17), (5, 17), (5, 9), (9, 13)):
        w_len = float(np.linalg.norm(w[ib] - w[ia]))
        dx = img[ib, 0] - img[ia, 0]
        dy = (img[ib, 1] - img[ia, 1]) * aspect
        i_len = float(math.hypot(dx, dy))
        if i_len > 1e-6 and w_len > 1e-6:
            ratios.append(w_len / i_len)
    if not ratios:
        return None
    m_per_unit = float(np.median(ratios))
    Z = cam.f_norm * m_per_unit
    if not math.isfinite(Z) or Z <= 0:
        return None
    origin = (x_iso * Z / cam.f_norm, y_iso * Z / cam.f_norm, Z)
    return Ray(
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        direction=(float(normal[0]), float(normal[1]), float(normal[2])),
    )


def compute_palm_ray(hand: HandObservation, cam: CameraModel,
                     is_right_hand: bool = True) -> Ray | None:
    return compute_palm_ray_from_landmarks(hand.landmarks, hand.world_landmarks,
                                           cam, is_right_hand)
