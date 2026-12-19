"""3D pointing calibration profile.

Each calibration target is pointed at from 2+ different hand positions. The
camera-frame rays (fingertip position + pointing direction from solvePnP) are
triangulated to a 3D point; the monitor is modelled as a 3D parallelogram
P(u, v) = origin + u * u_axis + v * v_axis (u,v in [0,1] across the monitor).

Testing casts the live finger ray against each monitor's 3D plane and takes
the intersection point -> monitor-local (u, v) -> logical/global pixels.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..vision.geometry import CameraModel, compute_ray_from_landmarks
from ..hypr.monitors import Monitor

PROFILE_VERSION = 2


def default_profile_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "hyprcontrols" / "calibration.json"


def make_grid(n: int, margin: float = 0.12) -> list[tuple[float, float]]:
    """N x N normalized target points inside [margin, 1-margin]."""
    if n <= 1:
        return [(0.5, 0.5)]
    lo, hi = margin, 1.0 - margin
    steps = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    return [(u, v) for v in steps for u in steps]


@dataclass
class MonitorCalibration:
    name: str
    x: int
    y: int
    w: int
    h: int
    # Monitor plane in camera 3D coords: P(u,v) = origin + u*u_axis + v*v_axis
    origin: list[float]
    u_axis: list[float]
    v_axis: list[float]
    samples: list[dict] = field(default_factory=list)
    train_error_px: float = 0.0
    loo_error_px: float = 0.0
    plane_rms_m: float = 0.0
    physical_w_mm: float = 0.0
    physical_h_mm: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "origin": self.origin,
            "u_axis": self.u_axis,
            "v_axis": self.v_axis,
            "samples": self.samples,
            "train_error_px": self.train_error_px,
            "loo_error_px": self.loo_error_px,
            "plane_rms_m": self.plane_rms_m,
            "physical_w_mm": self.physical_w_mm,
            "physical_h_mm": self.physical_h_mm,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MonitorCalibration":
        return cls(
            name=d["name"],
            x=int(d["x"]),
            y=int(d["y"]),
            w=int(d["w"]),
            h=int(d["h"]),
            origin=[float(v) for v in d["origin"]],
            u_axis=[float(v) for v in d["u_axis"]],
            v_axis=[float(v) for v in d["v_axis"]],
            samples=d.get("samples", []),
            train_error_px=float(d.get("train_error_px", 0.0)),
            loo_error_px=float(d.get("loo_error_px", 0.0)),
            plane_rms_m=float(d.get("plane_rms_m", 0.0)),
            physical_w_mm=float(d.get("physical_w_mm", 0.0)),
            physical_h_mm=float(d.get("physical_h_mm", 0.0)),
        )


@dataclass
class Prediction:
    monitor: str
    local_norm: tuple[float, float]
    local_px: tuple[float, float]
    global_px: tuple[float, float]
    inside: bool
    margin: float  # min distance to monitor edge in normalized coords (>0 inside)
    ray_t: float  # distance along ray to the intersection (metres)


@dataclass
class CalibrationProfile:
    monitors: list[MonitorCalibration]  # finger-pointing calibration
    hand: str = "Right"
    created: str = ""
    camera: dict = field(default_factory=dict)
    version: int = PROFILE_VERSION
    # Separate calibration for palm-facing (grab) pointing.
    palm_monitors: list[MonitorCalibration] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "version": self.version,
            "created": self.created or datetime.now().isoformat(timespec="seconds"),
            "hand": self.hand,
            "camera": self.camera,
            "monitors": [m.to_dict() for m in self.monitors],
        }
        if self.palm_monitors:
            d["palm_monitors"] = [m.to_dict() for m in self.palm_monitors]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationProfile":
        version = int(d.get("version", 0))
        if version != PROFILE_VERSION:
            raise ValueError(
                f"calibration profile version {version} is incompatible with "
                f"this version ({PROFILE_VERSION}); please recalibrate"
            )
        return cls(
            monitors=[MonitorCalibration.from_dict(m) for m in d["monitors"]],
            hand=d.get("hand", "Right"),
            created=d.get("created", ""),
            camera=d.get("camera", {}),
            version=version,
            palm_monitors=[MonitorCalibration.from_dict(m)
                           for m in d.get("palm_monitors", [])],
        )

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else default_profile_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CalibrationProfile":
        path = Path(path) if path else default_profile_path()
        return cls.from_dict(json.loads(path.read_text()))

    def predict(self, ray_origin, ray_direction, mode: str = "finger") -> Prediction:
        """Ray-cast a camera-frame pointing ray against all monitor planes.

        mode='finger' uses the finger calibration; mode='palm' uses the
        separate palm-facing calibration.
        """
        monitors = self.palm_monitors if mode == "palm" else self.monitors
        if not monitors:
            raise ValueError(f"no {mode} calibration in profile")
        o = np.array(ray_origin, dtype=np.float64)
        d = np.array(ray_direction, dtype=np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        best_m: MonitorCalibration | None = None
        best_key = None
        best_vals = None
        for m in monitors:
            res = _intersect_plane(
                np.array(m.origin, dtype=np.float64),
                np.array(m.u_axis, dtype=np.float64),
                np.array(m.v_axis, dtype=np.float64),
                o, d,
            )
            if res is None:
                continue
            t, u, v = res
            if t <= 0.0:
                continue
            margin = min(u, 1.0 - u, v, 1.0 - v)
            inside = margin >= 0.0
            key = (1 if inside else 0, margin)
            if best_key is None or key > best_key:
                best_key = key
                best_m = m
                best_vals = (t, u, v, margin, inside)
        if best_m is None or best_vals is None:
            raise ValueError("ray does not intersect any calibrated monitor plane")
        t, u, v, margin, inside = best_vals
        local_x = u * best_m.w
        local_y = v * best_m.h
        return Prediction(
            monitor=best_m.name,
            local_norm=(float(u), float(v)),
            local_px=(float(local_x), float(local_y)),
            global_px=(float(best_m.x + local_x), float(best_m.y + local_y)),
            inside=inside,
            margin=float(margin),
            ray_t=float(t),
        )


# ------------------------------------------------------------------ geometry
def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def triangulate_rays(rays: list[tuple[tuple[float, float, float],
                                       tuple[float, float, float]]]) -> np.ndarray:
    """Least-squares point closest to all rays (origins + unit directions)."""
    if len(rays) < 2:
        raise ValueError("need at least 2 rays to triangulate a point")
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for origin, direction in rays:
        o = np.array(origin, dtype=np.float64)
        d = _normalize(np.array(direction, dtype=np.float64))
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    eigvals = np.linalg.eigvalsh(A)
    if eigvals[0] < 1e-4:
        raise ValueError("rays are nearly parallel — point from more different angles")
    P3 = np.linalg.solve(A, b)
    if not np.all(np.isfinite(P3)):
        raise ValueError("triangulation produced non-finite point")
    return P3


def _fit_monitor_plane(
    points: list[tuple[tuple[float, float], np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit P(u,v) = O + u*U + v*V from (target_norm, 3D point) pairs."""
    if len(points) < 3:
        raise ValueError("need at least 3 target points to fit a monitor plane")
    X = np.array([[1.0, u, v] for (u, v), _p in points], dtype=np.float64)
    Y = np.array([p for _uv, p in points], dtype=np.float64)
    coef, _res, rank, _sv = np.linalg.lstsq(X, Y, rcond=None)
    if rank < 3:
        raise ValueError("calibration targets are degenerate for a plane fit")
    return coef[0].copy(), coef[1].copy(), coef[2].copy()


def _intersect_plane(O: np.ndarray, U: np.ndarray, V: np.ndarray,
                     o: np.ndarray, d: np.ndarray):
    """Intersect ray o + t*d with plane P = O + u*U + v*V.

    Solves: o + t d = O + u U + v V  ->  [d, -U, -V] [t,u,v]^T = O - o
    Returns (t, u, v) or None if singular.
    """
    A = np.column_stack((d, -U, -V))
    b = O - o
    try:
        if abs(np.linalg.det(A)) < 1e-12:
            return None
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return float(x[0]), float(x[1]), float(x[2])


def _fit_errors_px(samples: list[dict], O: np.ndarray, U: np.ndarray, V: np.ndarray,
                   w: int, h: int) -> list[float]:
    errs: list[float] = []
    for s in samples:
        o = np.array(s["ray_origin"], dtype=np.float64)
        d = _normalize(np.array(s["ray_direction"], dtype=np.float64))
        res = _intersect_plane(O, U, V, o, d)
        if res is None:
            errs.append(1e6)
            continue
        _t, u, v = res
        tu, tv = s["target_norm"]
        errs.append(float(np.hypot((u - tu) * w, (v - tv) * h)))
    return errs


def fit_monitor_calibration(monitor: Monitor, samples: list[dict]) -> MonitorCalibration:
    """Triangulate each target from its multiple-angle rays and fit the plane."""
    groups: dict[tuple[float, float], list[dict]] = defaultdict(list)
    for s in samples:
        key = (round(float(s["target_norm"][0]), 6), round(float(s["target_norm"][1]), 6))
        groups[key].append(s)

    points: list[tuple[tuple[float, float], np.ndarray]] = []
    for key, group in groups.items():
        if len(group) < 2:
            raise ValueError(
                f"{monitor.name} target {key}: need at least 2 readings from "
                f"different angles (got {len(group)})"
            )
        rays = [(s["ray_origin"], s["ray_direction"]) for s in group]
        P3 = triangulate_rays(rays)
        points.append((key, P3))

    O, U, V = _fit_monitor_plane(points)

    train_errs = _fit_errors_px(samples, O, U, V, monitor.w, monitor.h)
    train_mean = float(np.mean(train_errs))

    loo_errs: list[float] = []
    if len(points) >= 4:
        for i, (key, _p) in enumerate(points):
            train_pts = [pt for j, pt in enumerate(points) if j != i]
            try:
                Oi, Ui, Vi = _fit_monitor_plane(train_pts)
            except ValueError:
                continue
            loo_errs.extend(_fit_errors_px(groups[key], Oi, Ui, Vi, monitor.w, monitor.h))
    loo_mean = float(np.mean(loo_errs)) if loo_errs else 0.0

    # RMS distance of triangulated points from the fitted 3D plane.
    normal = _normalize(np.cross(U, V))
    plane_rms = float(np.sqrt(np.mean([
        float(np.dot(p - O, normal)) ** 2 for _k, p in points
    ])))

    return MonitorCalibration(
        name=monitor.name,
        x=monitor.x,
        y=monitor.y,
        w=monitor.w,
        h=monitor.h,
        origin=[float(v) for v in O],
        u_axis=[float(v) for v in U],
        v_axis=[float(v) for v in V],
        samples=samples,
        train_error_px=train_mean,
        loo_error_px=loo_mean,
        plane_rms_m=plane_rms,
        physical_w_mm=monitor.physical_width_mm,
        physical_h_mm=monitor.physical_height_mm,
    )


def _rays_for_fov(samples_by_monitor: dict[str, list[dict]],
                  monitors: list[Monitor], cam: CameraModel) -> dict[str, list[dict]] | None:
    """Recompute every reading's camera ray from stored landmarks at a given FOV."""
    out: dict[str, list[dict]] = {}
    for m in monitors:
        new_samples = []
        for s in samples_by_monitor.get(m.name, []):
            img = s.get("image_landmarks")
            world = s.get("world_landmarks")
            if img is not None and world is not None:
                ray = compute_ray_from_landmarks(img, world, cam)
                if ray is None:
                    return None
                ns = dict(s)
                ns["ray_origin"] = list(ray.origin)
                ns["ray_direction"] = list(ray.direction)
                new_samples.append(ns)
            else:
                new_samples.append(s)
        out[m.name] = new_samples
    return out


def _fov_score(monitors: list[Monitor],
               samples_by_monitor: dict[str, list[dict]],
               width: int, height: int, fov: float,
               use_physical: bool) -> tuple[float, float, float]:
    """Return (score, physical_rel_err, mean_px_err) for a candidate FOV.

    With EDID physical monitor sizes, the score is the relative error between
    the fitted 3D monitor dimensions and the real ones (absolute scale sync).
    Otherwise it falls back to ray-consistency pixel error.
    """
    rays = _rays_for_fov(samples_by_monitor, monitors, CameraModel(width, height, fov))
    if rays is None:
        return 1e9, 1e9, 1e9
    phys_errs: list[float] = []
    pix_errs: list[float] = []
    for m in monitors:
        samples = rays.get(m.name, [])
        if not samples:
            continue
        try:
            mc = fit_monitor_calibration(m, samples)
        except ValueError:
            return 1e9, 1e9, 1e9
        pix_errs.append(mc.train_error_px)
        if (use_physical and m.physical_width_mm > 0 and m.physical_height_mm > 0):
            w_fit = float(np.linalg.norm(np.array(mc.u_axis)))
            h_fit = float(np.linalg.norm(np.array(mc.v_axis)))
            w_true = m.physical_width_mm / 1000.0
            h_true = m.physical_height_mm / 1000.0
            phys_errs.append(abs(w_fit - w_true) / w_true + abs(h_fit - h_true) / h_true)
    mean_px = float(np.mean(pix_errs)) if pix_errs else 1e9
    if use_physical and phys_errs:
        phys = float(np.mean(phys_errs))
        # tiny pixel-consistency tie-breaker
        return phys + 1e-4 * mean_px, phys, mean_px
    return mean_px, 1e9, mean_px


def _estimate_fov(monitors: list[Monitor], samples_by_monitor: dict[str, list[dict]],
                  width: int, height: int, default_fov: float = 60.0):
    """Search horizontal FOV using EDID physical monitor sizes (preferred) and
    multi-angle ray consistency. Returns (fov, best_score, default_score,
    best_phys_err, default_phys_err, best_px, default_px, source)."""
    n_raw = sum(
        1 for samples in samples_by_monitor.values() for s in samples
        if s.get("image_landmarks") is not None and s.get("world_landmarks") is not None
    )
    if n_raw < 6:
        return default_fov, float("nan"), float("nan"), float("nan"), float("nan"), \
            float("nan"), float("nan"), "insufficient data"
    use_physical = any(m.physical_width_mm > 0 and m.physical_height_mm > 0 for m in monitors)

    def score(fov: float):
        return _fov_score(monitors, samples_by_monitor, width, height, fov, use_physical)

    default_score, default_phys, default_px = score(default_fov)
    if default_score >= 1e8:
        return default_fov, float("nan"), float("nan"), float("nan"), float("nan"), \
            float("nan"), float("nan"), "invalid default fit"
    candidates = [float(f) for f in np.arange(30.0, 110.01, 5.0)]
    scored = [(score(f)[0], f) for f in candidates]
    best_score, best_fov = min(scored)
    fine = [float(f) for f in np.arange(max(25.0, best_fov - 4.0),
                                        min(120.0, best_fov + 4.01), 1.0)]
    for f in fine:
        s = score(f)[0]
        if s < best_score:
            best_score, best_fov = s, f
    best_score, best_phys, best_px = score(best_fov)
    source = "EDID physical monitor size" if use_physical else "multi-angle ray consistency"
    return best_fov, best_score, default_score, best_phys, default_phys, best_px, default_px, source


def build_profile(
    monitors: list[Monitor],
    samples_by_monitor: dict[str, list[dict]],
    hand: str = "Right",
    camera: dict | None = None,
    estimate_fov: bool = True,
) -> CalibrationProfile:
    camera = dict(camera or {})
    width = int(camera.get("width", 1280))
    height = int(camera.get("height", 720))
    if estimate_fov:
        default_fov = float(camera.get("hfov_deg", 60.0))
        (best_fov, best_score, default_score, best_phys, default_phys,
         best_px, default_px, source) = _estimate_fov(
            monitors, samples_by_monitor, width, height, default_fov
        )
        # Require the physical-size fit to improve meaningfully without
        # wrecking multi-angle ray consistency.
        improved = (np.isfinite(best_score) and best_score <= default_score * 0.98
                    and best_score < 1e8
                    and np.isfinite(best_px) and np.isfinite(default_px)
                    and best_px <= default_px * 1.15)
        if best_fov != default_fov and improved:
            print(f"Estimated camera FOV: {best_fov:.1f} deg (was {default_fov:.1f}; "
                  f"source: {source}; phys err {best_phys:.3f} vs {default_phys:.3f}, "
                  f"ray error {best_px:.1f}px vs {default_px:.1f}px)")
            rays = _rays_for_fov(samples_by_monitor, monitors,
                                 CameraModel(width, height, best_fov))
            if rays is not None:
                samples_by_monitor = rays
                camera["hfov_deg"] = best_fov
                camera["fov_estimated"] = True
                camera["fov_source"] = source
            else:
                print("  keeping provided FOV (ray reconstruction failed)")
        else:
            print(f"Using camera FOV: {default_fov:.1f} deg "
                  f"(no reliable better FOV; source checked: {source}; "
                  f"phys err {default_phys:.3f}, ray error {default_px:.1f}px)")
        if np.isfinite(default_px) and not improved and default_px > 150.0:
            print("WARNING: calibration ray error is very large "
                  f"({default_px:.0f}px) — the pointing rays fit poorly; consider recalibrating.")
    cals = []
    for m in monitors:
        samples = samples_by_monitor.get(m.name, [])
        if samples:
            cals.append(fit_monitor_calibration(m, samples))
    if not cals:
        raise ValueError("no calibration samples captured")
    return CalibrationProfile(
        monitors=cals,
        hand=hand,
        created=datetime.now().isoformat(timespec="seconds"),
        camera=camera,
    )
