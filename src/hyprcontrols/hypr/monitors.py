"""Hyprland monitor geometry helpers (logical layout coordinates)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class Monitor:
    name: str
    # Logical global layout rectangle (matches Qt/X11 coordinates at scale 1).
    x: int
    y: int
    w: int
    h: int
    # Physical mode / transform as reported by Hyprland.
    width: int
    height: int
    scale: float
    transform: int
    focused: bool = False
    # Physical display size from EDID (millimetres), 0 if unknown.
    physical_width_mm: float = 0.0
    physical_height_mm: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Monitor":
        return cls(
            name=d["name"],
            x=int(d["x"]),
            y=int(d["y"]),
            w=int(d["w"]),
            h=int(d["h"]),
            width=int(d.get("width", d["w"])),
            height=int(d.get("height", d["h"])),
            scale=float(d.get("scale", 1.0)),
            transform=int(d.get("transform", 0)),
            focused=bool(d.get("focused", False)),
            physical_width_mm=float(d.get("physical_width_mm", 0.0)),
            physical_height_mm=float(d.get("physical_height_mm", 0.0)),
        )


def get_monitors() -> list[Monitor]:
    """Query Hyprland for monitors and return logical layout rectangles."""
    out = subprocess.check_output(["hyprctl", "monitors", "-j"], text=True)
    raw = json.loads(out)
    monitors: list[Monitor] = []
    for m in raw:
        scale = float(m.get("scale", 1.0)) or 1.0
        width = int(m["width"])
        height = int(m["height"])
        logical_w = int(round(width / scale))
        logical_h = int(round(height / scale))
        if int(m.get("transform", 0)) % 2 == 1:  # 90/270 degree rotation
            logical_w, logical_h = logical_h, logical_w
        monitors.append(
            Monitor(
                name=m["name"],
                x=int(m["x"]),
                y=int(m["y"]),
                w=logical_w,
                h=logical_h,
                width=width,
                height=height,
                scale=scale,
                transform=int(m.get("transform", 0)),
                focused=bool(m.get("focused", False)),
                physical_width_mm=float(m.get("physicalWidth", 0) or 0),
                physical_height_mm=float(m.get("physicalHeight", 0) or 0),
            )
        )
    monitors.sort(key=lambda mm: (mm.x, mm.y, mm.name))
    return monitors
