"""Hyprland window actions and queries.

Uses Hyprland 0.57's Lua IPC (`hyprctl eval` + `hl.dispatch(hl.dsp...)`) for
dispatchers and `hyprctl clients/monitors -j` for geometry.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass


@dataclass
class WindowInfo:
    address: str
    title: str
    x: int
    y: int
    w: int
    h: int
    floating: bool
    workspace_id: int
    monitor: int
    focus_history_id: int
    hidden: bool

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def contains(self, gx: float, gy: float) -> bool:
        return self.x <= gx < self.right and self.y <= gy < self.bottom


def _run_hyprctl(args: list[str], timeout: float = 2.0) -> str:
    return subprocess.check_output(["hyprctl", *args], text=True, timeout=timeout)


def get_clients() -> list[WindowInfo]:
    raw = json.loads(_run_hyprctl(["clients", "-j"]))
    out = []
    for c in raw:
        at = c.get("at") or [0, 0]
        size = c.get("size") or [0, 0]
        ws = c.get("workspace") or {}
        out.append(WindowInfo(
            address=str(c.get("address", "")),
            title=str(c.get("title", "")),
            x=int(at[0]), y=int(at[1]),
            w=int(size[0]), h=int(size[1]),
            floating=bool(c.get("floating", False)),
            workspace_id=int(ws.get("id", 0)),
            monitor=int(c.get("monitor", -1)),
            focus_history_id=int(c.get("focusHistoryID", 9999)),
            hidden=bool(c.get("hidden", False)),
        ))
    return out


def get_visible_workspace_ids() -> set[int]:
    raw = json.loads(_run_hyprctl(["monitors", "-j"]))
    ids: set[int] = set()
    for m in raw:
        aw = m.get("activeWorkspace") or {}
        if "id" in aw:
            ids.add(int(aw["id"]))
    return ids


def get_monitor_active_workspaces() -> dict[str, int]:
    """Map monitor name -> its active workspace id."""
    raw = json.loads(_run_hyprctl(["monitors", "-j"]))
    out: dict[str, int] = {}
    for m in raw:
        aw = m.get("activeWorkspace") or {}
        if "id" in aw and m.get("name"):
            out[str(m["name"])] = int(aw["id"])
    return out


def get_active_window_address() -> str | None:
    try:
        raw = json.loads(_run_hyprctl(["activewindow", "-j"]))
        addr = raw.get("address")
        return str(addr) if addr else None
    except Exception:
        return None


def visible_windows(address: str | None = None) -> list[WindowInfo]:
    """Windows on the currently visible workspaces (plus optional filter)."""
    active_ws = get_visible_workspace_ids()
    out = []
    for w in get_clients():
        if not w.address or w.w <= 0 or w.h <= 0:
            continue
        if address is not None and w.address != address:
            continue
        if w.hidden:
            continue
        if w.workspace_id not in active_ws:
            continue
        out.append(w)
    return out


def window_at(global_x: float, global_y: float, address: str | None = None) -> WindowInfo | None:
    """Topmost visible window containing the global point."""
    candidates = [w for w in visible_windows(address) if w.contains(global_x, global_y)]
    if not candidates:
        return None
    # focusHistoryID 0 = most recently focused; treat -1/unknown as low priority.
    candidates.sort(key=lambda w: (w.focus_history_id if w.focus_history_id >= 0 else 9999))
    return candidates[0]


# ---------------------------------------------------------------- Lua actions
def _lua_eval(code: str, dry_run: bool = False) -> bool:
    if dry_run:
        print(f"[dry-run] lua: {code.strip()}")
        return True
    try:
        r = subprocess.run(["hyprctl", "eval", code], capture_output=True, text=True, timeout=2.0)
        out = (r.stdout or "").strip()
        if r.returncode != 0 or out.startswith("error"):
            return False
        return True
    except (OSError, subprocess.SubprocessError):
        return False


_FIND_WIN = '''
local function findwin(addr)
  for _, w in ipairs(hl.get_windows()) do
    if tostring(w.address) == addr then return w end
  end
  return nil
end
'''


def focus_window(address: str, dry_run: bool = False) -> bool:
    code = _FIND_WIN + f'''
local w = findwin("{address}")
if w then hl.dispatch(hl.dsp.focus({{window = w}})) end
'''
    return _lua_eval(code, dry_run)


def set_floating(address: str, floating: bool, dry_run: bool = False) -> bool:
    # Hyprland 0.57's window.float action argument acts like a toggle; check
    # the current floating state and only toggle when it differs.
    want = "true" if floating else "false"
    code = _FIND_WIN + f'''
local w = findwin("{address}")
if w and w.floating ~= {want} then
  hl.dispatch(hl.dsp.window.float({{window = w}}))
end
'''
    return _lua_eval(code, dry_run)


def move_window_pixel(address: str, x: float, y: float, dry_run: bool = False) -> bool:
    code = _FIND_WIN + f'''
local w = findwin("{address}")
if w then hl.dispatch(hl.dsp.window.move({{window = w, x = {int(round(x))}, y = {int(round(y))}, relative = false}})) end
'''
    return _lua_eval(code, dry_run)


def swap_windows(address_a: str, address_b: str, dry_run: bool = False) -> bool:
    code = _FIND_WIN + f'''
local wa = findwin("{address_a}")
local wb = findwin("{address_b}")
if wa and wb then hl.dispatch(hl.dsp.window.swap({{window = wa, target = wb}})) end
'''
    return _lua_eval(code, dry_run)


def move_window_to_workspace(address: str, workspace_id: int, dry_run: bool = False) -> bool:
    """Move a window to a workspace (on its monitor, keeping it tiled)."""
    code = _FIND_WIN + f'''
local w = findwin("{address}")
if w then hl.dispatch(hl.dsp.window.move({{window = w, workspace = {int(workspace_id)}}})) end
'''
    return _lua_eval(code, dry_run)


def move_window_direction(address: str, direction: str, dry_run: bool = False) -> bool:
    """Move a window one step in a direction in the tiling layout."""
    code = _FIND_WIN + f'''
local w = findwin("{address}")
if w then hl.dispatch(hl.dsp.window.move({{window = w, direction = "{direction}"}})) end
'''
    return _lua_eval(code, dry_run)
