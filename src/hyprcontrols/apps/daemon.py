"""HyprControls daemon: finger pointing + fist grab/place -> Hyprland actions.

Gesture flow (finger pointing only; palm detection removed):
  - Point with the index finger: after a short dwell, focus the window under
    the pointing position.
  - Close the hand into a FIST while pointing: GRAB the window under that
    last pointing position.
  - Move your hand, then release by pointing with the index finger at the
    destination (open hand / extend the index): the grabbed window moves
    there (floating windows move to that point; tiled windows move to the
    destination monitor's active workspace by default, adding a tile there).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from ..calibration.model import CalibrationProfile, Prediction, default_profile_path
from ..hypr.actions import (
    WindowInfo,
    focus_window,
    get_active_window_address,
    get_clients,
    get_monitor_active_workspaces,
    get_visible_workspace_ids,
    move_window_direction,
    move_window_pixel,
    move_window_to_workspace,
    set_floating,
)
from ..hypr.monitors import get_monitors
from ..vision.live import LiveTracker, Snapshot


@dataclass
class HeldWindow:
    address: str
    title: str
    floating: bool
    mode: str  # 'drag' (floating/float move) | 'tiled_move' (tiled -> monitor workspace)
    offset_x: float  # grab_point - window origin (for 'drag')
    offset_y: float
    grab_x: float = 0.0
    grab_y: float = 0.0


@dataclass
class PendingDrop:
    held: HeldWindow
    deadline: float
    release_time: float
    accept_after: float
    samples: list[tuple[float, float, float, str]] = field(default_factory=list)
    last_sample_t: float = 0.0


class Daemon:
    def __init__(self, profile: CalibrationProfile, tracker: LiveTracker, *,
                 dry_run: bool = False, dwell: float = 0.35,
                 tiled_mode: str = "move", drop_timeout: float = 2.5,
                 place_delay: float = 0.35, place_settle: float = 0.25,
                 grab_window: float = 0.20,
                 log_path: str | None = None, verbose: bool = False) -> None:
        self.profile = profile
        self.tracker = tracker
        self.dry_run = dry_run
        self.dwell = dwell
        self.tiled_mode = tiled_mode  # 'move' (tiled move to monitor) | 'float'
        self.drop_timeout = drop_timeout
        self.place_delay = place_delay
        self.place_settle = place_settle
        self.grab_window = grab_window
        self.verbose = verbose

        self._log_f = open(log_path, "w", buffering=1) if log_path else None
        self._last_event_id = 0
        self._last_pred: tuple[Prediction, float] | None = None
        self._held: HeldWindow | None = None
        self._pending: PendingDrop | None = None
        self._focus_candidate: str | None = None
        self._focus_since = 0.0
        self._focused_addr: str | None = None
        self._win_cache: list[WindowInfo] | None = None
        self._win_cache_t = 0.0
        self._point_history: deque[tuple[float, Prediction]] = deque(maxlen=40)
        self._last_snap_ts = 0.0
        self._last_tracker_error: str | None = None

    # ------------------------------------------------------------------ logging
    def log(self, msg: str, important: bool = False) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S.%f')[:-3]} {msg}"
        if self._log_f is not None:
            self._log_f.write(line + "\n")
        if important or self.verbose:
            print(line, flush=True)

    def close(self) -> None:
        if self._log_f is not None:
            self._log_f.close()
            self._log_f = None

    # ------------------------------------------------------------------ helpers
    def _predict_ray(self, origin, direction) -> Prediction | None:
        try:
            return self.profile.predict(origin, direction)
        except Exception:
            return None

    def _visible_windows(self, force: bool = False) -> list[WindowInfo]:
        now = time.monotonic()
        if (not force and self._win_cache is not None
                and now - self._win_cache_t < 0.12):
            return self._win_cache
        try:
            active_ws = get_visible_workspace_ids()
            out = []
            for w in get_clients():
                if not w.address or w.w <= 0 or w.h <= 0 or w.hidden:
                    continue
                if w.workspace_id not in active_ws:
                    continue
                out.append(w)
            self._win_cache = out
            self._win_cache_t = now
            return out
        except Exception as exc:
            self.log(f"window query failed: {exc}")
            return self._win_cache or []

    @staticmethod
    def _window_at(windows: list[WindowInfo], gx: float, gy: float,
                   exclude: str | None = None) -> WindowInfo | None:
        cands = [w for w in windows
                 if w.address != exclude and w.contains(gx, gy)]
        if not cands:
            return None
        cands.sort(key=lambda w: (w.focus_history_id if w.focus_history_id >= 0 else 9999))
        return cands[0]

    # ------------------------------------------------------------------ actions
    def _on_grab(self, snap: Snapshot) -> None:
        if self._held is not None or self._pending is not None:
            return
        now = time.monotonic()
        if self._last_pred is None or now - self._last_pred[1] > 1.0:
            self.log("GRAB ignored: no recent finger pointing prediction")
            return
        pred, latest_t = self._last_pred
        # Median of recent stable pointing predictions (timing padding so the
        # pointing direction has settled before we pick the window).
        hist = [(t, p) for t, p in self._point_history
                if t >= latest_t - self.grab_window]
        if hist:
            xs = sorted(p.global_px[0] for _t, p in hist)
            ys = sorted(p.global_px[1] for _t, p in hist)
            mid = len(hist) // 2
            gx = xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])
            gy = ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])
            pred = hist[-1][1]
        else:
            gx, gy = pred.global_px
        windows = self._visible_windows(force=True)
        win = self._window_at(windows, gx, gy)
        if win is None:
            self.log(f"GRAB ignored: no window under finger point ({gx:.0f},{gy:.0f})")
            return

        if win.floating or self.tiled_mode == "float":
            mode = "drag"
            offset_x = gx - win.x
            offset_y = gy - win.y
        else:
            mode = "tiled_move"
            offset_x = offset_y = 0.0

        self._held = HeldWindow(
            address=win.address,
            title=win.title,
            floating=win.floating,
            mode=mode,
            offset_x=offset_x,
            offset_y=offset_y,
            grab_x=gx,
            grab_y=gy,
        )
        self._focus_candidate = None
        self._focused_addr = None
        if mode == "drag":
            kind = "floating move" if win.floating else "tiled -> float on drop"
            self.log(f"GRAB {win.title!r} ({kind}; finger=({gx:.0f},{gy:.0f}))", important=True)
        else:
            self.log(f"GRAB {win.title!r} (tiled: point at destination monitor to move; "
                     f"finger=({gx:.0f},{gy:.0f}), monitor={win.monitor})", important=True)
        focus_window(win.address, dry_run=self.dry_run)

    def _on_release(self, snap: Snapshot) -> None:
        held = self._held
        if held is None:
            return
        self._held = None
        now = time.monotonic()
        self._pending = PendingDrop(
            held=held,
            deadline=now + self.drop_timeout,
            release_time=now,
            accept_after=now + self.place_delay,
        )
        self.log(f"RELEASE {held.title!r}: point with your index finger at the "
                 f"destination (settle {self.place_delay:.2f}s + "
                 f"{self.place_settle:.2f}s hold; timeout {self.drop_timeout:.1f}s)",
                 important=True)

    def _resolve_drop(self, gx: float, gy: float, monitor_name: str) -> None:
        pending = self._pending
        if pending is None:
            return
        held = pending.held
        self._pending = None
        if held.mode == "drag":
            nx = gx - held.offset_x
            ny = gy - held.offset_y
            if not held.floating:
                self.log(f"DROP {held.title!r}: float + move to ({nx:.0f},{ny:.0f})",
                         important=True)
                set_floating(held.address, True, dry_run=self.dry_run)
                if not self.dry_run:
                    time.sleep(0.03)
            else:
                self.log(f"DROP {held.title!r}: move to ({nx:.0f},{ny:.0f}) "
                         f"(destination=({gx:.0f},{gy:.0f}))", important=True)
            move_window_pixel(held.address, nx, ny, dry_run=self.dry_run)
        elif held.mode == "tiled_move":
            # Tiled drop:
            #  - different monitor: move window to that monitor's active
            #    workspace (adds a tile there instead of swapping).
            #  - same monitor: move the window in the general pointed
            #    direction, like SUPER+SHIFT+arrow (hyprland movewindow).
            try:
                monitors = get_monitors()
                mons_ws = get_monitor_active_workspaces()
            except Exception as exc:
                self.log(f"DROP {held.title!r}: monitor query failed: {exc}")
                return

            # Overall desktop bounding box + generous margin for near-misses.
            if monitors:
                min_x = min(m.x for m in monitors)
                min_y = min(m.y for m in monitors)
                max_x = max(m.x + m.w for m in monitors)
                max_y = max(m.y + m.h for m in monitors)
                margin_x = 1.0 * (max_x - min_x)
                margin_y = 1.0 * (max_y - min_y)
                if not (min_x - margin_x <= gx <= max_x + margin_x
                        and min_y - margin_y <= gy <= max_y + margin_y):
                    self.log(f"DROP {held.title!r}: destination ({gx:.0f},{gy:.0f}) "
                             f"is completely out of screen range; no move", important=True)
                    return
                containing = next((m for m in monitors
                                   if m.x <= gx < m.x + m.w and m.y <= gy < m.y + m.h), None)
                dest_monitor = containing.name if containing is not None else monitor_name
            else:
                dest_monitor = monitor_name

            ws_id = mons_ws.get(dest_monitor)
            if ws_id is None:
                self.log(f"DROP {held.title!r}: destination monitor {dest_monitor!r} not found")
                return

            current = None
            for w in self._visible_windows(force=True):
                if w.address == held.address:
                    current = w
                    break
            if current is None:
                self.log(f"DROP {held.title!r}: grabbed window not found; no move")
                return

            if current.workspace_id != ws_id:
                self.log(f"DROP {held.title!r}: MOVE to monitor {dest_monitor} "
                         f"workspace {ws_id} (destination=({gx:.0f},{gy:.0f}))",
                         important=True)
                move_window_to_workspace(held.address, ws_id, dry_run=self.dry_run)
                return

            # Same monitor/workspace: break the screen into possible tiling
            # drop locations based on the current window count.
            mgeo = next((m for m in monitors if m.name == dest_monitor), None)
            if mgeo is None:
                self.log(f"DROP {held.title!r}: no geometry for monitor {dest_monitor}")
                return
            # Deadzone: releasing without moving away from the grab point
            # should not rearrange anything.
            dead = 0.03 * min(mgeo.w, mgeo.h)
            if ((gx - held.grab_x) ** 2 + (gy - held.grab_y) ** 2) ** 0.5 < dead:
                self.log(f"DROP {held.title!r}: destination is still at the grab point; no move",
                         important=True)
                return
            others = [w for w in self._visible_windows(force=True)
                      if w.address != held.address and not w.floating
                      and w.workspace_id == ws_id]
            n_total = len(others) + 1
            pu = (gx - mgeo.x) / mgeo.w
            pv = (gy - mgeo.y) / mgeo.h
            if n_total <= 1:
                self.log(f"DROP {held.title!r}: no other tiled windows on "
                         f"{dest_monitor} to rearrange with; no move", important=True)
                return
            if n_total == 2:
                # 2 windows: four side placements (left/right/top/bottom).
                # Divide the monitor into four regions around the centre.
                dx = pu - 0.5
                dy = pv - 0.5
                if abs(dx) >= abs(dy):
                    direction = "right" if dx > 0 else "left"
                else:
                    direction = "down" if dy > 0 else "up"
                self.log(f"DROP {held.title!r}: MOVE {direction} on {dest_monitor} "
                         f"workspace {ws_id} (2-window side zone; "
                         f"destination=({gx:.0f},{gy:.0f}))", important=True)
                move_window_direction(held.address, direction, dry_run=self.dry_run)
            else:
                # 3+ windows: four corner quadrants. Pointing chooses the
                # target quadrant; directional moves place the window there.
                col = "left" if pu < 0.5 else "right"
                row = "top" if pv < 0.5 else "bottom"
                self.log(f"DROP {held.title!r}: MOVE to {row}-{col} corner on "
                         f"{dest_monitor} workspace {ws_id} ({n_total} windows; "
                         f"destination=({gx:.0f},{gy:.0f}))", important=True)
                moves = self._move_tiled_to_quadrant(held.address, mgeo, col, row)
                self.log(f"  directional moves: {moves if moves else ['(already there)']}")

    def _move_tiled_to_quadrant(self, address: str, mon, col: str, row: str) -> list[str]:
        """Move a tiled window toward a target quadrant with directional
        movewindow commands (like SUPER+SHIFT+arrow), checking geometry after
        each step. Returns the list of directions sent."""
        moves: list[str] = []
        mon_cx = mon.x + mon.w / 2.0
        mon_cy = mon.y + mon.h / 2.0
        eps_x = 0.03 * mon.w
        eps_y = 0.03 * mon.h
        for _step in range(4):
            current = next((w for w in self._visible_windows(force=True)
                            if w.address == address), None)
            if current is None:
                break
            cx = current.x + current.w / 2.0
            cy = current.y + current.h / 2.0
            col_ok = (cx < mon_cx - eps_x) if col == "left" else (cx > mon_cx + eps_x)
            row_ok = (cy < mon_cy - eps_y) if row == "top" else (cy > mon_cy + eps_y)
            if col_ok and row_ok:
                break
            if not col_ok:
                direction = "left" if col == "left" else "right"
            else:
                direction = "up" if row == "top" else "down"
            moves.append(direction)
            move_window_direction(address, direction, dry_run=self.dry_run)
            if self.dry_run:
                break
            time.sleep(0.07)
        return moves

    def _do_focus(self, address: str, title: str) -> None:
        try:
            active = get_active_window_address()
        except Exception:
            active = None
        if active == address:
            self._focused_addr = address
            return
        self.log(f"FOCUS {title!r} ({address})", important=True)
        focus_window(address, dry_run=self.dry_run)
        self._focused_addr = address

    # -------------------------------------------------------------------- loop
    def process(self, snap: Snapshot) -> None:
        if snap.ts == self._last_snap_ts:
            return
        self._last_snap_ts = snap.ts
        now = time.monotonic()
        if snap.error and snap.error != self._last_tracker_error:
            self._last_tracker_error = snap.error
            self.log(f"TRACKER ERROR: {snap.error}", important=True)
        elif not snap.error:
            self._last_tracker_error = None

        # Fresh pointing prediction (only when raw pointing with a ray).
        pred_now: Prediction | None = None
        if snap.hand_present and snap.pointing and snap.ray is not None:
            pr = self._predict_ray(snap.ray.origin, snap.ray.direction)
            if pr is not None:
                self._last_pred = (pr, now)
                self._point_history.append((now, pr))
                pred_now = pr
        # prune old pointing history
        while self._point_history and now - self._point_history[0][0] > 1.0:
            self._point_history.popleft()

        # Process one-shot gesture events exactly once.
        if snap.event_id != self._last_event_id:
            self._last_event_id = snap.event_id
            ev = snap.gesture_event
            if ev:
                self.log(f"EVENT {ev.upper()} (pose={snap.pose.label if snap.pose else '-'})")
            if ev == "grab":
                self._on_grab(snap)
            elif ev == "release":
                self._on_release(snap)

        # Waiting for the destination pointing gesture after release:
        # ignore pointing until accept_after (let the finger settle), then
        # require a continuous pointing hold for place_settle seconds and use
        # the median destination.
        if self._pending is not None:
            pending = self._pending
            if now > pending.deadline:
                held = pending.held
                self._pending = None
                self.log(f"DROP {held.title!r} cancelled: no stable destination "
                         f"pointing within {self.drop_timeout:.1f}s")
                return
            if now < pending.accept_after:
                return
            if pred_now is not None:
                if pending.samples and now - pending.last_sample_t > 0.20:
                    pending.samples.clear()
                pending.samples.append((now, pred_now.global_px[0],
                                        pred_now.global_px[1], pred_now.monitor))
                pending.last_sample_t = now
                if len(pending.samples) >= 2:
                    span = pending.samples[-1][0] - pending.samples[0][0]
                    if span >= self.place_settle:
                        xs = sorted(x for _t, x, _y, _m in pending.samples)
                        ys = sorted(y for _t, _x, y, _m in pending.samples)
                        mid = len(pending.samples) // 2
                        gx = xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])
                        gy = ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])
                        # most common monitor in samples
                        mons_seen = [m for _t, _x, _y, m in pending.samples]
                        mon = max(set(mons_seen), key=mons_seen.count)
                        self.log(f"destination settled: ({gx:.0f},{gy:.0f}) on {mon} "
                                 f"over {span:.2f}s / {len(pending.samples)} samples")
                        self._resolve_drop(gx, gy, mon)
            elif pending.samples and now - pending.last_sample_t > 0.20:
                pending.samples.clear()
            return

        # Holding the grabbed state: no pointer action until release.
        if self._held is not None:
            return

        # Dwell-to-focus with finger pointing.
        if pred_now is None or not snap.pointing:
            self._focus_candidate = None
            self._focused_addr = None
            return
        gx, gy = pred_now.global_px
        win = self._window_at(self._visible_windows(), gx, gy)
        if win is None:
            self._focus_candidate = None
            self._focused_addr = None
            return
        if win.address != self._focus_candidate:
            self._focus_candidate = win.address
            self._focus_since = now
        elif (win.address != self._focused_addr
              and now - self._focus_since >= self.dwell):
            self._do_focus(win.address, win.title)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HyprControls gesture daemon")
    parser.add_argument("--profile", default=str(default_profile_path()))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hand", choices=["right", "left"], default=None)
    parser.add_argument("--swap-handedness", action="store_true")
    parser.add_argument("--no-face-guard", action="store_true")
    parser.add_argument("--fov", type=float, default=None,
                        help="override calibration FOV (degrees)")
    parser.add_argument("--min-confidence", type=float, default=0.4)
    parser.add_argument("--dwell", type=float, default=0.35,
                        help="seconds to dwell before focusing a window")
    parser.add_argument("--tiled-mode", choices=["move", "float"], default="move",
                        help="dropping a tiled window: 'move' it to the destination "
                             "monitor/workspace or reorder on the same monitor (default), "
                             "or 'float' it and move to the point")
    parser.add_argument("--drop-timeout", type=float, default=2.5,
                        help="seconds after release to wait for destination pointing")
    parser.add_argument("--place-delay", type=float, default=0.35,
                        help="seconds after release to ignore pointing while the finger settles")
    parser.add_argument("--place-settle", type=float, default=0.25,
                        help="seconds of continuous pointing required to accept the destination")
    parser.add_argument("--grab-window", type=float, default=0.20,
                        help="seconds of recent pointing samples averaged (median) for the grab point")
    parser.add_argument("--dry-run", action="store_true",
                        help="log actions without dispatching them")
    parser.add_argument("--no-focus", action="store_true",
                        help="disable dwell-to-focus")
    parser.add_argument("--log", default="/tmp/hyprcontrols-daemon.log")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    try:
        profile = CalibrationProfile.load(args.profile)
    except Exception as exc:
        print(f"Could not load calibration profile {args.profile}: {exc}", file=sys.stderr)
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
        min_confidence=args.min_confidence,
        hfov_deg=hfov,
    ).start()
    daemon = Daemon(profile, tracker, dry_run=args.dry_run, dwell=args.dwell,
                    tiled_mode=args.tiled_mode, drop_timeout=args.drop_timeout,
                    place_delay=args.place_delay, place_settle=args.place_settle,
                    grab_window=args.grab_window,
                    log_path=args.log, verbose=args.verbose)
    if args.no_focus:
        daemon.dwell = float("inf")
    daemon.log(f"--- HyprControls daemon start | hand={hand} fov={hfov:.1f} "
               f"dwell={args.dwell}s tiled={args.tiled_mode} "
               f"drop_timeout={args.drop_timeout}s dry_run={args.dry_run} "
               f"profile={args.profile}")
    print(f"Daemon running (finger pointing + fist grab; profile={args.profile}, "
          f"hand={hand}, fov={hfov:.1f}, dry_run={args.dry_run}). Log: {args.log}. "
          f"Ctrl+C to quit.", flush=True)
    try:
        while True:
            snap = tracker.latest()
            daemon.process(snap)
            time.sleep(0.008)
    except KeyboardInterrupt:
        pass
    finally:
        daemon.log("--- daemon stop")
        daemon.close()
        tracker.close()


if __name__ == "__main__":
    main()
