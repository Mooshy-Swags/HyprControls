# HyprControls

Webcam hand-gesture control for [Hyprland](https://hyprland.org/): point at
windows with your finger, dwell to focus, and grab-and-place windows with your
hand.

> **Proof of concept:** This is an experimental prototype built to explore
> webcam hand-pointing for a tiling window manager, not a proper or polished
> tool. Expect rough edges, calibration sensitivity, limited gestures, and
> breaking changes.

The project is built in stages:

1. **Tracking** — webcam → MediaPipe hand landmarks → stable hand skeleton and
   3D pointing ray.
2. **Pointing calibration & tester** — calibrate where your index finger points
   in 3D space on each monitor, then visualise the predicted point live.
3. **Gesture daemon** — turns finger pointing + fist grab/release into Hyprland
   window actions (focus, move between monitors, rearrange tiles).

The full design notes live in [`PLAN.md`](PLAN.md).

> **Status:** early prototype. Gesture set is intentionally small: pointing,
> grab and drop. Palm-facing pointing, swipes and scrolling were trialled and
> removed for now.

---

## Requirements

- **Hyprland 0.57.x** (uses the Lua `hl.dsp` IPC API via `hyprctl eval` and
  `hyprctl clients/monitors -j`).
- A Wayland session (the overlay apps use Qt's native Wayland backend with
  `QScreen` fullscreen windows).
- A webcam (`/dev/video0`, 1280×720 MJPG recommended).
- **Python 3.12** managed by [`uv`](https://docs.astral.sh/uv/).
- Models (not committed; download into `models/`):
  ```bash
  mkdir -p models
  curl -sSfL -o models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  curl -sSfL -o models/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
  ```

## Install

```bash
uv sync
```

This installs the package and its CLI entry points:

| Command | Purpose |
|---|---|
| `hyprcontrols-calibrate` | Pointing calibration overlay (fresh or edit specific targets) |
| `hyprcontrols-test` | Live pointing tester with crosshair + camera skeleton preview |
| `hyprcontrols-daemon` | Headless gesture daemon that acts on Hyprland windows |
| `hyprcontrols-spike` | Low-level tracking debug view (skeleton, angles, FPS) |

## Quick start

```bash
# 1. Calibrate finger pointing (opens fullscreen targets on every monitor)
uv run hyprcontrols-calibrate

# 2. Check where it thinks you're pointing (live crosshair on the monitors)
uv run hyprcontrols-test

# 3. Dry-run the daemon first, then run it live
uv run hyprcontrols-daemon --dry-run -v
uv run hyprcontrols-daemon
```

Run only one camera app at a time (tester and daemon both need the webcam).

---

## Calibration

`hyprcontrols-calibrate` shows a grid of targets (default 3×3 per monitor) on
the real screens. Hold your pointing hand at your normal seating position and
point your **index finger** at the highlighted target, then press **SPACE** to
capture. Each target needs **3 readings from different hand positions/angles**
(`--readings`). `BACKSPACE` undoes the previous reading; `S` or the on-screen
**SKIP TARGET** button discards the current target; `ESC` quits.

When finished it:

- Triangulates each target from its reading rays into a 3D point.
- Fits a monitor plane `P(u,v) = origin + u·u_axis + v·v_axis` per monitor.
- Prints per-monitor **train**, **leave-one-out** (px) and **plane RMS** (mm)
  errors.
- Estimates the camera **horizontal FOV** by fitting monitor dimensions to the
  physical sizes reported by EDID (`hyprctl monitors -j`), with multi-angle ray
  consistency as a guard/fallback. The FOV and all raw reading landmarks are
  stored in the profile.
- Saves the profile to `~/.config/hyprcontrols/calibration.json` (override with
  `--profile PATH`).

### Re-calibrating specific targets (edit mode)

If a profile already exists, `hyprcontrols-calibrate` starts in **edit mode**:

- Green markers = targets with readings; open markers = missing.
- **Click a marker** (or use arrow keys to move the yellow highlight and press
  **Enter**) to recalibrate **only that target**. After its 3 readings, the
  profile is refitted from the old samples for all other targets + the new
  readings for this one, saved immediately, and the app returns to edit mode.
- `ESC` while recalibrating a single target cancels and keeps the previous
  readings; `S`/skip does the same.
- **`A`** recalibrates everything from scratch; `--fresh` on the command line
  forces fresh mode. Use `--fresh` if you want a new FOV estimate.

Useful options: `--grid N` (e.g. 4/5), `--margin 0.12`, `--hand left`,
`--camera 0`, `--width 1280 --height 720`, `--readings 3`, `--fov DEG`,
`--no-face-guard`, `--profile PATH`.

## Tester

`hyprcontrols-test` loads the profile and overlays a dark tester screen on each
monitor:

- Live crosshair on the predicted monitor with local/global pixel coordinates,
  predicted monitor name, ray distance, and whether the point is inside the
  monitor bounds.
- Camera preview (top-right, unmirrored) with hand skeletons; the selected
  pointing hand is green.
- Warnings if the monitor layout changed since calibration or a monitor lacks
  calibration.
- `ESC` / `Q` quits.

This is the quickest way to verify pointing accuracy before running the daemon.

## Gesture daemon

`hyprcontrols-daemon` is a headless, shell-agnostic daemon that runs the camera
tracker and issues Hyprland actions. **Finger pointing only.**

### Gestures

| Gesture | Action |
|---|---|
| **Point** (index finger extended) and hold ~0.35 s on a window | Dwell-focus that window |
| **Close hand into a fist while pointing** | **GRAB** the window under the last pointing position (median of recent pointing frames) |
| **Move hand, then point the index finger at a destination** | **RELEASE**: after a settle delay (0.35 s) and continuous pointing hold (0.25 s), the grabbed window moves to the destination |

While waiting for the destination pointing pose, pointing is ignored for
`--place-delay` seconds so the finger has time to align; the destination is the
median of the settled pointing samples. If no stable pointing arrives within
`--drop-timeout`, the drop is cancelled and the window is left untouched.

### Destination behaviour

- **Floating window** → moves to the pointed pixel position (grab offset
  preserved). `--tiled-mode float` makes a grabbed *tiled* window float and move
  to the pointed pixel too.
- **Tiled window, destination on another monitor** → moves the window to the
  destination monitor's active workspace, so it becomes another tile there
  (no swap).
- **Tiled window, destination on the same monitor** (`--tiled-mode move`,
  default): screen is broken into drop locations based on tiled window count,
  and the window is rearranged with `SUPER+SHIFT+arrow`-style directional moves
  (`window.move direction=…`):
  - **2 tiled windows**: four side zones (top / bottom / left / right of the
    monitor centre). E.g. side-by-side, grab the right window, point top →
    `up` → the grabbed window becomes the top tile.
  - **3+ tiled windows**: four corner quadrants (top-left, top-right,
    bottom-left, bottom-right). Pointing selects the quadrant; the daemon
    issues directional moves step by step (checking geometry between moves)
    until the window is in that quadrant.
  - A small deadzone around the grab point avoids accidental rearrangement;
    destinations beyond one desktop-size margin around the layout are ignored.
- **Face guard**: MediaPipe FaceLandmarker tracks the head; a "hand" detection
  overlapping the face is rejected only if it is at roughly the same depth as
  the face (a real hand in front of the face is kept).

### Options

```
--profile PATH          calibration profile (default ~/.config/hyprcontrols/calibration.json)
--camera N              camera index (default 0)
--width/--height/--fps  capture settings (default 1280x720@30)
--hand right|left       pointing hand (default from profile)
--fov DEG               override profile camera FOV for live rays
--min-confidence F      MediaPipe confidence threshold (default 0.4)
--dwell SECONDS         focus dwell time (default 0.35)
--tiled-mode move|float tiled drop behaviour (default move)
--drop-timeout SECONDS  wait for destination pointing after release (default 2.5)
--place-delay SECONDS   ignore pointing right after release (default 0.35)
--place-settle SECONDS  continuous pointing hold required (default 0.25)
--grab-window SECONDS   recent pointing history median for grab point (default 0.20)
--dry-run               log intended actions without dispatching
--no-focus              disable dwell-to-focus
--log PATH              action log (default /tmp/hyprcontrols-daemon.log)
--verbose / -v          print actions to the console too
```

Actions are logged to `/tmp/hyprcontrols-daemon.log` (`FOCUS`, `EVENT GRAB`,
`GRAB …`, `RELEASE …`, `destination settled …`, `DROP … MOVE …`/`REORDER …`).

## Tracking debug view

`hyprcontrols-spike` is the original P1.0 debug window: camera preview,
skeleton, pointing pose, fingertip/direction vectors, depth proxies, FPS and
inference time. It writes a detailed log to `/tmp/hyprcontrols-spike.log`
(`--log PATH`, `--verbose`). Useful for tuning thresholds or checking a camera.

---

## How it works

- **Capture** (`vision/capture.py`): OpenCV V4L2 capture (MJPG 1280×720@30,
  disables dynamic framerate in dim light).
- **Tracking** (`vision/tracker.py`): MediaPipe `HandLandmarker` (up to 2
  hands, 21 image + world landmarks). Adaptive landmark smoothing in
  `vision/live.py` damps jitter before pose detection and ray math.
- **Pointing pose** (`vision/pointing.py`): index finger considered extended if
  its 3D joint-angle score OR fingertip reach exceeds thresholds; the other
  fingers must not be extended. A temporal gate adds hysteresis.
- **3D ray** (`vision/geometry.py`): `solvePnP` between world and image
  landmarks (SQPNP + LM refinement, reprojection sanity check) gives the
  fingertip position and camera-frame finger direction. The finger direction is
  the principal axis of the index finger chain (MCP→PIP→DIP→TIP). Adaptive
  `RayFilter` smooths the ray and rejects single-frame jumps.
- **Calibration** (`calibration/model.py`): multi-angle rays are triangulated
  per target; monitor planes are fit in 3D; prediction ray-casts the live ray
  against each monitor plane and converts the intersection to monitor-local
  `(u,v)` and global pixels. Profile version 2.
- **Gestures** (`vision/gestures.py`): static pose classification
  (`point`/`fist`/`open_palm`/`other`) + debounced state machine emitting
  `grab` on `open_palm|point → fist` and `release` on leaving `grabbing`.
- **Hyprland** (`hypr/actions.py`, `hypr/monitors.py`): window list/geometry
  queries via `hyprctl clients/monitors -j`, actions via Hyprland 0.57 Lua IPC
  (`hl.dispatch(hl.dsp.focus/window.move/window.float/window.swap)`).
- **UI** (`ui/overlay.py`, `calibration/app.py`, `apps/tester.py`): Qt Wayland
  frameless fullscreen windows bound to each monitor's `QScreen`.

## Project layout

```
HyprControls/
├── README.md
├── PLAN.md
├── pyproject.toml
├── uv.lock
├── models/                  # downloaded models (gitignored)
│   ├── hand_landmarker.task
│   └── face_landmarker.task
└── src/hyprcontrols/
    ├── __init__.py
    ├── vision/              # camera → hand → pointing ray → gestures
    │   ├── capture.py       # V4L2/OpenCV capture
    │   ├── tracker.py       # MediaPipe hand + head landmarkers
    │   ├── geometry.py      # PnP 3D rays, ray filtering
    │   ├── pointing.py      # pointing pose + finger extension cues
    │   ├── gestures.py      # pose classifier + grab/release state machine
    │   └── live.py          # background tracking thread + snapshots
    ├── calibration/         # 3D calibration model + calibration app
    │   ├── model.py         # triangulation, plane fit, ray-cast prediction, profile IO
    │   └── app.py           # calibration overlay UI (fresh / edit mode)
    ├── hypr/                # Hyprland integration
    │   ├── monitors.py      # hyprctl monitor geometry (logical + physical/EDID)
    │   └── actions.py       # Lua IPC dispatch wrappers (focus/move/float/swap)
    ├── ui/
    │   └── overlay.py       # Qt fullscreen overlay windows, panels, preview
    └── apps/                # entry points
        ├── daemon.py        # gesture daemon (focus/grab/drop)
        ├── tester.py        # live pointing tester
        └── spike.py         # low-level tracking debug view
```

## Profile format

`~/.config/hyprcontrols/calibration.json` (version 2):

- `camera`: capture info + `hfov_deg` (estimated or provided), `fov_estimated`,
  `fov_source`.
- `monitors[]`: name, logical rect `(x,y,w,h)`, physical size (EDID mm),
  3D plane `origin`, `u_axis`, `v_axis`, raw `samples` (target norm/px,
  reading index, ray origin/direction, image + world landmarks), and fit
  quality (`train_error_px`, `loo_error_px`, `plane_rms_m`).

## Troubleshooting

- **Pointing wildly off / calibration errors in the hundreds of pixels**:
  check the calibration/tester first. Monitor planes reconstructed from rays
  near the camera plane are sensitive to ray noise; use good hand visibility,
  vary hand angles/positions between readings, avoid skipping too many targets,
  and make sure the FOV estimated is sensible. Re-run a full calibration
  (`--fresh`) if selective fixes don't reduce the reported train/LOO errors.
- **Hand lost near face**: the head tracker keeps real hands in front of the
  face (depth-aware). `--no-face-guard` disables it for debugging.
- **Wayland/Qt window issues**: ensure `QT_QPA_PLATFORM` is not forced to
  `xcb`; the overlay apps need Qt's Wayland backend for per-monitor fullscreen.
- **Hyprland IPC differences**: this project targets Hyprland 0.57's Lua
  dispatchers; older/newer versions may need adjustments in `hypr/actions.py`.
- **Camera**: use `v4l2-ctl --list-devices` to find the right `/dev/videoN`;
  pass `--camera N` to apps. Some cameras need
  `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0` (applied
  automatically by the capture module when available).

## Known limitations / next steps

- Calibration/pointing accuracy is the main limiting factor; the 3D model
  currently assumes a pinhole camera without lens distortion and a single
  pointing ray per reading.
- The gesture vocabulary is intentionally minimal (point, grab, drop).
- Only Hyprland is supported (window actions use Hyprland's Lua IPC).
- Per-device calibration profiles are stored at one default path; you can
  manage multiple profiles with `--profile PATH`.
