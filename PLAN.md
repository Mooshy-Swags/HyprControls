# HyprControls — Project Plan

> **Status:** Draft v1 · 2026-12-19 · For discussion
> **Current focus:** Phase 1 — smart-board style finger-pointing & alignment

## 1. Vision

Use a webcam as a spatial input device for Hyprland. Hand gestures act on the
window manager directly, the way a touchscreen or a mouse would — but without
touching anything:

- **Point** at a window → it focuses.
- **Grab** a window → it follows your hand; release → it's placed.
- Works across **multiple monitors** as one continuous space.

Everything runs locally; no video leaves the machine.

### Staged approach

We build this in two phases:

- **Phase 1 — Pointing & alignment (smart-board style).** A standalone program
  that calibrates and continuously answers one question: *which monitor and
  which exact point on it is the user pointing at?* Displayed as a live
  crosshair on the real screens, with calibration targets and accuracy
  measurements. No window-manager actions yet.
- **Phase 2 — Gestures.** Built on top of Phase 1's pointing result: point to
  focus, grab to pick up, release to drop, across monitors.

Phase 1 de-risks the hardest part (accurate 2D pointing from a single webcam)
before any action can disturb the desktop.

### Constraints and design principles

- **Cross-device.** Must work on any of the user's machines. Camera is assumed
  to sit somewhere generally in front of the user; nothing about camera model,
  resolution, monitor layout, or placement is hardcoded. Calibration is
  stored per device/profile.
- **Hand + pointing direction first; empirical.** Start by finding a good
  hand tracker and seeing what it can actually do. Off-axis webcams (camera
  off to one side) make pure 2D mapping unreliable, so **depth estimation and
  3D pointing-vector math** are expected to be essential, especially for the
  main monitor. Body/user-anchor tracking is only a fallback if hand-only
  proves insufficient — not a committed stage.
- **CPU-light when idle.** When no hand/finger is in frame, back off tracking
  (lower detection rate or pause + cheap motion wake) instead of running the
  neural tracker at full rate. Return to full rate immediately when a hand
  appears.
- **Dense test points.** Use enough calibration targets that we can fit and
  compare mapping models (homography vs. nonlinear polynomial) and get a
  decent estimate of where the user points.
- **One hand.** All gestures are single-handed. Right hand is the default;
  a toggle enables left-hand calibration/use.
- **Shell-agnostic daemon.** The core is a separate, standalone daemon that
  tracks hand movements and sends commands to Hyprland's window management
  (tile positions, focus, etc.) over Hyprland IPC. It must not depend on any
  particular desktop shell (Quickshell, Waybar, etc.); any visual overlay is
  an optional client.

## 2. How it works (pipeline)

```
Webcam frame ──▶ Hand tracker ──▶ Pointing detector ──▶ Calibrated mapping ──▶ PointingResult
   ~30 fps        (landmarks)       (index-finger pose,   (per-monitor           {monitor, local_xy,
                                     fingertip, depth)     homography)           global_xy, conf}
                                                            │
Phase 2 only:                                               ▼
                                             Gesture state machine ──▶ Hyprland IPC
                                             (point/grab/drop)          (focus, move, swap)
```

Modules stay separated so the pointing pipeline can be tested visually and
offline, and Phase 2 consumes it as a library/stream without changing it.

## 3. Phase 1 — Smart-board pointing & alignment

**Goal:** Given a webcam frame, determine `(monitor, local pixel coords)` of the
point the user is aiming at — and prove it's accurate by drawing the live point
on the actual screens.

### 3.1 What "pointing" means

- **Pose:** index finger extended, other fingers curled (thumb free). We track
  21 landmarks; pose = finger-extension angles + hand orientation.
- **Anchor point:** the index fingertip is the aim point — that's what users
  intuitively aim with. The wrist / index-base landmarks provide the hand
  scale (depth cue) and the finger direction vector.
- **Finger direction & 3D pointing vector:** the ray from index base →
  fingertip. With an off-axis camera, 2D image direction is not enough — the
  finger's 3D direction in the *camera frame* is what matters. Candidate
  method: solvePnP between MediaPipe's world landmarks (hand-local metres) and
  image landmarks gives hand rotation + translation in camera coordinates
  (needs camera intrinsics; webcam FOV/intrinsics can be estimated during
  calibration). Then the pointing ray is `R · local_finger_dir` from the hand
  position.
- **Depth:** monocular depth cues available now: MediaPipe world landmarks
  give real hand size in metres; apparent hand size in the image gives
  `depth ∝ real_size / apparent_size` (inverse-depth proxy `hand_scale /
  world_hand_scale`). Also image-landmark `z` (relative to wrist) and the PnP
  translation. Exact absolute scale needs camera focal length — calibrate or
  assume a typical webcam FOV per device.
- **Intersection model:** ideal pointing target = intersection of the 3D
  pointing ray with each monitor's physical plane (in camera coordinates).
  Monitor planes / camera-to-screen transform come from calibration. This
  handles off-axis cameras and depth naturally, and is the likely path for
  accurate multi-monitor pointing if 2D/feature regression falls short.

### 3.2 Hand-only first: track, probe, then calibrate

Start from the minimum information that might work: **the hand and the
direction it is pointing**. We do not assume a body/pose tracker is needed;
first we find out what a good hand tracker gives us.

**Step 1 — Find a good hand tracker.** Evaluate candidates (MediaPipe
HandLandmarker, YOLO-pose hand keypoints, others) on: landmark stability in
the pointing pose, world-landmark (3D) quality, handedness accuracy,
FPS/latency, frame-edge behavior, and robustness to lighting/partial views.
Pick one and record what it reliably provides.

**Step 2 — Pointing-direction probe (go/no-go).** From the chosen tracker
derive: fingertip position (2D), hand scale, depth proxy, pointing direction
in 2D and in 3D (world landmarks / PnP pose estimate → camera-frame ray), and
image-landmark z. Prototype mapping fingertip + direction + depth onto the
monitors (including the off-axis-camera case and ray–plane intersection) and
test whether that is enough to tell *which monitor* and *where on it* the
user is aiming. If it is sufficient, proceed with hand-only calibration.

**CPU idle backoff.** Detection is the expensive part. When no hand/finger
is in frame, the loop drops to a low-rate detection cadence (or a cheap
motion/frame-difference gate wakes it) instead of invoking the tracker every
frame; as soon as a hand is detected it returns to full rate. The daemon
reports idle/active state so clients can show it.

**Fallback — body anchor (only if Step 2 fails):** track the user's body/seat
position (Pose/Face landmarks: shoulders, head, torso) and make the mapping
relative to that anchor. Kept in reserve, not built up front.

**Step 3 — Dense calibration grid:** show a denser target set per monitor
(e.g., 3×3 or 5×5 dots), displayed in a defined order. Since only one hand is
tracked, **the user confirms each sample with a keypress (e.g., Space, or
configurable) while pointing** — no dwell timer: point at the target, press
Space to capture that point, move to the next. The calibration client tells
the daemon "capture now" and the daemon takes the current hand sample(s).
Optionally, holding Space captures a short burst (or pressing again captures
another sample). Collect multiple samples per target and take a robust
median. Fit a mapping `hand features → monitor-local pixel` per monitor and
compare models:
- **Homography** (projective, 8 DOF) — classic smart-board model; robust with
  ≥ 4 non-collinear points.
- **Quadratic polynomial / thin-plate spline** — captures nonlinearity from
  depth, lens distortion, and pointing angle; needs many points, which the
  dense grid provides.

Choose per monitor by validation error; keep homography as the baseline.

**Storage:** one calibration profile per device (JSON): tracker name/version,
selected hand, per-monitor geometry, fitted model + camera-space hull of the
samples, timestamp. Re-calibrate when monitors move / layout changes, camera
changes, or the user changes seat.

**Hand preference:** all gestures are single-handed. Right hand is the default;
a config toggle switches calibration/use to the left hand. Calibrate each hand
separately and ignore the non-pointing hand if both are visible.

Assumption to validate: the fit absorbs the user's natural pointing depth
plane (fingertip floats in front of the screen, not on it). Accuracy depends
on consistent posture; moving closer/farther shifts the point. We'll measure
that drift in validation and add depth correction if significant (hand-size
normalization: fingertip spread relative to wrist→index-base distance).

### 3.3 Which monitor?

With side-by-side monitors, the fingertip's camera x mostly tells us the
monitor. Robust selection uses, in order:

1. **Calibrated region membership** — is the fingertip inside a monitor's
   calibration hull (plus margin)?
2. **Overlap / boundary case** — if in both hulls (or neither), score by:
   depth (hand appears smaller when pointing at the farther monitor), finger
   direction ray vs. monitor centroid, and distance to the monitor's
   calibrated hull. Low confidence → emit "uncertain", don't guess.
3. **Layout awareness** — the hulls are computed per monitor from actual
   layout geometry, so stacked / vertically offset / negative-coordinate
   monitors work without special-casing.

### 3.4 The alignment program (UI)

A small test harness so we can *see* it working on the physical screens:

- **Calibration mode:** target markers shown on each monitor in turn; live
  landmark debug view in a normal window (camera feed + skeleton + fingertip
  + collected samples) to confirm pose detection during calibration. User
  points at the highlighted target and confirms with **Space**; UI shows
  captured count / retry option per target. (Keyboard focus lives in the
  optional UI client; the daemon only receives "capture" requests over IPC.)
- **Live mode:** overlay crosshair rendered at the mapped point on the correct
  monitor in real time; shows monitor name and local/global coordinates;
  cursor-like smoothness (One Euro filter). Optional: highlight the monitor
  that was selected.
- **Validation mode:** random targets; user points at them; app records error
  = distance in monitor pixels between mapped point and target. Reports mean /
  95th percentile / max error per monitor and a small heat map. Saves a report
  so changes (smoothing, depth correction, more calibration points) can be
  compared objectively.
- **Headless daemon mode (shell-agnostic):** the core is a standalone daemon
  that depends on nothing from the desktop shell. It emits a `PointingResult`
  stream and, in Phase 2, sends window-management commands to Hyprland via
  Hyprland IPC. The overlay / calibration UI is an optional client connected
  over a local socket (Unix socket / IPC), so the daemon works on any
  machine even with no overlay running. Interface:
  `{monitor, local_x, local_y, global_x, global_y, confidence, timestamp}`.

Overlay implementation: Hyprland layer-shell surface per monitor
(`gtk4-layer-shell` / Quickshell) is the clean route; fallback for the first
spike is plain borderless fullscreen windows positioned by Hyprland rules, or
even a single-window OpenCV approximation while proving the math.

### 3.5 Phase-1 details to get right

- **Mirroring:** flip camera x so moving the finger right moves the point
  right; same for both hands.
- **Monitor geometry:** logical coords are `width/scale`, `height/scale`;
  honour `transform` (rotation) and arbitrary monitor `(x, y)` offsets,
  including negative ones. Global point = monitor origin + local logical
  point × scale.
- **Camera placement / FOV:** the webcam must see both the finger and enough
  of the gesture zone to cover both monitors. If the hand leaves the frame at
  the edges, calibration points may be unreachable — note in UI.
- **Stability:** pointing-pose hysteresis (enter/exit thresholds), dwell
  ~0.2–0.5 s before emitting a point, jitter filtering; report confidence.
- **Noise sources to measure:** hand rotation vs. fingertip, arm extension
  changing hand size, user leaning, lighting, sleeve color, two hands in
  view (prefer dominant pointing hand, ignore the other).
- **Camera device:** machine exposes `/dev/video0` and `/dev/video1` — pick
  and remember the RGB webcam.

## 4. Phase 2 — Gestures (later)

Built on Phase 1's `PointingResult`:

| Gesture | Hand pose | Intent | Action |
|---|---|---|---|
| **Arm / disarm** | Open palm, held ~0.7 s | Toggle control on/off | Nothing until armed; palm again disarms (safety) |
| **Point** | Only index extended | Move virtual point | Live crosshair (Phase 1); dwell over a window to focus it |
| **Grab** | Pinch (thumb + index) or closed fist | Select window under the point and hold it | Window enters "held" state; moves with the point |
| **Drop** | Open hand / release pinch | Release held window | Finalize position |
| *(optional)* **Cancel** | Peace sign / thumb-out while holding | Abort grab | Return window to original position |
| *(extra)* **Scroll** | Two fingers (index + middle) extended, hand moved up/down | Continuous scroll at the pointed position | Emit wheel events while the two-finger pose is held; stop when pose ends |

Design notes:

- **Scroll (extra):** keep as a stretch feature after point/grab work. Unlike
  focus/move/swap (which are Hyprland dispatchers), scrolling is a synthetic
  *input event*, not a window-manager dispatch — it will need a virtual input
  device (e.g. `uinput`/`evdev` virtual mouse emitting wheel events, or
  `ydotool`-style injection) or Hyprland pointer bindings. Track velocity from
  the finger pair's vertical motion and emit discrete wheel ticks with
  acceleration/deadzone; consider requiring the fingers to stay together to
  avoid confusion with other two-finger gestures.

- **Pinch vs. fist for grab:** fist is intuitive for "grabbing" but hides
  fingertips and is noisier; pinch keeps tracking points visible and is the
  most reliable MediaPipe event. Prototype both, decide by feel.
- **Dwell-to-focus** (~300 ms) prevents focus flicker when crossing windows;
  explicit pinch-click is the alternative.
- Extras (resize with two hands, workspace swipe, scroll, media) are out of
  v1 scope but the state machine should leave room.

## 5. Hyprland integration

Everything talks to Hyprland through its IPC (socket at
`$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE`, or `hyprctl` during
prototyping). Confirmed here: **Hyprland 0.57.2**.

| Need | Mechanism | Phase |
|---|---|---|
| Monitor geometry | `hyprctl monitors -j` → `x, y, width, height, scale, transform` | 1 |
| Window list + geometry | `hyprctl clients -j` → `address, at, size, workspace, floating, monitor` | 2 |
| Position cursor | `hyprctl dispatch movecursor <x> <y>` (absolute, global coords) | 2 |
| Focus a window | `hyprctl dispatch focuswindow address:<addr>` (or focus under cursor) | 2 |
| Move floating window | `hyprctl dispatch movewindowpixel exact <x> <y>,address:<addr>` | 2 |
| Move tiled window | `hyprctl dispatch swapwindow address:<addr>` (swap with window under drop point) | 2 |
| Resize (later) | `hyprctl dispatch resizewindowpixel exact <w> <h>,address:<addr>` | 2 |

Layout on this machine (from `hyprctl monitors -j`):

| Monitor | Resolution | Logical position | Scale |
|---|---|---|---|
| `eDP-1` | 1920×1080 | (0, 0) | 1 |
| `HDMI-A-1` | 2560×1440 | (1920, 0) | 1 |

Combined desktop: **4480×1440**. Always compute the bounding box and each
monitor's logical geometry at runtime.

Phase-2 window-moving decisions (settle when we get there):

- **Floating windows:** grab preserves cursor-to-origin offset; move in real
  time (throttle IPC ~30 Hz); optional snap on drop.
- **Tiled windows:** swap-on-drop with the tile under the drop point
  (recommended) vs. float-on-grab. Decided at grab time by `floating` flag.
- **Cross-monitor drag:** moving to another monitor vs. the workspace under
  the drop point — needs a rule.
- **Hover focus** via `focuswindow` must not thrash while a grab is in progress.

## 6. UX, feedback and safety (Phase 2 mostly)

- **Arming:** controller starts disarmed; open-palm hold arms, same disarms.
- **Kill switch:** Hyprland keybind toggling a pause flag or signalling the
  daemon; works even if the overlay is dead.
- **Dry-run mode:** log intended actions instead of dispatching them.
- **Privacy:** camera frames processed in memory only; optional recording of
  landmark traces for reproducible testing.

## 7. Tech stack

**Recommendation: Python for both phases; measure before optimizing.**

- **Runtime:** `uv` is installed. System Python is **3.14**; pin a managed
  3.12/3.13 interpreter via `uv` for MediaPipe wheel support.
- **Tracking:** MediaPipe Tasks `HandLandmarker` (21 image + world landmarks,
  handedness) — CPU-friendly at 30+ fps. Fallback: YOLO-pose hand keypoints.
- **User anchor (fallback only):** MediaPipe Pose / Face Landmarker for
  shoulders/head/torso position — build only if hand + pointing direction
  prove insufficient in the P1.1 probe.
- **Video:** OpenCV (`cv2.VideoCapture`), camera `/dev/video0` or `/dev/video1`.
- **Hyprland IPC:** `hyprctl -j` / `hyprctl dispatch` first; later a socket
  client to avoid process-spawn latency in 30 Hz loops.
- **Phase-1 overlay:** `gtk4-layer-shell` or Quickshell; or an OpenCV debug
  window for the first math spike.
- **Later, if needed:** Rust rewrite of hot path — not a v1 goal.

## 8. Architecture sketch

```
hyprcontrols/
├── daemon.py        # standalone shell-agnostic daemon: owns loop, state, local IPC server
├── capture.py       # camera discovery + frames + timestamps
├── tracker.py       # hand-tracker wrapper (start: MediaPipe HandLandmarker), handedness
├── user_anchor.py   # (fallback only) body/seat anchor if hand-only proves insufficient
├── pointing.py      # pointing-pose detection, fingertip + direction, hysteresis
├── calibration.py   # dense target sessions, sample collection, per-device profile save/load
├── mapping.py       # user-relative point → monitor/global coords, model fit, monitor selection
├── monitorgraph.py  # Hyprland monitor geometry, logical coords, transforms
├── protocol.py      # daemon ↔ client message types (PointingResult, control)
├── gestures.py      # (Phase 2) gesture state machine
├── hyprland.py      # Hyprland IPC: monitors + (Phase 2) focus/move/swap dispatches
├── config.py        # thresholds, profile path, camera index, hand preference
├── clients/         # optional, replaceable — daemon works without them
│   ├── align_ui.py  # Phase-1 UI: calibration markers, live crosshair, validation
│   └── overlay/     # layer-shell HUD client
tests/               # recorded-landmark tests for pointing/calibration/mapping
```

The **daemon** is the single core process; capture/tracker and controller run
as threads or async tasks inside it. UI clients are separate optional
processes talking to the daemon's local socket, so the daemon has zero shell
dependencies. Target end-to-end latency < ~100 ms (exposure + inference +
mapping).

## 9. Risks / constraints

- **Parallax / depth drift** — finger floats in front of the screen; homography
  assumes a plane. Main Phase-1 accuracy risk; mitigate with consistent
  calibration posture and optional hand-size depth correction.
- **Camera FOV & placement** — must see the hand at all pointing extremes for
  both monitors; laptop-lid webcam vs. external camera changes the geometry a
  lot.
- **Precision** — 1920/2560 px monitors from a webcam are coarse; smoothing
  and validation metrics tell us how coarse.
- **Tracking robustness** — lighting, sleeves, hand leaving frame, two hands,
  occlusions. Prefer "uncertain" over wrong guesses.
- **Hand-only sufficiency** — hand position + pointing direction may not carry
  enough depth/aim information (especially disambiguating monitors or when
  the hand is near frame edges). Step 2 is a deliberate go/no-go probe; body
  anchor is the fallback.
- **Cross-device calibration** — each device profile must be validated on
  that device; stale profiles after monitor/camera changes need detection
  (e.g., monitor layout fingerprint mismatch → prompt recalibration).
- **"Gorilla arm"** (Phase 2) — brief gestures + resting state; short dwells.
- **Hyprland API stability** — pin behavior to 0.57.x; fail gracefully.

## 10. Milestones

### Phase 1 — Pointing & alignment (current)

| # | Milestone | Definition of done |
|---|---|---|
| P1.0 | **Tracker evaluation** | Compare candidate hand trackers (stability, 3D/world landmarks, handedness, FPS/latency, pointing-pose behavior, edge cases) on this machine; pick one; debug view with skeleton + pointing-pose indicator; camera auto-discovery; idle backoff when no hand is in frame |
| P1.1 | **Pointing probe (go/no-go)** | Derive fingertip, hand scale, depth proxy, and 2D/3D pointing ray (PnP pose estimate → camera-frame direction); prototype mapping + ray–plane intersection onto both monitors (off-axis camera!); decide whether hand-only is enough for monitor + position, or trigger body-anchor fallback |
| P1.2 | **Dense calibration UI** | Calibration client shows dense target grid per monitor; user points and confirms each target with Space (or configured key); multi-sample hand points collected; calibration session saved |
| P1.3 | **Mapping & fit choice** | Fit per monitor (homography baseline vs. polynomial), user-relative coords, calibration profile saved/loaded; live crosshair on correct monitor; headless daemon + socket interface |
| P1.4 | **Monitor selection & validation** | Region membership + depth/direction disambiguation for overlap; validation mode reports mean/p95/max error per monitor per device; smoothing tuned |
| P1.5 | **Accuracy pass & handoff** | Depth-drift measurement & fix if needed; recalibration triggers (layout/camera/seat change); validated `PointingResult` stream consumed by Phase 2 |

### Phase 2 — Gestures (after P1)

| # | Milestone | Definition of done |
|---|---|---|
| P2.0 | **Focus** | Dwell-to-focus window under the mapped point; dry-run then live |
| P2.1 | **Grab & move** | Pinch/fist picks up floating window and moves it; drop places it; tiled swap-on-drop |
| P2.2 | **Multi-monitor drag** | Drag windows across eDP-1 ↔ HDMI-A-1 with defined drop semantics |
| P2.3 | **Hardening & UX** | Arm/disarm, cancel, kill switch, config, systemd service, HUD outline, docs |
| P2.4 | **Stretch** | Scroll via finger-pair movement (extra), resize, workspace gestures, two-hand, fine-control mode |

## 11. Open questions (to discuss)

### Settled so far

- Camera is generally in front of the user; no fixed placement assumptions.
- Cross-device compatibility required; calibration stored per device profile.
- Hand + pointing direction first; find a good hand tracker and empirically
  test whether that is sufficient. Body/seat anchor is a fallback only.
- Dense calibration targets for a better model estimate.
- Single hand only; right hand default, left-hand toggle.
- Separate shell-agnostic daemon; Hyprland commands sent via IPC; overlays are
  optional clients.

### Phase 1 — still open

1. **Candidate hand trackers** — besides MediaPipe HandLandmarker (Tasks) and
   YOLO-pose hand keypoints, any others you've seen or want tested? Which
   metric matters most for the probe (3D/world landmarks, raw speed, pose
   robustness)?
2. **What "pointing direction" means in the probe** — finger ray from 3D
   landmarks vs. fingertip 2D position alone vs. a combination? We can test
   each in the P1.1 probe and compare.
3. **Mapping model & grid density** — homography vs. quadratic/polynomial fit;
   3×3 vs. 5×5 targets per monitor; how many samples per target? Confirm key:
   one press per sample, or hold-to-burst? Should the target only advance
   after Space, or after a quick dwell as a fallback?
4. **Recalibration triggers** — monitor layout/camera fingerprint check on
   startup? manual recalibration command?
5. **Accuracy target** — what's "good enough" to move to gestures? E.g. mean
   error < 2% of monitor width (≈ 50 px on 2560) and correct-monitor
   classification > 99%?
6. **"Any shell" scope** — confirm shell-agnostic means no dependency on
   Quickshell/Waybar/etc. (daemon + optional layer-shell client). Also: should
   daemon commands go through `hyprctl dispatch` or the Hyprland IPC socket
   directly?
7. **Overlay tech for the optional UI client** — layer-shell via GTK4, or a
   simple borderless-window client for the first version?

### Phase 2 / later

8. **Pointer model for cursor control** — Phase 1 gives absolute pointing;
   is direct absolute cursor movement good enough, or add a relative
   "air trackpad" clutch mode for precision?
9. **Grab pose** — pinch or fist?
10. **Tiled windows on drag** — swap-on-drop vs. float-on-grab; cross-monitor
    drop semantics?
11. **Focus trigger** — hover-dwell vs. pinch-click?
12. **Extras** — resizing, workspace switching, scroll, media?
