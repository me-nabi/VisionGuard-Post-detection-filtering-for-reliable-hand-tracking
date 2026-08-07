"""
Central configuration for the VisionGuard false-positive filter pipeline.

Every threshold used by filters.py (geometric, single-frame) and tracker.py
(tracking + temporal) lives here so the pipeline has one place to tune.

── Reference data (from exploratory analysis of the 39-session dataset) ──────
Frame size:        1920 x 1200 (fixed across the dataset)
Real hand areas:    4,234 - 531,344 px^2, median 72,584 px^2
Real aspect ratios (w/h): 0.16 - 6.63, median 0.94
  (the bulk of real hands cluster in a much tighter 0.5-2.0 band; the wide
  tails come from hands photographed edge-on or heavily foreshortened)

These values were eyeballed against the noisy WiLoR detector output described
in the dataset README (all detections kept, conf >= 0.10, no cap, no dedup).
Thresholds are deliberately set *outside* the observed real-hand range so we
mostly cut detector garbage rather than real hands; where a threshold sits
inside the real-hand tail (e.g. MIN_ASPECT vs. the 0.16 tail), that's a known,
accepted trade-off — the alternative (loosening the threshold) let through far
more garbage than it recovered in true positives during manual spot checks.
"""

# ── Geometric filters (filters.py) — single frame, no time dimension ──────────

# Duplicate/overlap merge: IoU (intersection-over-union) between two boxes in
# the SAME frame above which they're considered the same physical hand.
# Unit: dimensionless ratio, 0-1. Frames with >=3 raw detections are common
# (5.25% of all frames per the dataset README) because the detector emits
# every box with no de-dup — this collapses near-duplicate boxes on one hand
# down to the single higher-confidence box.
IOU_DUPLICATE_THRESH = 0.3

# Minimum plausible hand box area. Unit: pixels^2 (frame is 1920x1200).
# Real hands bottom out at 4,234 px^2; we set the floor below that (3,000) so
# we don't clip legitimate small/distant hands, while still dropping the
# smallest sliver/noise boxes the detector emits near its 0.10 confidence
# floor.
MIN_AREA = 3000

# Maximum plausible hand box area. Unit: pixels^2.
# Real hands top out at 531,344 px^2 (a hand very close to the camera); we
# set the ceiling with headroom above that (600,000) to allow genuinely huge
# close-up hands through while still rejecting implausibly large boxes
# (e.g. a box that has swallowed most of the frame).
MAX_AREA = 600000

# Minimum plausible aspect ratio (box width / box height). Unit: dimensionless.
# Real hands range 0.16-6.63 (median 0.94) but the extreme low end is rare
# and hard to distinguish from thin sliver false positives, so the floor
# (0.2) sits just above the observed real-hand minimum.
MIN_ASPECT = 0.2

# Maximum plausible aspect ratio (box width / box height). Unit: dimensionless.
# Set above the observed real-hand max (6.63) with margin, since wide/flat
# garbage boxes were seen going even wider (up to ~6.1-plus on clearly bad
# detections) — this stays generous to avoid cutting real wide-splayed hands.
MAX_ASPECT = 5.0

# ── Tracker: association (tracker.py: associate) ───────────────────────────────

# Max distance between a track's last known center and a new detection's
# center for them to be considered the same hand moving frame-to-frame.
# Unit: pixels (per single frame step, 30 fps source video).
# Chosen well above typical inter-frame hand motion at 30 Hz but tight enough
# to avoid jumping onto an unrelated nearby box (e.g. a bystander's hand).
MAX_MATCH_DIST = 200

# ── Tracker: temporal filters (tracker.py) ──────────────────────────────────────

# Filter 4 (flicker): minimum number of frames a track must span to be kept.
# Unit: frames. A real hand entering the scene is visible continuously for a
# stretch of time; a 1-2 frame blip is far more likely detector noise than a
# genuine hand appearance/disappearance in a single 33ms window.
MIN_TRACK_LEN = 3

# Gap (in missed frames) tolerated before a track is considered ended and a
# new detection must start a fresh track instead of re-attaching to it.
# Unit: frames. Covers brief detector misses (occlusion, motion blur) without
# letting a track drift open indefinitely and wrongly absorb an unrelated
# later detection.
MAX_GAP = 5

# Filter 5 (impossible jump): max center displacement allowed between two
# consecutive frames of the same track, before we consider it an
# implausible jump. Unit: pixels/frame (scaled by frame_gap for tracks with
# missed frames in between). A hand physically cannot teleport across the
# frame in 1/30s; anything past this is treated as the tracker having
# mis-associated a detection rather than genuine hand motion.
MAX_DISPLACEMENT = 300

# Filter 6 (static detection): sliding window length used to check whether a
# track's box has stayed frozen in place. Unit: frames (at 30 fps, 15 frames
# = 0.5s).
STATIC_WINDOW = 15

# Filter 6 (static detection): max center drift allowed across STATIC_WINDOW
# frames, while the camera is confirmed moving, before the box is flagged as
# static (e.g. a stuck/ghost detection on a fixed scene element rather than a
# tracked hand). Unit: pixels, measured as the bounding box diagonal of all
# centers in the window.
STATIC_THRESH = 15

# ── Camera motion from VIO (tracker.py: get_camera_motion) ─────────────────────

# Minimum VIO-derived speed for a frame to count as "camera moving", used to
# gate the static-detection check above (we only judge staticness during
# frames where the camera itself was actually in motion). Unit: VIO position
# units per second — vio_pose.json's x/y/z are not unit-labeled in the
# dataset docs but follow the typical VIO convention of metres, so this is
# effectively metres/sec. The value is a low bar (near-zero) intended only to
# distinguish "camera stationary" from "camera moving," not to measure gait
# speed precisely.
VIO_MOTION_THRESH = 0.01
