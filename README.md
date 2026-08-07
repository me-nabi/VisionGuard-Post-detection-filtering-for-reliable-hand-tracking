# VisionGuard
> Post-detection filtering for reliable hand tracking.

Hand detectors on head-mounted cameras are noisy by design: to never miss a
real hand, they over-generate — emitting duplicate boxes, bystanders' hands,
and outright garbage alongside the real detections, with no built-in way to
tell them apart. VisionGuard sits downstream of the detector and cleans that
raw output up, combining single-frame geometric checks with track-level
temporal checks to keep only detections that behave like a real hand across
time. It turns a noisy, frame-by-frame detector stream into stable, trustworthy
hand tracks.

## How it works

```
Raw detections (noisy detector output)
        │
        ▼
┌───────────────────────────────┐
│ 1. Duplicate merge   (IoU)     │  collapse overlapping boxes, keep the stronger one
│ 2. Size filter       (area)    │  drop implausibly tiny or huge boxes
│ 3. Shape filter      (aspect)  │  drop implausibly elongated boxes
└───────────────────────────────┘
        │
        ▼
   Build tracks (nearest-neighbor association across frames)
        │
        ▼
┌───────────────────────────────┐
│ 4. Flicker filter    (length)  │  drop tracks shorter than 3 frames
│ 5. Jump filter   (displacement)│  trim frames that teleport impossibly far
│ 6. Static filter     (drift)   │  trim frames frozen while the camera moves
└───────────────────────────────┘
        │
        ▼
     Clean tracks
```

## Results

| Metric | Value |
|---|---|
| Sessions processed | 39 / 39 (0 failed) |
| Detections processed | 153,876 |
| Mean detections removed | 6.07% |
| Max removed (single session) | 29.17% |
| Bug found & fixed during development | Static filter was dropping an entire track over one brief pause instead of trimming just the frozen frames |

Full per-session breakdown, findings, and limitations: [outputs/report.md](outputs/report.md).

## Project structure

```
visionguard/
├── config.py            # All filter thresholds, with rationale for each value
├── filters.py            # Geometric filters: duplicate merge, size, shape
├── tracker.py             # Track building + temporal filters: flicker, jump, static
├── pipeline.py            # Pipeline class — runs the full 6-stage filter chain
├── run_all.py             # Batch-runs all 39 sessions, saves outputs/results.json
├── visualize.py           # Renders an annotated video + sample-frame comparison PNG
├── download_data.py       # Downloads session JSON files from R2 (resumable)
├── test_filters.py        # Spot-check tests for the geometric filters
├── explore.py             # Data-exploration script — source of config.py's calibration numbers
├── run_pipeline.py        # Original single-session prototype (superseded by pipeline.py)
├── main.py                # Placeholder, currently unused
├── utils.py               # Placeholder, currently unused
├── evaluate.py            # Placeholder for future per-stage evaluation tooling
├── requirements.txt       # Pinned package versions
├── .env                   # R2 credentials (gitignored, not committed)
├── data/                  # 39 downloaded session folders (gitignored)
├── notebooks/             # Scratch space (empty)
└── outputs/
    ├── results.json       # Per-session pipeline metrics for all 39 sessions
    ├── report.md          # Full write-up: results, findings, limitations
    ├── videos/             # Annotated comparison videos (gitignored, regenerable)
    └── frames/             # Sample comparison PNGs
```

## Quick start

```bash
pip install -r requirements.txt
python3 download_data.py    # download all 39 sessions
python3 run_all.py          # run pipeline on all sessions
python3 visualize.py <id>   # annotate a session video
```

## Dataset

The dataset is 39 egocentric work-site clips recorded on a head-mounted ZED
stereo camera, spanning tasks like hair styling, cleaning, cooking, repairs,
and admin work. Each session bundles the left-eye video, a full per-frame VIO
camera pose trace, per-frame timestamps, and raw hand-box detections from a
fine-tuned WiLoR detector (confidence ≥ 0.10, every candidate box kept — no
cap, no dedup, no smoothing). That raw, unfiltered detector output is exactly
what VisionGuard is built to clean up.

## Design decisions

- **Greedy nearest-neighbor tracking, not Kalman.** At up to 2-3 detections
  per frame and 30fps, hand motion between frames is small and unambiguous
  relative to the 200px association radius — a Kalman filter's extra state
  estimation and process-noise tuning wouldn't meaningfully improve
  association here, just add complexity.
- **Position-based association, not the handedness label.** The detector's
  left/right handedness guess is explicitly unreliable whenever hands cross
  paths, so the tracker associates on spatial continuity (center distance)
  instead, which holds up regardless of what the detector thinks a hand is.
- **Trim tracks, don't drop them.** A hand pausing briefly (writing, holding
  an object) is normal behavior, not a false positive — this is the bug we
  found and fixed: the static filter used to delete an entire track over one
  brief pause, instead of trimming just the frozen frames.
- **Geometric filters run before temporal ones.** They're cheap, single-frame,
  and strip out detector noise (duplicates, garbage boxes) before tracking
  even starts, so the tracker only ever has to associate already-plausible
  hand boxes rather than getting corrupted by noise the geometric stage would
  have caught anyway.

## Known limitations

- No false-negative recovery — the pipeline only removes false positives, it never recovers a hand the detector missed entirely.
- No stereo depth filtering — only the left-eye video is used; the right-eye video isn't exploited for depth-based validation.
- Coarse camera-motion gate — the static filter can't judge staticness in low-camera-motion sessions, so it offers little protection there.
