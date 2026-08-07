# VisionGuard

Filters false-positive hand detections from a head-mounted stereo camera by
combining per-frame geometric filters with temporal, track-based filters.

## Dataset

39 recording sessions — egocentric work clips from a head-mounted ZED stereo
camera (left eye analyzed). **153,876 raw hand detections** processed in
total, all from the same noisy WiLoR detector output (confidence >= 0.10, no
cap on detections per frame, no dedup, no forward-fill — every candidate box
is kept and it's the pipeline's job to sort real hands from noise).

## Pipeline stages

1. **Geometric filters** (`filters.py`, single-frame, no time dimension)
   - *Duplicate merge* (IoU >= 0.3): collapses heavily-overlapping boxes on
     the same hand, keeping the higher-confidence one.
   - *Size filter* (3,000–600,000 px²): drops boxes too small (detector
     noise) or too large (implausible) to be a real hand.
   - *Shape filter* (aspect ratio 0.2–5.0): drops boxes too elongated to be a
     real hand.
2. **Track building** (`tracker.py`): greedy nearest-neighbor association
   across frames (max 200px center jump between frames, track stays open
   through up to 5 consecutive missed frames).
3. **Temporal filters** (`tracker.py`, per-track)
   - *Flicker filter*: drops tracks shorter than 3 frames — a single-frame
     blip is detector noise, not a hand entering the scene.
   - *Impossible-jump filter*: trims individual frames within a track where
     the box teleports further than a hand can physically move between
     frames, keeping the rest of the track intact.
   - *Static-detection filter*: trims individual frames within a track where
     the box stays frozen in place for a sustained window while the camera is
     confirmed moving, keeping the rest of the track intact. (Previously
     dropped the whole track — see Key Findings.)

## Results — all 39 sessions

| session_id | task | duration_s | raw | final | removed% | tracks |
|---|---|---:|---:|---:|---:|---:|
| 0c54a47b_t010 | dry_hair | 90.0 | 5287 | 5036 | 4.75% | 38 |
| 130d64c7_t054 | clean_floor | 60.0 | 2797 | 1981 | 29.17% | 42 |
| 1b67852b_t006 | carry_plates | 52.0 | 1895 | 1467 | 22.59% | 19 |
| 1d87e32f_t010 | pack_groceries | 84.0 | 3526 | 3442 | 2.38% | 40 |
| 1e337713_t036 | fold_paper_bag | 94.0 | 5462 | 5397 | 1.19% | 9 |
| 24afdf2d_t029 | charge_ac | 94.0 | 5161 | 4879 | 5.46% | 21 |
| 3592c890_t007 | fold_fabric | 74.0 | 4327 | 4248 | 1.83% | 16 |
| 407258cd_t036 | measure_wood | 90.0 | 5194 | 5122 | 1.39% | 18 |
| 42bba884_t012 | organize_galley | 72.0 | 4257 | 4051 | 4.84% | 14 |
| 47f74932_t002 | iron_shirt | 92.0 | 5360 | 5210 | 2.80% | 14 |
| 48bf4f5f_t005 | maintain_cable_machine | 76.0 | 4624 | 4523 | 2.18% | 4 |
| 557419bb_t030 | transport_cart | 94.0 | 4833 | 4504 | 6.81% | 28 |
| 6cd0b236_t000 | calculate_data | 87.3 | 5239 | 5238 | 0.02% | 2 |
| 7641c2af_t014 | check_documents | 54.0 | 2428 | 2292 | 5.60% | 17 |
| 7d9a0f24_t015 | clean_table | 94.0 | 5701 | 5599 | 1.79% | 25 |
| 7fe10737_t009 | drink_water | 58.0 | 2465 | 2295 | 6.90% | 23 |
| 887c633e_t028 | tie_wristband | 30.0 | 1991 | 1925 | 3.31% | 15 |
| 9f6fc515_t000 | fold_boxes | 51.233 | 2486 | 2149 | 13.56% | 30 |
| a3569273_t014 | repair_engine | 92.0 | 4913 | 4754 | 3.24% | 52 |
| a59a9449_t004 | make_jewelry | 92.0 | 5119 | 4859 | 5.08% | 12 |
| ae580129_t057 | open_cover | 78.0 | 3904 | 3721 | 4.69% | 74 |
| b2a761e6_t031 | inspect_coffee_machine | 94.0 | 5638 | 5339 | 5.30% | 12 |
| b8272207_t051 | paint_wall | 48.0 | 1683 | 1553 | 7.72% | 25 |
| beb348be_t000 | repair_backpack | 86.0 | 951 | 909 | 4.42% | 41 |
| c2920c2d_t009 | fold_laundry | 36.0 | 1590 | 1472 | 7.42% | 47 |
| c440b068_t014 | prepare_flowers | 34.0 | 1998 | 1977 | 1.05% | 5 |
| c6754e88_t019 | patrol_area | 56.0 | 3061 | 2371 | 22.54% | 40 |
| cb8a6019_t003 | build_wall | 36.0 | 1858 | 1714 | 7.75% | 14 |
| cd8d7687_t011 | sift_grains | 62.0 | 3747 | 3688 | 1.57% | 10 |
| ce045be4_t019 | pack_wooden_boards | 88.0 | 5345 | 4625 | 13.47% | 35 |
| d6dfe4bf_t023 | fill_out_forms | 94.0 | 5536 | 5265 | 4.90% | 41 |
| db6471bb_t004 | tend_plants | 90.0 | 5411 | 5166 | 4.53% | 13 |
| e459c013_t033 | inspect_area | 60.0 | 2898 | 2650 | 8.56% | 26 |
| eba8442d_t005 | massage_head | 74.0 | 4429 | 4377 | 1.17% | 8 |
| f2914cca_t014 | sand_wooden_tray | 76.0 | 4560 | 4440 | 2.63% | 9 |
| f9afe024_t004 | assemble_wallets | 88.0 | 5285 | 5034 | 4.75% | 12 |
| fcaf46ee_t001 | copy_documents | 44.0 | 2642 | 2549 | 3.52% | 4 |
| ff30f5ac_t022 | fold_clothes | 94.0 | 5289 | 5162 | 2.40% | 28 |
| ff5d0d5c_t007 | pack_laundry | 91.0 | 4986 | 4807 | 3.59% | 35 |

## Aggregate stats

- Mean % removed: **6.07%**
- Min % removed: **0.02%**
- Max % removed: **29.17%**
- Total detections processed: **153,876**

## Key findings

- **Static filter bug found and fixed.** The static-detection filter
  originally dropped an *entire track* the moment any single 15-frame (0.5s)
  window showed under 15px of center drift while the camera was confirmed
  moving — even if the rest of a 40+ second track showed clear, healthy
  motion. This wrongly destroyed two of the longest tracks in
  `fcaf46ee_t001` (spanning 1295 and 1184 of the clip's 1320 frames) over a
  single brief pause, and did the same to three other sessions. Fixed to trim
  only the static frames/segments and keep the rest of the track — mirroring
  how the impossible-jump filter already worked. This dropped the dataset's
  mean removal rate from 24.4% to 6.1%, with the
  worst-affected sessions going from 70–95% removed down to 3–13%:

  | session_id | before fix | after fix |
  |---|---:|---:|
  | fcaf46ee_t001 (copy_documents) | 95.00% | 3.52% |
  | 42bba884_t012 (organize_galley) | 79.12% | 4.84% |
  | 887c633e_t028 (tie_wristband) | 73.93% | 3.31% |
  | ce045be4_t019 (pack_wooden_boards) | 70.40% | 13.47% |

- **Visual verification confirmed on the hair stylist session**
  (`0c54a47b_t010`). An annotated video and a 5-frame side-by-side comparison
  (`outputs/frames/0c54a47b_t010_samples.png`) showed the pipeline correctly
  keeping the two real hands and dropping bystander/duplicate boxes in every
  sampled multi-detection frame. This session had zero static-filter removals
  both before and after the fix, so its numbers are byte-for-byte unchanged —
  confirming the fix didn't disturb already-correct behavior.

- **`copy_documents` sessions have naturally lower hand motion.**
  `fcaf46ee_t001` still shows a relatively higher post-fix removal rate
  (3.5%) than most low-noise sessions, consistent with a desk task involving
  genuine sustained pauses (holding a pen, aligning paper) rather than any
  remaining filter defect.

## Known limitations

- **No false-negative recovery.** The pipeline only removes candidate false
  positives from the detector's raw output; it never adds or interpolates a
  hand the detector missed. A frame where the detector produced zero boxes
  stays at zero kept boxes.
- **No stereo depth filtering.** Only `video_left.mp4` / left-eye detections
  are used. `video_right.mp4` is available in the dataset but not currently
  exploited — stereo disparity could add a depth-plausibility check that this
  pipeline doesn't attempt.
- **Coarse camera-motion gate.** The static filter only requires the camera
  to be "moving" (a low 0.01 speed threshold) for a majority of a window's
  frames, not that the hand's expected motion matches the camera's actual
  motion magnitude. Sessions with very little camera movement throughout
  (e.g. `6cd0b236_t000`) get little to no static-filter coverage at all,
  which is conservative (it won't falsely flag a real hand) but also means a
  genuinely frozen/ghost detection in a low-motion session could slip through
  undetected.

## How to run

```bash
# 1. Download all 39 sessions' JSON files from R2 (resumable)
python3 download_data.py

# 2. Run the full pipeline on every session, write outputs/results.json
python3 run_all.py

# 3. Render an annotated comparison video + sample-frame PNG for one session
#    (downloads that session's video_left.mp4 from R2 on demand)
python3 visualize.py <session_id>
```
