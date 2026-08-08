"""
Per-stage evaluation report for one VisionGuard session.

Runs the same filter chain as pipeline.py, but breaks the geometric stage
out into its three sub-filters (dedup/size/shape) for a detailed
stage-by-stage detection count, so you can see exactly where a session's
detections are being removed.

Usage: python3 evaluate.py <session_id>
"""

import argparse
import json
import os
import sys

from filters import apply_geometric_filters
from tracker import (
    build_tracks,
    filter_flickers,
    filter_impossible_jumps,
    filter_static_detections,
    get_camera_motion,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

RULE_WIDTH = 55
STAGE_COL = 24
NUM_COL = 12
REMOVED_COL = 10
PCT_COL = 7


def load_session(session_id):
    session_path = os.path.join(DATA_DIR, session_id)
    if not os.path.isdir(session_path):
        sys.exit(f"No such session directory: {session_path}")
    with open(os.path.join(session_path, "hand_boxes.json")) as f:
        hand_boxes = json.load(f)
    with open(os.path.join(session_path, "meta.json")) as f:
        meta = json.load(f)
    return session_path, hand_boxes, meta


def run_stages(session_path, hand_boxes):
    """Run the full filter chain, returning [(stage_label, count), ...] and
    the final list of Track objects."""
    frames = hand_boxes["frames"]
    stages = [("Original raw", sum(len(f["detections"]) for f in frames))]

    # Geometric filters — apply_geometric_filters already logs the count
    # after each of its three sub-filters per frame; sum those across frames.
    dedup_total = size_total = shape_total = 0
    geo_frames = []
    for frame in frames:
        filtered, log = apply_geometric_filters(frame["detections"])
        dedup_total += log["after_dedup"]
        size_total += log["after_size"]
        shape_total += log["after_shape"]
        if filtered:
            geo_frames.append({"frame": frame["frame"], "detections": filtered})

    stages.append(("After duplicate merge", dedup_total))
    stages.append(("After size filter", size_total))
    stages.append(("After shape filter", shape_total))

    tracks = build_tracks(geo_frames)

    tracks = filter_flickers(tracks)
    stages.append(("After flicker removal", sum(t.length() for t in tracks)))

    tracks = filter_impossible_jumps(tracks)
    stages.append(("After jump filter", sum(t.length() for t in tracks)))

    vio_moving_frames = get_camera_motion(
        os.path.join(session_path, "vio_pose.json"),
        os.path.join(session_path, "frame_ts.json"),
    )
    tracks = filter_static_detections(tracks, vio_moving_frames)
    stages.append(("After static filter", sum(t.length() for t in tracks)))

    return stages, tracks


def print_report(session_id, label, stages, tracks):
    rule = "─" * RULE_WIDTH

    print(f"Session: {session_id} ({label})")
    print(rule)
    print(f"{'Stage':<{STAGE_COL}}{'Detections':>{NUM_COL}}{'Removed':>{REMOVED_COL}}{'%':>{PCT_COL}}")

    raw_label, raw_count = stages[0]
    print(f"{raw_label:<{STAGE_COL}}{raw_count:>{NUM_COL}}")

    prev = raw_count
    for name, count in stages[1:]:
        removed = prev - count
        pct = (100 * removed / prev) if prev else 0.0
        print(
            f"{name:<{STAGE_COL}}{count:>{NUM_COL}}{removed:>{REMOVED_COL}}{pct:>{PCT_COL - 1}.1f}%"
        )
        prev = count

    print(rule)
    final_count = stages[-1][1]
    total_removed = raw_count - final_count
    total_pct = (100 * total_removed / raw_count) if raw_count else 0.0
    print(
        f"{'TOTAL REMOVED':<{STAGE_COL}}{'':>{NUM_COL}}"
        f"{total_removed:>{REMOVED_COL}}{total_pct:>{PCT_COL - 1}.1f}%"
    )

    lengths = [t.length() for t in tracks]
    longest = max(lengths) if lengths else 0
    print(f"Tracks: {len(tracks)}  Longest: {longest} frames")


def evaluate(session_id):
    session_path, hand_boxes, meta = load_session(session_id)
    stages, tracks = run_stages(session_path, hand_boxes)
    print_report(session_id, meta.get("label", "?"), stages, tracks)


def main():
    parser = argparse.ArgumentParser(
        description="Per-stage evaluation report for one VisionGuard session."
    )
    parser.add_argument("session_id", help="e.g. 0c54a47b_t010")
    args = parser.parse_args()
    evaluate(args.session_id)


if __name__ == "__main__":
    main()
