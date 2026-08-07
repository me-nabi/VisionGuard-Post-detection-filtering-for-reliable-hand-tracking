"""
Batch-run the VisionGuard pipeline across every downloaded session.

Finds all session folders under data/, runs Pipeline on each, collects
per-stage detection counts and track stats, writes outputs/results.json,
and prints a summary table plus aggregate stats to the terminal.

A failure on one session is logged and skipped rather than aborting the
whole run.
"""

import json
import os

from tqdm import tqdm

from pipeline import Pipeline, REQUIRED_FILES

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "results.json")


def find_sessions():
    """Return sorted list of session directory names under data/ that have
    all required input files present."""
    sessions = []
    for name in sorted(os.listdir(DATA_DIR)):
        session_dir = os.path.join(DATA_DIR, name)
        if not os.path.isdir(session_dir):
            continue
        if all(os.path.exists(os.path.join(session_dir, f)) for f in REQUIRED_FILES):
            sessions.append(name)
    return sessions


def run_session(session_name):
    """Run the pipeline on one session and return its metrics dict."""
    session_path = os.path.join(DATA_DIR, session_name)
    result = Pipeline(session_path).run()

    counts = result.stage_counts
    total_raw = counts["raw"]
    after_static = counts["after_static"]
    total_removed = total_raw - after_static
    pct_removed = (100 * total_removed / total_raw) if total_raw > 0 else 0.0

    track_lengths = [t.length() for t in result.final_tracks]

    return {
        "session_id": result.session_id,
        "label": result.meta.get("label"),
        "duration_s": result.meta.get("duration_s"),
        "total_raw": total_raw,
        "after_geo": counts["after_geo"],
        "after_flicker": counts["after_flicker"],
        "after_jump": counts["after_jump"],
        "after_static": after_static,
        "total_removed": total_removed,
        "pct_removed": round(pct_removed, 2),
        "track_count": len(result.final_tracks),
        "longest_track": max(track_lengths) if track_lengths else 0,
    }


def print_summary_table(rows):
    header = (
        f"{'session_id':<15} {'label':<20} {'raw':>6} {'geo':>6} {'flick':>6} "
        f"{'jump':>6} {'static':>6} {'removed':>8} {'pct':>6} {'trks':>5} {'longest':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        label = (r["label"] or "")[:20]
        print(
            f"{r['session_id']:<15} {label:<20} {r['total_raw']:>6} {r['after_geo']:>6} "
            f"{r['after_flicker']:>6} {r['after_jump']:>6} {r['after_static']:>6} "
            f"{r['total_removed']:>8} {r['pct_removed']:>5.1f}% {r['track_count']:>5} "
            f"{r['longest_track']:>7}"
        )


def print_aggregate_stats(rows):
    pct_values = [r["pct_removed"] for r in rows]
    total_processed = sum(r["total_raw"] for r in rows)

    print("\n" + "=" * 50)
    print("Aggregate stats")
    print("=" * 50)
    print(f"Sessions processed:        {len(rows)}")
    print(f"Total detections processed: {total_processed}")
    if pct_values:
        print(f"Mean % removed:            {sum(pct_values) / len(pct_values):.2f}%")
        print(f"Min % removed:             {min(pct_values):.2f}%")
        print(f"Max % removed:             {max(pct_values):.2f}%")
    print("=" * 50)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    sessions = find_sessions()
    print(f"Found {len(sessions)} session(s) with all required files in data/.")

    rows = []
    failures = []

    for session_name in tqdm(sessions, desc="Sessions", unit="session"):
        try:
            rows.append(run_session(session_name))
        except Exception as e:  # noqa: BLE001 - log and continue, don't abort the batch
            tqdm.write(f"  x {session_name} failed: {e}")
            failures.append({"session_id": session_name, "error": str(e)})

    print()
    print_summary_table(rows)
    print_aggregate_stats(rows)

    if failures:
        print(f"\n{len(failures)} session(s) failed and were skipped:")
        for f in failures:
            print(f"  - {f['session_id']}: {f['error']}")

    output = {
        "sessions": rows,
        "failures": failures,
        "aggregate": {
            "session_count": len(rows),
            "total_detections_processed": sum(r["total_raw"] for r in rows),
            "mean_pct_removed": round(sum(r["pct_removed"] for r in rows) / len(rows), 2)
            if rows
            else None,
            "min_pct_removed": min((r["pct_removed"] for r in rows), default=None),
            "max_pct_removed": max((r["pct_removed"] for r in rows), default=None),
        },
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
