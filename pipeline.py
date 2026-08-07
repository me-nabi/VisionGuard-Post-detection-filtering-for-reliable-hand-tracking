"""
Production pipeline for VisionGuard: runs the full false-positive filter
chain (geometric filters -> tracking -> temporal filters) for one session.

Stage order matches the exploratory pipeline in run_pipeline.py:
    1. Geometric filters (per-frame): dedup -> size -> shape
    2. Track building: associate detections into tracks across frames
    3. Temporal filters (per-track): flicker -> impossible jump -> static
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List

from filters import apply_geometric_filters
from tracker import (
    Track,
    build_tracks,
    filter_flickers,
    filter_impossible_jumps,
    filter_static_detections,
    get_camera_motion,
)

REQUIRED_FILES = ["hand_boxes.json", "vio_pose.json", "frame_ts.json", "meta.json"]


@dataclass
class PipelineResult:
    """Everything downstream code (evaluation, run_all, notebooks) needs."""

    session_id: str
    final_tracks: List[Track]
    stage_counts: Dict[str, int]
    meta: dict

    def get_kept_per_frame(self) -> Dict[int, list]:
        """
        Flatten final_tracks back into a per-frame view.

        Returns dict of frame_idx -> list of detections that survived the
        full pipeline for that frame (i.e. what should be drawn/kept).
        """
        per_frame: Dict[int, list] = {}
        for track in self.final_tracks:
            for frame_idx, det in track.detections.items():
                per_frame.setdefault(frame_idx, []).append(det)
        return per_frame


class Pipeline:
    """Loads one session's data and runs it through the full filter chain."""

    def __init__(self, session_path: str):
        self.session_path = session_path
        self.session_id = os.path.basename(os.path.normpath(session_path))

    def _path(self, filename: str) -> str:
        return os.path.join(self.session_path, filename)

    def _load_json(self, filename: str) -> dict:
        with open(self._path(filename)) as f:
            return json.load(f)

    def run(self) -> PipelineResult:
        hand_boxes = self._load_json("hand_boxes.json")
        meta = self._load_json("meta.json")
        frames = hand_boxes["frames"]

        stage_counts: Dict[str, int] = {}
        stage_counts["raw"] = sum(len(f["detections"]) for f in frames)

        # ── Stage 1: geometric filters (per-frame, no time dimension) ──────
        geo_frames = []
        for frame in frames:
            filtered, _log = apply_geometric_filters(frame["detections"])
            if filtered:
                geo_frames.append({"frame": frame["frame"], "detections": filtered})
        stage_counts["after_geo"] = sum(len(f["detections"]) for f in geo_frames)

        # ── Stage 2: build tracks across frames ─────────────────────────────
        tracks = build_tracks(geo_frames)

        # ── Stage 3a: temporal filter — flickers ────────────────────────────
        tracks = filter_flickers(tracks)
        stage_counts["after_flicker"] = sum(t.length() for t in tracks)

        # ── Stage 3b: temporal filter — impossible jumps ────────────────────
        tracks = filter_impossible_jumps(tracks)
        stage_counts["after_jump"] = sum(t.length() for t in tracks)

        # ── Stage 3c: temporal filter — static detections ───────────────────
        # Needs to know which frames the camera itself was moving in, derived
        # from VIO pose data joined to frame timestamps.
        vio_moving_frames = get_camera_motion(
            self._path("vio_pose.json"), self._path("frame_ts.json")
        )
        tracks = filter_static_detections(tracks, vio_moving_frames)
        stage_counts["after_static"] = sum(t.length() for t in tracks)

        return PipelineResult(
            session_id=self.session_id,
            final_tracks=tracks,
            stage_counts=stage_counts,
            meta=meta,
        )
