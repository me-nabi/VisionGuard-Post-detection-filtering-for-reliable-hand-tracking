import numpy as np
from filters import box_center, box_iou

from config import (
    MAX_DISPLACEMENT,
    MAX_GAP,
    MAX_MATCH_DIST,
    MIN_TRACK_LEN,
    STATIC_THRESH,
    STATIC_WINDOW,
    VIO_MOTION_THRESH,
)

# Thresholds are defined in config.py (with full rationale comments).

class Track:
    _id_counter = 0

    def __init__(self, frame_idx, detection):
        Track._id_counter += 1
        self.id = Track._id_counter
        self.detections = {frame_idx: detection}   # frame -> detection
        self.last_frame = frame_idx
        self.active = True

    def last_center(self):
        det = self.detections[self.last_frame]
        return box_center(det['xyxy'])

    def length(self):
        return len(self.detections)

    def add(self, frame_idx, detection):
        self.detections[frame_idx] = detection
        self.last_frame = frame_idx

    def center_at(self, frame_idx):
        if frame_idx in self.detections:
            return box_center(self.detections[frame_idx]['xyxy'])
        return None


def center_dist(a, b):
    return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def associate(tracks, detections, frame_idx):
    """
    Greedy nearest-neighbour association.
    Match each detection to the closest active track within MAX_MATCH_DIST.
    Unmatched detections start new tracks.
    Returns: list of (track, detection) matches, list of unmatched detections.
    """
    active = [t for t in tracks if t.active]
    unmatched_dets = list(range(len(detections)))
    matched_tracks = set()
    matches = []

    # Build distance matrix
    for det_idx in list(unmatched_dets):
        best_dist = MAX_MATCH_DIST + 1
        best_track = None
        det_center = box_center(detections[det_idx]['xyxy'])

        for track in active:
            if track.id in matched_tracks:
                continue
            dist = center_dist(track.last_center(), det_center)
            if dist < best_dist:
                best_dist = dist
                best_track = track

        if best_track is not None:
            matches.append((best_track, detections[det_idx]))
            matched_tracks.add(best_track.id)
            unmatched_dets.remove(det_idx)

    unmatched = [detections[i] for i in unmatched_dets]
    return matches, unmatched


def build_tracks(frames_data):
    """
    Associate detections across frames into tracks.
    frames_data: list of {'frame': int, 'detections': [...]} 
                 already geometrically filtered.
    Returns list of Track objects.
    """
    tracks = []
    frame_map = {f['frame']: f for f in frames_data}
    all_frame_ids = sorted(frame_map.keys())

    for frame_idx in all_frame_ids:
        detections = frame_map[frame_idx]['detections']

        # Age out tracks that haven't been seen for MAX_GAP frames
        for track in tracks:
            if track.active and (frame_idx - track.last_frame) > MAX_GAP:
                track.active = False

        # Associate
        active_tracks = [t for t in tracks if t.active]
        matches, unmatched = associate(active_tracks, detections, frame_idx)

        # Update matched tracks
        for track, det in matches:
            track.add(frame_idx, det)

        # Start new tracks for unmatched detections
        for det in unmatched:
            tracks.append(Track(frame_idx, det))

    # Deactivate all at end
    for track in tracks:
        track.active = False

    return tracks


# ── TEMPORAL FILTERS ──────────────────────────────────────────────────────────

def filter_flickers(tracks):
    """
    Filter 4: Unsupported detection — track appears for only 1-2 frames.
    A real hand makes a continuous path. A flash is noise.
    """
    return [t for t in tracks if t.length() >= MIN_TRACK_LEN]


def filter_impossible_jumps(tracks):
    """
    Filter 5: Implausible displacement — box jumps further between consecutive
    frames than a hand can physically move.
    Marks individual detections as invalid rather than killing whole track.
    """
    cleaned = []
    for track in tracks:
        frame_ids = sorted(track.detections.keys())
        valid_frames = {frame_ids[0]}  # always keep first

        for i in range(1, len(frame_ids)):
            prev_f = frame_ids[i-1]
            curr_f = frame_ids[i]
            frame_gap = curr_f - prev_f

            prev_center = track.center_at(prev_f)
            curr_center = track.center_at(curr_f)

            dist = center_dist(prev_center, curr_center)
            max_allowed = MAX_DISPLACEMENT * frame_gap

            if dist <= max_allowed:
                valid_frames.add(curr_f)
            # else: silently drop this frame's detection

        track.detections = {f: d for f, d in track.detections.items()
                            if f in valid_frames}
        if len(track.detections) >= MIN_TRACK_LEN:
            cleaned.append(track)

    return cleaned


def filter_static_detections(tracks, vio_moving_frames):
    """
    Filter 6: Static detection — box doesn't move while the camera does.
    vio_moving_frames: set of frame indices where camera is moving.
    A real hand should shift when the camera moves.

    Marks individual frames inside a static window as invalid rather than
    killing the whole track (mirrors filter_impossible_jumps) — a track that
    pauses briefly should survive with just the paused frames trimmed.
    """
    cleaned = []
    for track in tracks:
        frame_ids = sorted(track.detections.keys())
        static_frames = set()

        if len(frame_ids) >= STATIC_WINDOW:
            for i in range(len(frame_ids) - STATIC_WINDOW):
                window = frame_ids[i:i + STATIC_WINDOW]
                # Only check windows where camera is actually moving
                moving_in_window = [f for f in window if f in vio_moving_frames]
                if len(moving_in_window) < STATIC_WINDOW // 2:
                    continue  # camera wasn't moving enough to judge

                centers = [box_center(track.detections[f]['xyxy']) for f in window]
                xs = [c[0] for c in centers]
                ys = [c[1] for c in centers]
                drift = np.sqrt((max(xs)-min(xs))**2 + (max(ys)-min(ys))**2)

                if drift < STATIC_THRESH:
                    static_frames.update(window)

        track.detections = {f: d for f, d in track.detections.items()
                            if f not in static_frames}
        if len(track.detections) >= MIN_TRACK_LEN:
            cleaned.append(track)

    return cleaned


def get_camera_motion(vio_path, frame_ts_path, motion_thresh=VIO_MOTION_THRESH):
    """
    Compute which frames have significant camera movement from VIO pose data.
    Returns a set of frame indices where camera is moving.
    """
    import json

    with open(vio_path) as f:
        vio = json.load(f)
    with open(frame_ts_path) as f:
        ts_data = json.load(f)

    t = np.array(vio['t'])
    x = np.array(vio['x'])
    y = np.array(vio['y'])
    z = np.array(vio['z'])

    # Compute velocity magnitude between consecutive VIO poses
    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)
    dz = np.diff(z)
    speed = np.sqrt(dx**2 + dy**2 + dz**2) / (dt + 1e-9)

    # Map VIO timestamps to frame indices
    frame_ts = ts_data['frame_ts']
    # frame_ts keys are strings, values are unix ns
    # VIO t is clip-relative seconds, t=0 at clip start
    first_ns = min(int(v) for v in frame_ts.values())

    moving_frames = set()
    for frame_str, ns in frame_ts.items():
        frame_idx = int(frame_str)
        clip_sec = (int(ns) - first_ns) / 1e9
        # Find closest VIO sample
        closest = np.argmin(np.abs(t - clip_sec))
        if closest < len(speed) and speed[closest] > motion_thresh:
            moving_frames.add(frame_idx)

    return moving_frames