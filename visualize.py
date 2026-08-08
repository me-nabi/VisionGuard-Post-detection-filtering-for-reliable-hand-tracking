"""
Visualize the VisionGuard pipeline for one session.

Draws raw detector output (thin red) against what VisionGuard actually kept
(thick green, labeled with handedness + confidence + track id), with a HUD
showing per-frame counts. Downloads video_left.mp4 from R2 on demand if it
isn't already in data/<session_id>/.

Usage:
    python3 visualize.py <session_id>
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

import boto3
import cv2
import numpy as np
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_OUT_DIR = os.path.join(BASE_DIR, "outputs", "videos")
FRAMES_OUT_DIR = os.path.join(BASE_DIR, "outputs", "frames")

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2

FFMPEG_CRF = 23
FFMPEG_PRESET = "fast"

# ── Drawing style (BGR, since we draw with cv2) ────────────────────────────
RED = (0, 0, 255)          # raw detector output
GREEN = (0, 220, 0)        # survived the pipeline
RAW_THICKNESS = 1
KEPT_THICKNESS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX

MIN_RAW_FOR_SAMPLE_FRAME = 3   # "interesting" = enough raw boxes to show filtering
NUM_SAMPLE_FRAMES = 5
SAMPLE_PANEL_WIDTH = 480        # resized width per frame in the comparison PNG


# ── R2 connection (mirrors download_data.py, kept self-contained here) ─────

def get_s3_client():
    load_dotenv()
    endpoint_url = os.environ.get("R2_ENDPOINT_URL")
    access_key = os.environ.get("R2_ACCESS_KEY_ID")
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    bucket = os.environ.get("R2_BUCKET")

    missing = [
        name
        for name, val in [
            ("R2_ENDPOINT_URL", endpoint_url),
            ("R2_ACCESS_KEY_ID", access_key),
            ("R2_SECRET_ACCESS_KEY", secret_key),
            ("R2_BUCKET", bucket),
        ]
        if not val
    ]
    if missing:
        sys.exit(f"Missing required .env variables: {', '.join(missing)}")

    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )
    return client, bucket


def download_with_retry(client, bucket, key, dest_path):
    """Download one object, retrying up to MAX_RETRIES times on transient errors."""
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client.download_file(bucket, key, dest_path)
            return True
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ("404", "NoSuchKey"):
                sys.exit(f"{key} not found in bucket.")
            last_error = e
        except EndpointConnectionError as e:
            last_error = e

        if attempt < MAX_RETRIES:
            wait = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(f"  ! error downloading {key} (attempt {attempt}/{MAX_RETRIES}): "
                  f"{last_error}. Retrying in {wait}s...")
            time.sleep(wait)

    sys.exit(f"Failed to download {key} after {MAX_RETRIES} attempts: {last_error}")


def ensure_video(session_id):
    """Return local path to video_left.mp4, downloading it from R2 if missing."""
    video_path = os.path.join(DATA_DIR, session_id, "video_left.mp4")
    if os.path.exists(video_path) and os.path.getsize(video_path) > 0:
        return video_path

    print(f"video_left.mp4 not found locally for {session_id}, downloading from R2...")
    client, bucket = get_s3_client()
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    download_with_retry(client, bucket, f"{session_id}/video_left.mp4", video_path)
    print("Download complete.")
    return video_path


# ── H.264 output (OpenCV's mp4v isn't browser/st.video-playable) ───────────

def find_ffmpeg():
    """
    Locate an ffmpeg binary: prefer one on PATH, else fall back to the
    static binary bundled by the optional imageio-ffmpeg package (a pip
    install, no sudo/system package manager needed) — ffmpeg isn't always
    present on the host but that package can still provide a real binary.
    """
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode_h264(ffmpeg_path, input_path, output_path):
    """Re-encode input_path to H.264 (browser/st.video-compatible) at output_path."""
    result = subprocess.run(
        [
            ffmpeg_path, "-y", "-i", input_path,
            "-vcodec", "libx264", "-crf", str(FFMPEG_CRF), "-preset", FFMPEG_PRESET,
            "-movflags", "+faststart", output_path,
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        sys.exit(f"ffmpeg re-encode failed:\n{result.stderr[-2000:]}")


def open_writer_no_ffmpeg(path, fps, size):
    """
    No ffmpeg available: try OpenCV's avc1 (H.264) fourcc directly so the
    output might still be browser-playable, falling back to mp4v if the
    local OpenCV/ffmpeg build can't actually encode H.264 (e.g. no hardware
    encoder) — in that case browser playback is not guaranteed.
    """
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if writer.isOpened():
        return writer

    print("  ! avc1 codec not supported by this OpenCV/ffmpeg build — falling back "
          "to mp4v. Browser playback may not work; install ffmpeg to fix this.")
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


# ── Data prep ────────────────────────────────────────────────────────────────

def load_raw_per_frame(session_path):
    """frame_idx -> list of raw detections, straight from hand_boxes.json."""
    import json
    with open(os.path.join(session_path, "hand_boxes.json")) as f:
        data = json.load(f)
    return {f["frame"]: f["detections"] for f in data["frames"]}


def build_kept_per_frame(final_tracks):
    """frame_idx -> list of (track_id, detection) that survived the full pipeline."""
    kept = {}
    for track in final_tracks:
        for frame_idx, det in track.detections.items():
            kept.setdefault(frame_idx, []).append((track.id, det))
    return kept


# ── Drawing ──────────────────────────────────────────────────────────────────

def draw_raw_boxes(frame, raw_dets):
    for det in raw_dets:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, RAW_THICKNESS)
    return frame


def draw_kept_boxes(frame, kept_dets):
    """kept_dets: list of (track_id, detection)."""
    for track_id, det in kept_dets:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, KEPT_THICKNESS)

        hand = "L" if det.get("handedness") == "left" else "R"
        label = f"{hand} {det['confidence']:.2f}"
        cv2.putText(frame, label, (x1, y2 + 18), FONT, 0.5, GREEN, 2)

        cv2.putText(frame, str(track_id), (x1 + 2, y1 + 14), FONT, 0.45, GREEN, 1)
    return frame


def draw_hud(frame, frame_idx, raw_count, kept_count, total_tracks):
    lines = [
        f"Frame: {frame_idx}",
        f"Raw detections: {raw_count}",
        f"Kept detections: {kept_count}",
        f"Total tracks: {total_tracks}",
    ]
    # semi-transparent backing so text stays readable over busy scenes
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (260, 20 + 22 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    y = 22
    for line in lines:
        cv2.putText(frame, line, (10, y), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
    return frame


# ── Sample comparison panel (PNG) ───────────────────────────────────────────

def to_pil_thumb(frame_bgr, width=SAMPLE_PANEL_WIDTH):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    h = int(img.height * width / img.width)
    return img.resize((width, h))


def build_sample_panel(samples, out_path):
    """
    samples: list of (frame_idx, raw_only_frame_bgr, kept_only_frame_bgr,
                       raw_count, kept_count)
    Stacks them into one PNG: each row is [RAW | KEPT] with a caption.
    """
    font = ImageFont.load_default()
    thumbs = [
        (idx, to_pil_thumb(raw_f), to_pil_thumb(kept_f), rc, kc)
        for idx, raw_f, kept_f, rc, kc in samples
    ]
    if not thumbs:
        return

    pad = 10
    caption_h = 20
    thumb_w, thumb_h = thumbs[0][1].size
    row_h = caption_h + thumb_h + pad
    panel_w = pad + thumb_w + pad + thumb_w + pad
    panel_h = pad + row_h * len(thumbs)

    panel = Image.new("RGB", (panel_w, panel_h), (30, 30, 30))
    draw = ImageDraw.Draw(panel)

    y = pad
    for idx, raw_thumb, kept_thumb, rc, kc in thumbs:
        caption = f"Frame {idx}  -  raw: {rc} boxes (red)   kept: {kc} boxes (green)"
        draw.text((pad, y), caption, fill=(255, 255, 255), font=font)
        panel.paste(raw_thumb, (pad, y + caption_h))
        panel.paste(kept_thumb, (pad + thumb_w + pad, y + caption_h))
        y += row_h

    panel.save(out_path)


def pick_sample_frame_ids(raw_per_frame, n=NUM_SAMPLE_FRAMES):
    candidates = sorted(
        idx for idx, dets in raw_per_frame.items() if len(dets) >= MIN_RAW_FOR_SAMPLE_FRAME
    )
    if not candidates:
        return []
    if len(candidates) <= n:
        return candidates
    picks = np.linspace(0, len(candidates) - 1, n).round().astype(int)
    return sorted({candidates[i] for i in picks})


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize VisionGuard filtering for one session.")
    parser.add_argument("session_id", help="e.g. 0c54a47b_t010")
    args = parser.parse_args()

    session_path = os.path.join(DATA_DIR, args.session_id)
    if not os.path.isdir(session_path):
        sys.exit(f"No such session directory: {session_path}")

    os.makedirs(VIDEO_OUT_DIR, exist_ok=True)
    os.makedirs(FRAMES_OUT_DIR, exist_ok=True)

    video_path = ensure_video(args.session_id)

    print(f"Running pipeline on {args.session_id}...")
    result = Pipeline(session_path).run()
    total_tracks = len(result.final_tracks)
    print(f"Stage counts: {result.stage_counts}")
    print(f"Final tracks: {total_tracks}")

    raw_per_frame = load_raw_per_frame(session_path)
    kept_per_frame = build_kept_per_frame(result.final_tracks)
    sample_frame_ids = set(pick_sample_frame_ids(raw_per_frame))
    samples = []  # (frame_idx, raw_only_bgr, kept_only_bgr, raw_count, kept_count)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video_path = os.path.join(VIDEO_OUT_DIR, f"{args.session_id}_annotated.mp4")

    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path:
        # Write with OpenCV's always-available mp4v codec to a throwaway file,
        # then re-encode to H.264 with ffmpeg. Smallest output, full browser
        # support, and doesn't depend on OpenCV's own (often missing) H.264
        # encoder.
        raw_write_path = os.path.join(VIDEO_OUT_DIR, f"{args.session_id}_annotated.raw.mp4")
        writer = cv2.VideoWriter(raw_write_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    else:
        print("  ! ffmpeg not found (checked PATH and imageio-ffmpeg) — "
              "install ffmpeg for reliable browser-compatible output.")
        raw_write_path = out_video_path
        writer = open_writer_no_ffmpeg(out_video_path, fps, (width, height))

    frame_idx = 0
    with tqdm(total=frame_count, desc="Annotating frames", unit="frame") as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            raw_dets = raw_per_frame.get(frame_idx, [])
            kept_dets = kept_per_frame.get(frame_idx, [])

            if frame_idx in sample_frame_ids:
                samples.append((
                    frame_idx,
                    draw_raw_boxes(frame.copy(), raw_dets),
                    draw_kept_boxes(frame.copy(), kept_dets),
                    len(raw_dets),
                    len(kept_dets),
                ))

            annotated = draw_raw_boxes(frame, raw_dets)
            annotated = draw_kept_boxes(annotated, kept_dets)
            annotated = draw_hud(annotated, frame_idx, len(raw_dets), len(kept_dets), total_tracks)
            writer.write(annotated)

            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()

    if ffmpeg_path:
        print("Re-encoding to H.264 with ffmpeg...")
        encode_h264(ffmpeg_path, raw_write_path, out_video_path)
        os.remove(raw_write_path)

    sample_png_path = os.path.join(FRAMES_OUT_DIR, f"{args.session_id}_samples.png")
    build_sample_panel(samples, sample_png_path)

    print("\nDone.")
    print(f"Annotated video: {out_video_path}")
    print(f"Sample comparison PNG ({len(samples)} frames): {sample_png_path}")


if __name__ == "__main__":
    main()
