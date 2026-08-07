"""
Download VisionGuard session data (JSON only, no videos) from the R2 bucket.

For each session folder in the bucket, downloads:
    hand_boxes.json, frame_ts.json, vio_pose.json, meta.json
into data/<session_name>/. Already-downloaded files are skipped, so the
script can be safely re-run to resume an interrupted download.

Credentials are read from a local .env file (see .env.example / README).
"""

import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError
from dotenv import load_dotenv
from tqdm import tqdm

# Files we want per session. video_left.mp4 / video_right.mp4 are
# intentionally excluded for now.
TARGET_FILES = ["hand_boxes.json", "frame_ts.json", "vio_pose.json", "meta.json"]

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each retry: 2s, 4s, 8s


def get_s3_client():
    """Build a boto3 S3 client pointed at the R2 endpoint."""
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


def list_session_names(client, bucket):
    """List top-level 'folders' (session names) in the bucket."""
    sessions = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Delimiter="/"):
        for prefix in page.get("CommonPrefixes", []):
            # prefix['Prefix'] looks like "0c54a47b_t010/"
            sessions.append(prefix["Prefix"].rstrip("/"))
    return sorted(sessions)


def download_with_retry(client, bucket, key, dest_path):
    """
    Download a single object, retrying on network/transient errors.

    Returns the number of bytes downloaded, or None if the object doesn't
    exist (404) or all retries were exhausted.
    """
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client.download_file(bucket, key, dest_path)
            return os.path.getsize(dest_path)
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ("404", "NoSuchKey"):
                # Object genuinely doesn't exist in the bucket — don't retry.
                tqdm.write(f"  ! {key} not found in bucket, skipping")
                return None
            last_error = e
        except EndpointConnectionError as e:
            last_error = e
        except Exception as e:  # noqa: BLE001 - broad by design, we retry+log
            last_error = e

        if attempt < MAX_RETRIES:
            wait = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            tqdm.write(
                f"  ! error downloading {key} (attempt {attempt}/{MAX_RETRIES}): "
                f"{last_error}. Retrying in {wait}s..."
            )
            time.sleep(wait)

    tqdm.write(f"  x giving up on {key} after {MAX_RETRIES} attempts: {last_error}")
    # Clean up any partial file left behind by a failed download.
    if os.path.exists(dest_path):
        os.remove(dest_path)
    return None


def download_session(client, bucket, session_name):
    """
    Download the target JSON files for one session.

    Returns (bytes_downloaded, files_downloaded, files_failed).
    Files that already exist locally are skipped (resume support).
    """
    session_dir = os.path.join(DATA_DIR, session_name)
    os.makedirs(session_dir, exist_ok=True)

    bytes_downloaded = 0
    files_downloaded = 0
    files_failed = 0

    for filename in TARGET_FILES:
        dest_path = os.path.join(session_dir, filename)
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            continue  # already downloaded, resume support

        key = f"{session_name}/{filename}"
        size = download_with_retry(client, bucket, key, dest_path)
        if size is None:
            files_failed += 1
        else:
            bytes_downloaded += size
            files_downloaded += 1

    return bytes_downloaded, files_downloaded, files_failed


def session_already_complete(session_name):
    """True if all target files already exist locally for this session."""
    session_dir = os.path.join(DATA_DIR, session_name)
    return all(
        os.path.exists(os.path.join(session_dir, f))
        and os.path.getsize(os.path.join(session_dir, f)) > 0
        for f in TARGET_FILES
    )


def format_bytes(num_bytes):
    """Human-readable byte size, e.g. 1536000 -> '1.46 MB'."""
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    client, bucket = get_s3_client()

    print(f"Connecting to bucket '{bucket}'...")
    sessions = list_session_names(client, bucket)
    print(f"Found {len(sessions)} session(s) in bucket.")

    already_complete = [s for s in sessions if session_already_complete(s)]
    to_process = [s for s in sessions if s not in already_complete]
    print(
        f"{len(already_complete)} already downloaded (skipping), "
        f"{len(to_process)} to fetch."
    )

    total_bytes = 0
    sessions_downloaded = 0
    sessions_with_failures = 0

    with tqdm(total=len(sessions), desc="Sessions", unit="session") as pbar:
        pbar.update(len(already_complete))

        for session_name in to_process:
            pbar.set_postfix_str(session_name)
            bytes_dl, files_dl, files_failed = download_session(
                client, bucket, session_name
            )
            total_bytes += bytes_dl
            if files_dl > 0:
                sessions_downloaded += 1
            if files_failed > 0:
                sessions_with_failures += 1
            pbar.update(1)

    # --- Summary ---
    print("\n" + "=" * 50)
    print("Download summary")
    print("=" * 50)
    print(f"Sessions in bucket:        {len(sessions)}")
    print(f"Already downloaded (skip): {len(already_complete)}")
    print(f"Newly downloaded:          {sessions_downloaded}")
    print(f"Sessions with failures:    {sessions_with_failures}")
    print(f"Total data downloaded:     {format_bytes(total_bytes)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
