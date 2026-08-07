import json
from filters import apply_geometric_filters
from tracker import (build_tracks, filter_flickers,
                     filter_impossible_jumps, filter_static_detections,
                     get_camera_motion)

SESSION = '0c54a47b_t010'

# Load data
with open(f'data/{SESSION}/hand_boxes.json') as f:
    data = json.load(f)

frames = data['frames']
print(f"Loaded {len(frames)} frames, {data['total_detections']} total detections")

# Step 1: Geometric filters
print("\n── Step 1: Geometric filters ──")
geo_frames = []
geo_removed = 0
for frame in frames:
    filtered, log = apply_geometric_filters(frame['detections'])
    geo_removed += log['removed']
    if filtered:
        geo_frames.append({'frame': frame['frame'], 'detections': filtered})

total_geo = sum(len(f['detections']) for f in geo_frames)
print(f"After geometric filters: {total_geo} detections ({geo_removed} removed)")

# Step 2: Build tracks
print("\n── Step 2: Build tracks ──")
tracks = build_tracks(geo_frames)
print(f"Tracks created: {len(tracks)}")
print(f"Track lengths: min={min(t.length() for t in tracks)} "
      f"max={max(t.length() for t in tracks)} "
      f"median={sorted(t.length() for t in tracks)[len(tracks)//2]}")

# Step 3: Temporal filter — flickers
print("\n── Step 3: Remove flickers (tracks < 3 frames) ──")
tracks = filter_flickers(tracks)
print(f"Tracks remaining: {len(tracks)}")

# Step 4: Temporal filter — impossible jumps
print("\n── Step 4: Remove impossible jumps ──")
before = sum(t.length() for t in tracks)
tracks = filter_impossible_jumps(tracks)
after = sum(t.length() for t in tracks)
print(f"Tracks remaining: {len(tracks)}, detections: {before} → {after}")

# Step 5: Temporal filter — static detections
print("\n── Step 5: Remove static detections ──")
moving_frames = get_camera_motion(
    f'data/{SESSION}/vio_pose.json',
    f'data/{SESSION}/frame_ts.json'
)
print(f"Camera moving in {len(moving_frames)} frames")
before = len(tracks)
tracks = filter_static_detections(tracks, moving_frames)
print(f"Tracks remaining: {len(tracks)} (removed {before - len(tracks)} static)")

# Final summary
print("\n── Final Results ──")
total_final = sum(t.length() for t in tracks)
print(f"Final track count: {len(tracks)}")
print(f"Final detection count: {total_final}")
print(f"Original detections: {data['total_detections']}")
print(f"Total removed: {data['total_detections'] - total_final} "
      f"({100*(data['total_detections']-total_final)/data['total_detections']:.1f}%)")

# Show track details
print("\n── Track summary ──")
for t in sorted(tracks, key=lambda x: -x.length())[:10]:
    frames_list = sorted(t.detections.keys())
    classes = set(d['class'] for d in t.detections.values())
    confs = [d['confidence'] for d in t.detections.values()]
    print(f"Track {t.id}: {t.length()} frames "
          f"[{frames_list[0]}–{frames_list[-1]}] "
          f"class={classes} conf_avg={sum(confs)/len(confs):.2f}")