import json
from filters import apply_geometric_filters, box_iou

with open('data/0c54a47b_t010/hand_boxes.json') as f:
    data = json.load(f)

frames = data['frames']

total_before = 0
total_after = 0
frames_changed = 0

for frame in frames:
    dets = frame['detections']
    total_before += len(dets)
    filtered, log = apply_geometric_filters(dets)
    total_after += len(filtered)
    if log['removed'] > 0:
        frames_changed += 1

print(f"Total detections before: {total_before}")
print(f"Total detections after:  {total_after}")
print(f"Removed: {total_before - total_after} ({100*(total_before-total_after)/total_before:.1f}%)")
print(f"Frames affected: {frames_changed}")

# Show what happened to our known noisy frames
print("\n=== SPOT CHECK on known noisy frames ===")
for frame in frames:
    if frame['frame'] in [5, 28, 51, 59, 61]:
        dets = frame['detections']
        filtered, log = apply_geometric_filters(dets)
        print(f"\nFrame {frame['frame']}: {len(dets)} → {len(filtered)} detections")
        print(f"  Log: {log}")
        for d in filtered:
            x1,y1,x2,y2 = d['xyxy']
            print(f"  KEPT  class={d['class']} conf={d['confidence']:.3f} size={x2-x1:.0f}x{y2-y1:.0f}")
        removed = [d for d in dets if d not in filtered]
        for d in removed:
            x1,y1,x2,y2 = d['xyxy']
            print(f"  GONE  class={d['class']} conf={d['confidence']:.3f} size={x2-x1:.0f}x{y2-y1:.0f}")