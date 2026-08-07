import json
import numpy as np

# Load the data
with open('data/0c54a47b_t010/hand_boxes.json') as f:
    boxes_data = json.load(f)

with open('data/0c54a47b_t010/meta.json') as f:
    meta = json.load(f)

print("=== META ===")
print(json.dumps(meta, indent=2))

print("\n=== BOX STATS ===")
frames = boxes_data['frames']
detection_counts = [len(f['detections']) for f in frames]
print(f"Total frames with detections: {len(frames)}")
print(f"Max detections in one frame: {max(detection_counts)}")
print(f"Frames with 3+ detections: {sum(1 for c in detection_counts if c >= 3)}")

# Look at box sizes to understand hand dimensions
widths, heights, areas = [], [], []
for frame in frames:
    for det in frame['detections']:
        x1, y1, x2, y2 = det['xyxy']
        w, h = x2 - x1, y2 - y1
        widths.append(w)
        heights.append(h)
        areas.append(w * h)

print(f"\nBox width  - min:{min(widths):.0f} median:{np.median(widths):.0f} max:{max(widths):.0f}")
print(f"Box height - min:{min(heights):.0f} median:{np.median(heights):.0f} max:{max(heights):.0f}")
print(f"Box area   - min:{min(areas):.0f} median:{np.median(areas):.0f} max:{max(areas):.0f}")
print(f"Aspect ratio (w/h) - min:{min(w/h for w,h in zip(widths,heights)):.2f} max:{max(w/h for w,h in zip(widths,heights)):.2f} median:{np.median([w/h for w,h in zip(widths,heights)]):.2f}")

# Look at confidence distribution
confs = [d['confidence'] for f in frames for d in f['detections']]
print(f"\nConfidence - min:{min(confs):.3f} median:{np.median(confs):.3f} max:{max(confs):.3f}")
print(f"Below 0.2: {sum(1 for c in confs if c < 0.2)} ({100*sum(1 for c in confs if c < 0.2)/len(confs):.1f}%)")
print(f"Below 0.3: {sum(1 for c in confs if c < 0.3)} ({100*sum(1 for c in confs if c < 0.3)/len(confs):.1f}%)")

# Check duplicate candidates (3+ detections same class same frame)
print("\n=== DUPLICATE EXAMPLES ===")
for frame in frames[:100]:
    if len(frame['detections']) >= 3:
        print(f"\nFrame {frame['frame']}: {len(frame['detections'])} detections")
        for d in frame['detections']:
            x1,y1,x2,y2 = d['xyxy']
            print(f"  class={d['class']} conf={d['confidence']:.3f} size={x2-x1:.0f}x{y2-y1:.0f}")