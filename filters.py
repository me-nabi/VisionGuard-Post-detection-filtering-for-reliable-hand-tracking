import numpy as np

from config import IOU_DUPLICATE_THRESH, MAX_AREA, MAX_ASPECT, MIN_AREA, MIN_ASPECT

# Thresholds are defined in config.py (with full rationale comments).

def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def box_iou(a, b):
    """Intersection over Union of two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0

def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

# ── GEOMETRIC FILTERS (single-frame) ─────────────────────────────────────────

def filter_duplicates(detections):
    """
    Merge heavily-overlapping boxes on the same hand.
    Keep the one with higher confidence. Run per-frame.
    Returns filtered list of detections.
    """
    if len(detections) <= 1:
        return detections

    keep = [True] * len(detections)
    # Sort by confidence descending so we always keep the stronger box
    order = sorted(range(len(detections)),
                   key=lambda i: detections[i]['confidence'], reverse=True)

    for i_idx, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[i_idx + 1:]:
            if not keep[j]:
                continue
            iou = box_iou(detections[i]['xyxy'], detections[j]['xyxy'])
            if iou >= IOU_DUPLICATE_THRESH:
                keep[j] = False  # drop the weaker one

    return [detections[i] for i in range(len(detections)) if keep[i]]


def filter_implausible_size(detections):
    """
    Remove boxes that are too small or too large to be a hand.
    """
    result = []
    for det in detections:
        area = box_area(det['xyxy'])
        if MIN_AREA <= area <= MAX_AREA:
            result.append(det)
    return result


def filter_implausible_shape(detections):
    """
    Remove boxes that are too elongated to be a hand.
    Hands are roughly square (aspect ratio ~0.5–2.0).
    """
    result = []
    for det in detections:
        x1, y1, x2, y2 = det['xyxy']
        w = x2 - x1
        h = y2 - y1
        if h == 0:
            continue
        aspect = w / h
        if MIN_ASPECT <= aspect <= MAX_ASPECT:
            result.append(det)
    return result


def apply_geometric_filters(detections):
    """
    Run all three geometric filters in order.
    Returns filtered detections and a log of what was removed.
    """
    log = {}
    original = len(detections)

    detections = filter_duplicates(detections)
    log['after_dedup'] = len(detections)

    detections = filter_implausible_size(detections)
    log['after_size'] = len(detections)

    detections = filter_implausible_shape(detections)
    log['after_shape'] = len(detections)

    log['removed'] = original - len(detections)
    return detections, log