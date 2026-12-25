"""Compare two sets of detections for the same images. This measures agreement, not correctness."""

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every box in `a` with every box in `b`. Boxes are x1, y1, x2, y2."""
    size = np.minimum(a[:, None, 2:4], b[None, :, 2:4]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.clip(size, 0, None).prod(axis=2)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return shared / np.maximum(area_a[:, None] + area_b[None] - shared, 1e-9)


def match(reference: np.ndarray, candidate: np.ndarray, min_iou: float) -> list:
    """Pair boxes one to one, best overlap first. Returns (reference index, candidate index, overlap).

    Rows are x1, y1, x2, y2, confidence, class. Only boxes of the same class can be paired.
    """
    if not len(reference) or not len(candidate):
        return []
    overlap = box_iou(reference, candidate)
    overlap[reference[:, 5][:, None] != candidate[:, 5][None]] = 0
    pairs, used_r, used_c = [], set(), set()
    for flat in np.argsort(-overlap, axis=None, kind='stable'):
        r, c = divmod(int(flat), len(candidate))
        if overlap[r, c] < min_iou:
            break
        if r not in used_r and c not in used_c:
            pairs.append((r, c, float(overlap[r, c])))
            used_r.add(r)
            used_c.add(c)
    return pairs


def compare(reference: list, candidate: list, conf: float = 0.25, lower_conf: float = 0.20) -> dict:
    """Compare per-image detections above `conf`.

    A reference box missed at `conf` but found at `lower_conf` only slipped under the threshold.
    """
    if len(reference) != len(candidate):
        raise ValueError(f'Different numbers of images: {len(reference)} and {len(candidate)}')
    total = extra = found = found_90 = near = wrong_class = 0
    overlaps, changes = [], []
    for ref, low in zip(reference, candidate):
        ref = ref[ref[:, 4] >= conf]
        cand = low[low[:, 4] >= conf]
        pairs = match(ref, cand, 0.5)
        found_90 += len(match(ref, cand, 0.9))
        matched = {r for r, _, _ in pairs}
        missed = np.array([i for i in range(len(ref)) if i not in matched], dtype=int)
        near += len(match(ref[missed], low[low[:, 4] >= lower_conf], 0.5))
        unused = np.array([i for i in range(len(cand)) if i not in {c for _, c, _ in pairs}], dtype=int)
        if len(missed) and len(unused):
            wrong_class += int((box_iou(ref[missed], cand[unused]).max(axis=1) >= 0.5).sum())
        total += len(ref)
        found += len(pairs)
        extra += len(cand) - len(pairs)
        overlaps += [overlap for _, _, overlap in pairs]
        changes += [abs(float(ref[r, 4] - cand[c, 4])) for r, c, _ in pairs]
    return {
        'images': len(reference),
        'reference_boxes': total,
        'found': found,
        'found_share': found / total if total else None,
        'found_share_iou90': found_90 / total if total else None,
        'missed': total - found,
        'missed_but_just_below_threshold': near,
        'missed_with_another_class': wrong_class,
        'extra': extra,
        'mean_overlap': float(np.mean(overlaps)) if overlaps else None,
        'mean_confidence_change': float(np.mean(changes)) if changes else None,
    }
