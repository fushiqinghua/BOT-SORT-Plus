"""Frozen R2 center alignment and training-conditioned observation noise."""

import numpy as np

from association import iou


WH = np.array([640, 512])
SIZE_CUTS = (8, 16, 32)
HISTORY_WINDOW = 5
HISTORY_MIN = 3
HISTORY_Q = .70
HISTORY_IOU = .50
HISTORY_MARGIN = .05
SCALE_RATIO = 2.
STRENGTHS = (.25, .5, 1.)


def centers(boxes):
    return (boxes[..., :2] + boxes[..., 2:]) * .5


def sizes(boxes):
    return np.sqrt(np.maximum(0, np.prod(boxes[..., 2:] - boxes[..., :2], axis=-1)))


def size_bin(side):
    return np.searchsorted(SIZE_CUTS, side, side="right")


def area_box(box):
    return float(np.prod(box[2:] - box[:2]))


def cell_indices(boxes):
    pos = centers(boxes)
    x, y = (pos >= WH * .5).T.astype(int)
    return np.column_stack((size_bin(sizes(boxes)), y, x))


def fit_spatial(pairs):
    """Median of clip medians in a fixed 2×2 grid and four size intervals."""
    cells, scales = {}, {}
    by_clip = {}
    for seq, entries in pairs.items():
        indices = cell_indices(entries[:, :4])
        residuals = centers(entries[:, 4:]) - centers(entries[:, :4])
        by_clip[seq] = indices, residuals
    for scale in range(4):
        blocks = [values[indices[:, 0] == scale] for indices, values in by_clip.values()]
        medians = [np.median(block, axis=0) for block in blocks if len(block) >= 20]
        base = np.median(medians, axis=0) if len(medians) >= 5 else np.zeros(2)
        scales[str(scale)] = dict(offset=base.tolist(), clips=len(medians), observations=sum(map(len, blocks)))
        for y in range(2):
            for x in range(2):
                blocks = [values[(indices == (scale, y, x)).all(axis=1)] for indices, values in by_clip.values()]
                local = [np.median(block, axis=0) for block in blocks if len(block) >= 20]
                count = len(local)
                # Shrink poorly supported spatial cells toward their scale median.
                weight = count / (count + 8) if count >= 5 else 0.
                direct = np.median(local, axis=0) if weight else base
                delta = np.clip(weight * direct + (1 - weight) * base, -8, 8)
                cells[f"{scale}:{y}:{x}"] = dict(offset=delta.tolist(), clips=count,
                                                observations=sum(map(len, blocks)), spatial_weight=weight)
    return dict(cells=cells, scales=scales, min_samples_per_clip_cell=20, min_clips=5, shrinkage_clips=8)


def offset_cells(boxes, spatial):
    if not len(boxes):
        return np.empty((0, 2))
    indices = cell_indices(boxes)
    return np.array([spatial["cells"][f"{scale}:{y}:{x}"]["offset"] for scale, y, x in indices])


def shift_boxes(boxes, delta):
    uncut = boxes + np.concatenate((delta, delta), axis=-1)
    return np.clip(uncut, 0, np.tile(WH, 2))


def iou_rows(first, second):
    joint = np.maximum(0, np.minimum(first[..., 2:], second[..., 2:]) - np.maximum(first[..., :2], second[..., :2]))
    intersect = joint.prod(axis=-1)
    union = (first[..., 2:] - first[..., :2]).prod(axis=-1) + (second[..., 2:] - second[..., :2]).prod(axis=-1) - intersect
    return np.divide(intersect, union, out=np.zeros_like(intersect), where=union > 0)


def good_pairs(anchors, rgb, rgb_q, thermal, thermal_q):
    """Mutual one-to-one matches in a common coordinate system, without labels."""
    if not len(anchors) or not len(rgb) or not len(thermal):
        return {}

    def select(detections, quality):
        score = iou(anchors, detections)
        score[:, quality < HISTORY_Q] = 0
        best = np.argmax(score, axis=1)
        favors = np.argmax(score, axis=0)
        back_score = score.copy()
        best_values = score[np.arange(len(anchors)), best].copy()
        score[np.arange(len(anchors)), best] = 0
        row_margin = best_values - score.max(axis=1)
        # Reject columns whose best anchor is too close to another anchor.
        col_best = back_score[favors, np.arange(len(detections))].copy()
        back_score[favors, np.arange(len(detections))] = 0
        col_margin = col_best - back_score.max(axis=0)
        return {idx: int(best[idx]) for idx in range(len(anchors))
                if best_values[idx] >= HISTORY_IOU and favors[best[idx]] == idx
                and row_margin[idx] >= HISTORY_MARGIN and col_margin[best[idx]] >= HISTORY_MARGIN}

    visible = select(rgb, rgb_q)
    infrared = select(thermal, thermal_q)
    return {idx: (visible[idx], infrared[idx]) for idx in visible.keys() & infrared.keys()}


def historical_offset(history, frame, side):
    """Past five frames only, with scale and unstable-offset fallbacks."""
    recent = [item for item in history if 1 <= frame - item[0] <= HISTORY_WINDOW]
    compatible = [(t, delta) for t, old_side, delta in recent
                  if max(old_side, side) <= SCALE_RATIO * min(old_side, side)]
    if len(compatible) < HISTORY_MIN:
        return None
    samples = np.asarray([row[1] for row in compatible])
    offset = np.median(samples, axis=0)
    dispersion = float(np.median(np.linalg.norm(samples - offset, axis=1)))
    # Unstable local histories fall back to the fitted A1 correction.
    if dispersion > max(1., .2 * side):
        return None
    cap = min(8., max(1., .5 * side))
    norm = float(np.linalg.norm(offset))
    return offset * min(1., cap / norm) if norm else offset


def append_history(history, frame, side, residual):
    history[:] = [entry for entry in history if frame - entry[0] < HISTORY_WINDOW]
    if history and history[-1][0] >= frame:
        raise ValueError("Trajectory-conditioned history must be strictly causal")
    history.append((frame, side, np.asarray(residual, dtype=float)))


def make_interpretation(prior, row, dx):
    """Translate mapped envelope/center, recheck clipping, keep physical key."""
    x = np.asarray(row["native"], dtype=float)
    if dx is None:
        removed = np.zeros(2)
    else:
        removed = np.asarray(dx, dtype=float)
    shifted = np.r_[x[:2] + removed, x[2:] + removed]
    c = (shifted[:2] + shifted[2:]) * .5
    bounds = np.clip(shifted, 0, np.tile(WH, 2))
    if np.any(c < 0) or np.any(c > WH) or np.any(bounds[2:] <= bounds[:2]):
        return None
    return dict(row, mapped=bounds.tolist(), center=c.tolist(), visible_fraction=area_box(bounds)/area_box(x),
                alignment_offset=removed.tolist(), alignment_scope=prior)


def center_noise(model, modality, side, q, native):
    """Use measured squared residuals once and cap variance relative to native R."""
    table = model["noise"][modality]
    slot = table[f"{size_bin(side)}:{int(q>=.75)}"]
    covariance = np.asarray(slot["center_variance"], dtype=float)
    original = np.diag(native)
    diag = np.minimum(np.maximum(covariance, original), 16 * original)
    return np.diag(diag)


def update_with_noise(mean, covariance, center, noise):
    gain = np.linalg.solve(covariance[:2, :2] + noise, covariance[:2, :]).T
    residual = np.eye(8)
    residual[:, :2] -= gain
    out = mean + gain @ (np.asarray(center) - mean[:2])
    post = residual @ covariance @ residual.T + gain @ noise @ gain.T
    post = (post + post.T) * .5
    if (not np.isfinite(out).all() or not np.isfinite(post).all() or (out[2:4] <= 0).any()
            or (out[:2] < 0).any() or (out[:2] > WH).any() or np.linalg.eigvalsh(post).min() < -1e-7):
        return None
    return out, post, noise
