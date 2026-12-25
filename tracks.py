"""Offline, two-sided recovery for designated left/right tracks."""

import numpy as np

PALM = [0, 5, 9, 13, 17]


def project(x, k):
    h = x @ k.T
    return h[..., :2] / np.maximum(h[..., 2:], 1e-8)


def boxes(xy, margin=0.15):
    lo = xy.min(-2)
    hi = xy.max(-2)
    pad = margin * (hi - lo)
    return np.concatenate((lo - pad, hi + pad), -1)


def recover(points, valid, score, ids, fps, k=None):
    """Return repaired points, visibility, confidence and a mask of changed hands.
    Decisions use image-plane palm motion. A gap can't be filled from another fill.
    """
    out = points.astype(float).copy()
    conf = score.astype(float).copy()
    filled = np.zeros_like(valid)
    xy = points if k is None else project(points, k)
    time = ids.astype(float) / fps
    for s in range(2):
        palm = xy[:, s, PALM]
        center = palm.mean(1)
        span = np.maximum(1, np.linalg.norm(np.ptp(xy[:, s], axis=1), axis=1))
        axis = palm[:, 2] - palm[:, 0]
        axis = axis / np.maximum(1, np.linalg.norm(axis, axis=1, keepdims=True))
        # A sudden departure followed by a return can be a takeover.
        jump = np.linalg.norm(np.diff(center, axis=0), axis=1) / np.minimum(
            span[1:], span[:-1]
        )
        reliable = valid[:, s] & (score[:, s] >= 0.4)
        anchors = np.flatnonzero(reliable)
        starts = set(np.flatnonzero(np.diff(anchors) > 1))
        starts.update(
            np.flatnonzero((np.diff(anchors) == 1) & (jump[anchors[:-1]] > 0.6))
        )
        for i in sorted(starts):
            a = anchors[i]
            if filled[a, s]:
                continue
            for b in anchors[i + 1 :]:
                dt = time[b] - time[a]
                if dt > 0.27:
                    break
                if b == a + 1:
                    continue
                length = min(span[a], span[b])
                if max(span[a], span[b]) > 1.5 * length or axis[a] @ axis[b] < 0.55:
                    continue
                if np.linalg.norm(center[a] - center[b]) > length * (0.18 + 2.5 * dt):
                    continue
                mid = slice(a + 1, b)
                w = (time[mid] - time[a]) / dt
                line = center[a] + w[:, None] * (center[b] - center[a])
                outside = np.linalg.norm(center[mid] - line, axis=-1) > length * 0.65
                # Never overwrite an uninterrupted plausible reach.
                if np.any(reliable[mid]) and (
                    jump[a] < 0.6
                    or jump[b - 1] < 0.6
                    or not outside[reliable[mid]].all()
                ):
                    continue
                if (
                    k is not None
                    and abs(points[a, s, 0, 2] - points[b, s, 0, 2]) > 0.15
                ):
                    continue
                out[mid, s] = points[a, s] + w[:, None, None] * (
                    points[b, s] - points[a, s]
                )
                filled[mid, s] = True
                conf[mid, s] = 0.45 * min(score[a, s], score[b, s]) * np.exp(-dt * 3)
                break
        # Re-rank by temporal support, preserving original operating-point decisions.
        if len(ids) > 2:
            w = (time[1:-1] - time[:-2]) / (time[2:] - time[:-2])
            residual = (
                center[1:-1] - center[:-2] - w[:, None] * (center[2:] - center[:-2])
            )
            err = np.linalg.norm(residual, axis=-1) / span[1:-1]
            ok = valid[2:, s] & valid[1:-1, s] & valid[:-2, s]
            quality = np.where(ok, np.exp(-np.minimum(err, 0.6)), 0.8)
            conf[1:-1, s] = np.maximum(0.05, conf[1:-1, s] * quality)
    mask = valid | filled
    return out, mask, np.where(mask, conf, 0), filled
