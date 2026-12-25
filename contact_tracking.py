"""Two-sided association of anatomical hand tracks under contact and partial visibility."""

import numpy as np
from blend import check_pair
from tracks import PALM, boxes, project
from tracking_v2 import surface_bounds
from scipy.optimize import linear_sum_assignment


def overlap(a, b):
    def area(d):
        return np.maximum(0.0, d).prod(-1)

    inter = area(
        np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    )
    return inter / np.maximum(
        area(a[..., 2:] - a[..., :2]) + area(b[..., 2:] - b[..., :2]) - inter, 1.0e-9
    )


def anchors(d):
    # Highest confidence raw observation per anatomical side, in each orientation.
    rows = d["observations"]
    choices = []
    for s in (0, 1):
        score = rows[..., 4] * (rows[..., 5] == s)
        best = np.take_along_axis(rows, score.argmax(2)[..., None, None], axis=2)[
            :, :, 0
        ]
        choices.append((best[..., :4], score.max(2)))
    rect = np.stack([a for a, b in choices], axis=1)
    conf = np.stack([b for a, b in choices], axis=1)
    consistency = overlap(rect[:, :, 0], rect[:, :, 1])
    close = consistency > 0.45
    dominant = conf.argmax(2)
    w = conf**2 * np.where(close[..., None], 1, dominant[..., None] == np.arange(2))
    obs = (rect * w[..., None]).sum(2) / np.maximum(w.sum(2, keepdims=True), 1e-9)
    strength = conf.max(2) * np.where(close, 0.65 + 0.35 * consistency, 0.46)
    return obs, strength


def solve(p, ob, conf, other):
    # Global two-label optimization across missed frames. Compare both assignments
    # even at a frame with only one detection. Robust costs limit outlier influence.
    x = p["xyz"][:, :, PALM]
    v = p["valid"]
    t = p["frame_ids"].astype(float) / p["fps"]
    frames = np.flatnonzero(v.any(1))
    swap = np.zeros(len(v), bool)
    if not len(frames):
        return swap
    box = p["surface_box"]
    energy = np.zeros((len(v), 2))
    for state, order in enumerate(([0, 1], [1, 0])):
        delta = overlap(box[:, order], ob)
        vis = v[:, order]
        energy[:, state] = (-2.5 * conf * delta * vis).sum(1) + state * (
            0.85 + 0.5 * (p["score"] * v).sum(1)
        )
        for candidate in other:
            o = candidate["xyz"][:, :, PALM]
            diff = np.median(np.linalg.norm(o - x[:, order], axis=-1), axis=2)
            evidence = (
                candidate["valid"] * candidate["score"] / (1 + (diff / 0.075) ** 2)
            )
            energy[:, state] -= (evidence * vis).sum(1)
    a, b = frames[:-1], frames[1:]
    dt = t[b] - t[a]
    transitions = np.zeros((len(a), 2))
    for flip, order in enumerate(([0, 1], [1, 0])):
        # Use wrist and palm orientation as well as a translation cost.
        common = v[a] & v[b][:, order]
        y = x[b][:, order]
        z = x[a]
        d = np.median(np.linalg.norm(y - z, axis=-1), axis=-1)
        orient = np.linalg.norm(
            (y[:, :, 2] - y[:, :, 0]) - (z[:, :, 2] - z[:, :, 0]), axis=-1
        )
        cost = np.log1p((d / (0.014 + dt[:, None] * 1.1)) ** 2) + 0.75 * np.log1p(
            (orient / (0.02 + dt[:, None] * 0.48)) ** 2
        )
        transitions[:, flip] = np.where(
            dt > 0.32,
            0,
            (np.minimum(5, cost) * common + 1.65 * (v[a] ^ v[b][:, order])).sum(1)
            + 0.9 * flip,
        )
    acc = energy[frames[0]].copy()
    trace = np.zeros((len(frames), 2), int)
    for j, (stay, flip) in enumerate(transitions, 1):
        tmp = acc[:, None] + np.array([[stay, flip], [flip, stay]])
        acc = energy[frames[j]] + tmp.min(0)
        trace[j] = tmp.argmin(0)
    state = acc.argmin()
    for j in range(len(frames) - 1, -1, -1):
        swap[frames[j]] = state
        state = trace[j, state]
    return swap


def bridge(p, ob, conf, other):
    """Fill only short, bounded gaps with support in the original frames."""
    t = p["frame_ids"].astype(float) / p["fps"]
    x = p["xyz"]
    v = p["valid"]
    added = np.zeros_like(v)
    for s in (0, 1):
        idx = np.flatnonzero(v[:, s])
        for a, b in zip(idx[:-1], idx[1:]):
            duration = t[b] - t[a]
            if b == a + 1 or duration > 0.35:
                continue
            if min(p["score"][a, s], p["score"][b, s]) < 0.25:
                continue
            u = x[a, s]
            w = x[b, s]
            if np.linalg.norm(u[0] - w[0]) > 0.035 + 1.2 * duration:
                continue
            axis = u[9] - u[0]
            axis2 = w[9] - w[0]
            if axis @ axis2 < 0.2 * np.linalg.norm(axis) * np.linalg.norm(axis2):
                continue
            for i in range(a + 1, b):
                f = (t[i] - t[a]) / duration
                pred = (1 - f) * u + f * w
                uv = project(pred, p["K"])
                bb = boxes(uv, 0.12)
                span = max(np.ptp(uv, axis=0).max(), 1)
                localized = conf[i, s] > 0.4 and overlap(bb, ob[i, s]) > 0.38
                support = []
                for candidate in other:
                    if candidate["valid"][i, s] and candidate["score"][i, s] > 0.55:
                        cand = candidate["xyz"][i, s]
                        gap = np.median(
                            np.linalg.norm(project(cand, p["K"]) - uv, axis=1)
                        )
                        if gap < 0.27 * span and abs(pred[0, 2] - cand[0, 2]) < 0.15:
                            support.append(cand)
                if not (localized or len(support) >= 2):
                    continue
                if support:
                    pred = 0.62 * pred + 0.38 * np.mean(support, axis=0)
                if v[i, 1 - s] and np.linalg.norm(pred[0] - x[i, 1 - s, 0]) < 0.04:
                    continue
                x[i, s] = pred
                p["score"][i, s] = (
                    0.6
                    * min(p["score"][a, s], p["score"][b, s])
                    * np.exp(-2 * duration)
                )
                added[i, s] = True
    p["valid"] |= added
    p["recovered"] |= added
    return added


def visible_surface(p):
    """Approximate depth ordering with samples on bone and palm segments."""
    x = p["xyz"]
    v = p["valid"]
    full = surface_bounds(x, p["K"], v)
    out = full.copy()
    fraction = np.ones(v.shape)
    pairs = np.flatnonzero(v.all(1) & (overlap(full[:, 0], full[:, 1]) > 0.03))
    # Add palm crossbars to the anatomical bone tree.
    ends = np.r_[1:21, 9, 13, 17, 9, 13, 17]
    start = np.r_[[0 if i % 4 == 1 else i - 1 for i in range(1, 21)], 5, 9, 13, 0, 0, 0]
    widths = np.r_[
        0.19, [0.16, 0.14, 0.12, 0.10], np.tile([0.155, 0.115, 0.1, 0.092], 4)
    ]
    weights = np.linspace(0, 1, 4, endpoint=False)[:, None]
    for i in pairs:
        pts = x[i][:, start, None] * weights + x[i][:, ends, None] * (1 - weights)
        pts = np.concatenate([pts.reshape(2, -1, 3), x[i, :, :1]], 1)
        uv = project(pts, p["K"])
        r = np.r_[
            (
                widths[start, None] * weights.T + widths[ends, None] * (1 - weights.T)
            ).ravel(),
            widths[0],
        ]
        radius = (
            r
            * np.clip(np.linalg.norm(x[i, :, 9] - x[i, :, 0], axis=1), 0.055, 0.125)[
                :, None
            ]
        )
        px = radius * np.mean(np.diag(p["K"])[:2]) / np.maximum(0.05, pts[..., 2])
        delta = uv[0, :, None] - uv[1, None]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        dz = pts[0, :, 2, None] - pts[1, None, :, 2]
        for s, (d, z) in enumerate(((d2, dz), (d2.T, -dz.T))):
            hidden = (
                (d < (px[1 - s, None] + 0.25 * px[s, :, None]) ** 2) & (z > 0.012)
            ).any(1)
            fraction[i, s] = 1 - hidden.mean()
            if hidden.mean() < 0.08 or (~hidden).sum() < 8:
                continue
            hi = (uv[s] + px[s, :, None])[~hidden].max(0)
            lo = (uv[s] - px[s, :, None])[~hidden].min(0)
            pad = 0.055 * (hi - lo)
            extent = np.r_[lo - pad, hi + pad]
            # Retain part of the amodal span under uncertain ordering.
            out[i, s] += 0.64 * (extent - full[i, s])
    return out, fraction


def match_extents(p, det, physical):
    # The class predicted by RT-DETR may disagree between mirror orientations.
    # Assign unique physical boxes using the two tracked hand surfaces.
    rows = det["observations"]
    ob = np.zeros_like(physical)
    conf = np.zeros(p["valid"].shape)
    for i in np.flatnonzero(p["valid"].any(1)):
        for view in rows[i]:
            keep = []
            for d in view:
                if d[4] <= 0:
                    continue
                if not any(overlap(d[:4], other[:4]) > 0.86 for other in keep):
                    keep.append(d)
            if not keep:
                continue
            candidates = np.stack(keep)
            iou = overlap(physical[i, :, None], candidates[None, :, :4])
            affinity = (
                iou * (0.5 + 0.5 * candidates[None, :, 4]) * p["valid"][i, :, None]
            )
            rr, cc = linear_sum_assignment(-affinity)
            for s, j in zip(rr, cc):
                if iou[s, j] < 0.3 or not p["valid"][i, s]:
                    continue
                w = candidates[j, 4] * np.minimum(1.0, iou[s, j] / 0.55)
                ob[i, s] += w * candidates[j, :4]
                conf[i, s] += w
    return ob / np.maximum(conf[..., None], 1e-9), np.minimum(1.0, conf / 1.6)


def observed_extent(p, det):
    physical, vis = visible_surface(p)
    ob, conf = match_extents(p, det, physical)
    p["visibility"] = vis
    # Discount ambiguous detections without crossing the existing operating threshold.
    p["score"] = np.minimum(
        p["score"], np.maximum(0.05, p["score"] * (0.4 + 0.6 * vis))
    )
    # Match image observations to the surface projection one-to-one.
    # Do not transfer evidence between sides, even at the instant of contact.
    v = p["valid"]
    affinity = overlap(physical, ob)
    competitor = overlap(physical[:, ::-1], ob) * v[:, ::-1]
    support = np.clip((affinity - 0.28) / 0.30, 0, 1) * np.clip(
        (affinity - competitor + 0.22) / 0.22, 0, 1
    )
    mixed = np.clip((overlap(physical[:, 0], physical[:, 1]) - 0.03) * 3, 0, 1)
    gain = np.minimum(0.88, conf * 1.1) * support * (0.48 + 0.52 * mixed[:, None]) * v
    # Prevent duplicate detections from collapsing both hands into a single extent.
    same = overlap(ob[:, 0], ob[:, 1])
    gain *= np.clip((0.9 - same[:, None]) / 0.32, 0, 1)
    delta = ob - physical
    # Smooth the measurement *residual* across time, preserving fast hand motion.
    dt = np.diff(p["frame_ids"].astype(float)) / p["fps"]
    link = (dt < 0.095)[:, None] & v[:-1] & v[1:]
    link &= overlap(physical[:-1], physical[1:]) > 0.35
    total = gain.copy()
    off = gain[..., None] * delta
    for a, b in [(slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))]:
        w = 0.45 * link * gain[b]
        total[a] += w
        off[a] += w[..., None] * delta[b]
    smoothed = off / np.maximum(total[..., None], 1.0e-8)
    result = physical + gain[..., None] * smoothed
    # Avoid a pathological crossing of box corners after a scale jump.
    good = (result[..., 2:] > result[..., :2]).all(-1)
    return np.where(good[..., None], result, physical), gain


def track(base, det, other):
    check_pair(base, det)
    for p in other:
        check_pair(base, p)
    p = {k: np.array(a, copy=True) for k, a in base.items()}
    ob, conf = anchors(det)
    swap = solve(p, ob, conf, other)
    for key in [
        "xyz",
        "valid",
        "score",
        "recovered",
        "added",
        "backward_used",
        "depth_multiplier",
        "fused",
    ]:
        if key in p:
            p[key][swap] = p[key][swap, ::-1]
    p["reassociated"] = swap
    p["bridged"] = bridge(p, ob, conf, other)
    p["xy"] = project(p["xyz"], p["K"])
    p["box"] = boxes(p["xy"], 0)
    p["surface_box"], p["box_update"] = observed_extent(p, det)
    return p
