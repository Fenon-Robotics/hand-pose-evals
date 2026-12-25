"""Offline hand association and pose fusion. Inference uses only camera and predictions."""

import numpy as np
from blend import check_pair
from fusion import predict as original, support, regularize
from model import basis, camera
from reverse_pass import is_wide
from tracks import project, boxes, PALM


def swap_mask(p, other):
    """Two-state Viterbi path for left/right association on contiguous dual tracks.
    Reassignment must save more motion than its anatomical and transition costs.
    """
    x = p["xyz"][:, :, PALM]
    t = p["frame_ids"].astype(float) / p["fps"]
    n = len(x)
    mask = np.zeros(n, bool)
    paired = np.flatnonzero(p["valid"].all(1))
    if len(paired) < 3:
        return mask
    palm = x.mean(2)
    ext = other["xyz"][:, :, PALM].mean(2)
    ext_ok = other["valid"].all(1)
    cost = np.linalg.norm(palm - ext, axis=2).sum(1)
    alt = np.linalg.norm(palm[:, ::-1] - ext, axis=2).sum(1)
    # An independent observation can reduce the cost of a swap but cannot
    # cause an unsupported identity change by itself.
    penalty = np.where(ext_ok, np.clip(1.4 + (alt - cost) / 0.06, 0.3, 3.0), 1.4)
    start = np.flatnonzero((np.diff(paired) > 1) | (np.diff(t[paired]) > 0.10)) + 1
    for run in np.split(paired, start):
        if len(run) < 3:
            continue
        q = x[run]
        sigma = 0.018 + 0.7 * np.diff(t[run])

        def step(delta):
            d = np.median(np.linalg.norm(delta, axis=-1), axis=-1)
            return np.log1p((d / sigma[:, None]) ** 2).sum(1)

        stay = step(q[1:] - q[:-1])
        switch = step(q[1:, ::-1] - q[:-1]) + 1.1
        trace = np.zeros((len(run), 2), np.int8)
        acc = np.array([0.0, 3.0])
        for i, j in enumerate(run[1:], 1):
            a, b = stay[i - 1], switch[i - 1]
            edge = acc[:, None] + np.array([[a, b], [b, a]])
            trace[i] = edge.argmin(0)
            acc = edge.min(0)
            acc[1] += penalty[j]
        state = int(acc[1] + 2 < acc[0])
        for i in range(len(run) - 1, -1, -1):
            mask[run[i]] = state
            state = trace[i, state]
    return mask


def associate(p, other):
    sel = swap_mask(p, other)
    result = dict(p)
    for key in ("xyz", "valid", "score", "recovered"):
        result[key] = p[key].copy()
        result[key][sel] = p[key][sel, ::-1]
    return result, sel


def links(p):
    x = p["xyz"][:, :, 0]
    dt = np.diff(p["frame_ids"].astype(float)) / float(p["fps"])
    good = (
        p["valid"][:-1]
        & p["valid"][1:]
        & (dt[:, None] < 0.10)
        & (np.linalg.norm(np.diff(x, axis=0), axis=-1) < (0.036 + 2.5 * dt[:, None]))
    )
    return np.pad(good, ((1, 0), (0, 0))) | np.pad(good, ((0, 1), (0, 0)))


def consensus(a, b, c, d):
    """Average agreeing tracks. Reverse-only claims require independent support."""
    check_pair(a, d)
    f, sw1 = associate(a, d)
    r, sw2 = associate(d, a)
    union = support(f, r) & ~f["recovered"]
    w = np.clip(r["score"], 0.05, 1) / (
        np.clip(f["score"], 0.05, 1) + np.clip(r["score"], 0.05, 1)
    )
    agree = support(r, c) | support(r, b)
    accept = ~f["valid"] & r["valid"] & (r["score"] > 0.55) & links(r) & agree
    dist = np.linalg.norm(f["xyz"][:, ::-1, 0] - r["xyz"][:, :, 0], axis=2)
    accept &= ~f["valid"][:, ::-1] | (dist > 0.055)
    mixed = f["xyz"] + (r["xyz"] - f["xyz"]) * w[..., None, None]
    f["xyz"] = np.where(union[..., None, None], mixed, f["xyz"])
    f["xyz"][accept] = r["xyz"][accept]
    f["valid"] |= accept
    f["score"] = np.where(
        union, np.sqrt(np.clip(f["score"] * r["score"], 0, 1)), f["score"]
    )
    f["score"][accept] = r["score"][accept] * 0.7
    # Preserve uncertain detections in the ranking. Suppress isolated unsupported
    # fragments only when the reverse pass also reports absence.
    lone = f["valid"] & ~r["valid"] & ~support(f, c) & ~support(f, b)
    bad = lone & ~links(f) & (f["score"] < 0.5)
    f["valid"][bad] = False
    f["xyz"][bad] = 0
    f["score"][bad] = 0
    f["score"][lone] *= 0.72
    f["recovered"] &= f["valid"]
    return f, dict(
        backward_used=union, added=accept, switched=sw1, reverse_switched=sw2
    )


def surface_bounds(x, k, valid):
    """Enclose projected finger and palm volumes, plus a transverse wrist segment."""
    palm = np.linalg.norm(x[:, :, 9] - x[:, :, 0], axis=-1)
    unit = np.clip(palm, 0.055, 0.125)
    # Each landmark contributes a disk proportionate to estimated hand scale.
    widths = np.array(
        [0.16] + [0.16, 0.135, 0.12, 0.10] + [0.155, 0.115, 0.10, 0.09] * 4
    )
    wrist = x[:, :, 0]
    across = x[:, :, 5] - x[:, :, 17]
    across = across / np.maximum(np.linalg.norm(across, axis=-1, keepdims=True), 1e-6)
    extent = across * unit[..., None] * 0.245
    pts = np.concatenate(
        [x, (wrist - extent)[:, :, None], (wrist + extent)[:, :, None]], axis=2
    )
    center = project(pts, k)
    radius = unit[..., None] * np.r_[widths, 0.105, 0.105]
    pad = (radius / np.maximum(pts[..., 2], 0.05))[..., None] * np.diag(k)[:2]
    lo = (center - pad).min(2)
    hi = (center + pad).max(2)
    margin = 0.035 * (hi - lo)
    bounds = np.concatenate([lo - margin, hi + margin], axis=2)
    return np.where(valid[..., None], bounds, 0)


def rank(p):
    # Suppress implausible box rankings for truncated and unstable hands, even
    # when a detector's presence score saturates at one.
    xy = p["xy"]
    v = p["valid"]
    center = xy[:, :, PALM].mean(2)
    size = np.maximum(np.ptp(xy, axis=2).max(-1), 1)
    fraction = ((xy >= 0) & (xy < np.asarray(p["size"]))).all(-1).mean(2)
    dm = np.zeros_like(size)
    dt = np.diff(p["frame_ids"].astype(float)) / float(p["fps"])
    tri = v[2:] & v[:-2] & v[1:-1] & (dt[:-1, None] < 0.1) & (dt[1:, None] < 0.1)
    mid = (center[2:] * dt[:-1, None, None] + center[:-2] * dt[1:, None, None]) / (
        dt[:-1] + dt[1:]
    )[:, None, None]
    dm[1:-1] = np.where(
        tri, np.linalg.norm(mid - center[1:-1], axis=-1) / size[1:-1], 0
    )
    return np.clip(
        p["score"] * (0.65 + 0.35 * fraction) * (0.7 + 0.3 / (1 + (dm / 0.13) ** 2)),
        0,
        1,
    )


def track(a, b, c, reverse, weights, scale, rig):
    from rig_refine import correct

    if is_wide(a, weights["centers"]):
        if reverse is None:
            raise ValueError("wide lens needs reverse pass")
        f, details = consensus(a, b, c, reverse)
        p = original(f, b, c, weights, scale)
        p.update(details)
        p["recovered"] |= p["added"]
        # Outside the trained optics, keep depth from the video model but
        # use local detector evidence for image-plane placement.
        phi = basis(camera(a["K"], a["size"]), weights["centers"])
        amount = 1 - min(1.0, float(phi.sum()))
        if amount > 1.0e-5:
            uv = p["xy"]
            head = c["head_xy"]
            span = np.maximum(1, np.ptp(uv, axis=2).max(-1))
            residual = head - uv
            fraction = np.median(np.linalg.norm(residual, axis=3), axis=2) / span
            ok = support(p, c) & (fraction < 0.24) & (c["score"] > 0.5)
            delta = residual / np.diag(p["K"])[:2] * p["xyz"][..., 2:]
            gain = amount * 0.8 * ok * np.minimum(1, c["score"] / 0.85)
            p["xyz"][..., :2] += np.clip(delta, -0.04, 0.04) * gain[..., None, None]
            p["xyz"] = regularize(p["xyz"], p["valid"], p["frame_ids"], float(p["fps"]))
    else:
        p = original(a, b, c, weights, scale)
        p["xyz"] = correct(p, rig)
        # The head estimates subpixel keypoints separately from the metric mesh.
        # Give it only modest influence where a per-rig correction is active.
        d = c["head_xy"] - project(c["xyz"], p["K"])
        gain = 0.25 if p["metric_scale"] != 1 else 0.20
        shift = np.clip(d / np.diag(p["K"])[:2] * p["xyz"][..., 2:], -0.018, 0.018)
        p["xyz"][..., :2] += gain * shift * c["valid"][..., None, None]
        p["xyz"] = regularize(p["xyz"], p["valid"], p["frame_ids"], float(p["fps"]))
        p.update(
            backward_used=np.zeros_like(p["valid"]),
            added=np.zeros_like(p["valid"]),
            switched=np.zeros(len(p["valid"]), bool),
            reverse_switched=np.zeros(len(p["valid"]), bool),
        )
    p["xy"] = project(p["xyz"], p["K"])
    p["box"] = boxes(p["xy"], 0)
    p["surface_box"] = surface_bounds(p["xyz"], p["K"], p["valid"])
    p["score"] = rank(p)
    return p


def from_predictions(a, b, raw, rev):
    from model import refine

    def calibrated(p, weight):
        with np.load(weight) as w:
            return dict(**refine(p, w), video_sha256=p["video_sha256"])

    c = calibrated(raw, "fah_residual.npz")
    c["head_xy"] = raw["head_xy"]
    reverse = calibrated(rev, "residual.npz") if rev is not None else None
    with np.load("fusion.npz") as weights, np.load(
        "external_scale.npz"
    ) as scale, np.load("rig_refine.npz") as rig:
        return track(a, b, c, reverse, weights, scale, rig)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    for label in ("vidi", "ego", "fah", "reverse", "output"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    with np.load(args.vidi) as a, np.load(args.ego) as b, np.load(args.fah) as c:
        rev = None
        if args.reverse.exists():
            with np.load(args.reverse) as raw:
                rev = dict(raw)
        out = from_predictions(a, b, c, rev)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **out)
    print(
        f"{out['valid'].sum()} hands, {out['backward_used'].sum()} bidirectional, {out['added'].sum()} additional detections"
    )
