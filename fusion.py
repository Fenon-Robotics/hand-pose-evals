"""Offline three-model fusion. No dataset name, labels or reference boxes at inference."""

import argparse
from pathlib import Path

import numpy as np

from blend import check_pair
from model import basis, camera
from tracks import project, boxes


def split_pose(x):
    # The scored joints determine the translation pivot, preserving articulation.
    c = x[:, :, 2:].mean(2)
    unit = c / np.maximum(c[..., 2:], 1e-6)
    return c[..., 2:], unit[..., :2], x - c[:, :, None]


def support(a, b):
    """Projected wrist, robust joint distance and depth consistency."""
    xy = project(a["xyz"], a["K"])
    other = project(b["xyz"], a["K"])
    length = np.maximum(1, np.ptp(xy, axis=2).max(-1))
    residual = np.linalg.norm(other - xy, axis=-1) / length[..., None]
    dz = np.abs(b["xyz"][:, :, 0, 2] - a["xyz"][:, :, 0, 2])
    ok = a["valid"] & b["valid"] & (residual[..., 0] < 0.55)
    ok &= (np.median(residual, axis=-1) < 0.45) & (dz < 0.18)
    return ok


def features(a, b, c):
    # Weight proposals only when the images support the same anatomical hand.
    proposals = [split_pose(p["xyz"]) for p in (a, b, c)]
    reliability = [np.ones(a["valid"].shape)]
    for p in (b, c):
        q = np.clip(p["score"].astype(float), 0, 1)
        reliability.append(support(a, p) * np.clip(q / 0.65, 0, 1))

    def gather(i):
        return np.stack([p[i] for p in proposals], axis=2)

    return [gather(i) for i in range(3)], np.stack(reliability, axis=2)


def combine(values, weight, confidence):
    w = confidence * weight
    den = w.sum(-1, keepdims=True)
    # Missing branches redistribute their weight among the remaining proposals.
    w = w / np.maximum(den, 1e-8)
    w[..., 0] += den[..., 0] < 1e-8
    return np.einsum("tsh,tsh...->ts...", w, values)


def regularize(x, valid, ids, fps):
    """Robust acceleration penalty on continuous tracks, without temporal lag."""
    from scipy.linalg import solve_banded

    out = x.astype(float).copy()
    dt = np.diff(ids.astype(float)) / fps
    for side in range(2):
        indices = np.flatnonzero(valid[:, side])
        if len(indices) < 3:
            continue
        steps = np.diff(indices)
        jumps = np.linalg.norm(np.diff(x[indices, side, 0], axis=0), axis=-1)
        cut = (steps != 1) | (dt[indices[:-1]] > 0.09) | (jumps > 0.16)
        for span in np.split(indices, np.nonzero(cut)[0] + 1):
            n = len(span)
            if n < 3:
                continue
            raw = x[span, side].astype(float)
            t = ids[span].astype(float) / fps
            # Row coefficients of a nonuniform second-difference operator.
            d = np.diff(t)
            u = 2 * d[1:] / (d[1:] + d[:-1])
            v = 2 - u
            acc = (
                u[:, None, None] * raw[:-2] - 2 * raw[1:-1] + v[:, None, None] * raw[2:]
            )
            speed = np.median(np.linalg.norm(acc, axis=2), axis=1)
            scale = np.clip((d[:-1] + d[1:]) * 15, 0.5, 2.5)
            penalty = 0.95 / (1 + (speed / (0.018 * scale)) ** 2) / scale**2
            # Solve (I+D^T W D)q=x as a pentadiagonal system.
            bands = np.zeros((5, n))
            bands[2] = 1
            bands[2, :-2] += penalty * u * u
            bands[2, 1:-1] += 4 * penalty
            bands[2, 2:] += penalty * v * v
            bands[1, 1:-1] -= 2 * penalty * u
            bands[1, 2:] -= 2 * penalty * v
            bands[3, :-1] = bands[1, 1:]
            bands[0, 2:] = bands[4, :-2] = penalty * u * v
            z = solve_banded((2, 2), bands, raw.reshape(n, -1)).reshape(raw.shape)
            out[span, side] = np.where(
                (z[..., 2] > 0.025).all(1)[:, None, None], z, raw
            )
    return out


def external(a, b, c):
    """FAH owns narrow-field tracks. Use a second detector for short gaps."""
    x = c["xyz"].copy()
    v = c["valid"].copy()
    score = c["score"].copy()
    recovered = np.zeros_like(v)
    # Independent spatial support or a nearby FAH track is required to fill a slot.
    agree = support(a, b)
    for side in range(2):
        anchors = np.flatnonzero(v[:, side])
        for i in np.flatnonzero(~v[:, side] & b["valid"][:, side]):
            if b["score"][i, side] < 0.65:
                continue
            prop = b["xyz"][i, side]
            center = prop[0]
            if v[i, 1 - side] and np.linalg.norm(x[i, 1 - side, 0] - center) < 0.07:
                continue
            nearby = anchors[
                np.abs(a["frame_ids"][anchors].astype(float) - float(a["frame_ids"][i]))
                <= 0.12 * float(a["fps"])
            ]
            supported = (
                len(nearby)
                and np.min(np.linalg.norm(x[nearby, side, 0] - center, axis=1)) < 0.12
            )
            if not (supported or agree[i, side]):
                continue
            x[i, side] = prop
            score[i, side] = b["score"][i, side] * 0.5
            recovered[i, side] = v[i, side] = True
    return x, v, score, recovered


def camera_scale(k, size, calibration):
    """Only transfer the scale prior inside the calibrated focal range."""
    if calibration is None:
        return 1.0
    if not np.all(
        np.abs(camera(k, size) - calibration["center"]) <= calibration["radius"]
    ):
        return 1.0
    factor = float(calibration["factor"])
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("invalid metric scale")
    return factor


def predict(a, b, c, weights, calibration=None):
    check_pair(a, b)
    check_pair(a, c)
    for p in (a, b, c):
        if (
            p["xyz"].shape != (len(a["frame_ids"]), 2, 21, 3)
            or not np.isfinite(p["xyz"]).all()
        ):
            raise ValueError("invalid pose array")
    k = a["K"]
    phi = basis(camera(k, a["size"]), weights["centers"])
    fov = 2 * np.arctan(a["size"][0] / (2 * k[0, 0]))
    # Exploratory fallback for lenses outside calibration support.
    narrow = fov < np.deg2rad(75) and phi.max() < 0.05
    if narrow:
        x, v, score, recovered = external(a, b, c)
        fused = np.zeros_like(v)
    else:
        gates = weights["gains"]
        conf = phi / max(phi.sum(), 1.0)
        weights_here = np.einsum("c,cgh->gh", conf, gates)
        weights_here[:, 0] += max(0, 1 - phi.sum())
        values, supports = features(a, b, c)
        depth, ray, shape = [
            combine(value, gain, supports) for value, gain in zip(values, weights_here)
        ]
        origin = np.concatenate((depth * ray, depth), axis=-1)
        q = origin[:, :, None] + shape
        v = a["valid"].copy()
        score = a["score"].copy()
        recovered = a["recovered"].copy()
        fused = (supports[..., 1:] * weights_here[:, 1:].max(0)).sum(-1) > 1e-6
        fused &= v & ~recovered & (q[..., 2] > 0.025).all(-1)
        x = np.where(fused[..., None, None], q, a["xyz"])
    x = regularize(x, v, a["frame_ids"], float(a["fps"]))
    scale = camera_scale(k, a["size"], calibration) if narrow else 1.0
    x = np.where(v[..., None, None], x * scale, 0)
    xy = project(x, k)
    return dict(
        xyz=x,
        xy=xy,
        box=boxes(xy, 0),
        valid=v,
        score=score,
        recovered=recovered,
        fused=fused,
        narrow=np.asarray(narrow),
        metric_scale=np.asarray(scale),
        **{key: a[key] for key in ("video_sha256", "fps", "size", "frame_ids", "K")},
    )


if __name__ == "__main__":
    from model import refine

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vidi", "ego", "fah", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scale", type=Path)
    args = parser.parse_args()
    calibration = dict(np.load(args.scale)) if args.scale else None
    with np.load(args.vidi) as a, np.load(args.ego) as b, np.load(
        args.fah
    ) as raw, np.load("fah_residual.npz") as head, np.load("fusion.npz") as weights:
        c = dict(**refine(raw, head), video_sha256=raw["video_sha256"])
        out = predict(a, b, c, weights, calibration)
    with args.output.open("xb") as dest:
        np.savez_compressed(dest, **out)
    print(f"Saved {out['valid'].sum()} hands from {len(out['frame_ids'])} frames.")
