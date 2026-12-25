"""Small camera-conditioned residual model on frozen video hand features.

Train on whole clips with a robust multi-output loss. Separate translation from
articulation, share coefficients across mirrored hands, and fade to the frozen
prediction when the calibration is far outside the training distribution.
"""

from pathlib import Path

import numpy as np

from fallback import merge

MIRROR = np.array([[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
PALM = [0, 5, 9, 13, 17]


def camera(k, size):
    return np.log([k[0, 0] / size[0], k[1, 1] / size[1]])


def basis(cam, centers):
    # Gaussian basis on normalized focal length. Invariant to calibrated resize.
    return np.exp(-0.5 * ((centers - cam) ** 2).sum(1) / 0.09**2)


def features(x, v, ids, fps):
    x = x * MIRROR[:, None, :]
    c = x[:, :, 2:].mean(2)
    rel = x - c[:, :, None]
    palm = x[:, :, PALM]
    vel = np.zeros_like(c)
    dt = np.diff(ids.astype(float)) / fps
    ok = v[1:] & v[:-1] & (dt[:, None] < 0.1)
    diff = np.where(ok[:, :, None], np.diff(c, axis=0) / dt[:, None, None], 0)
    vel[1:] += diff
    vel[:-1] += diff
    vel /= np.maximum(
        1,
        np.pad(ok.astype(float), ((1, 0), (0, 0)))
        + np.pad(ok.astype(float), ((0, 1), (0, 0))),
    )[:, :, None]
    palm_length = np.linalg.norm(palm[:, :, 1:] - palm[:, :, :1], axis=-1).mean(
        2, keepdims=True
    )
    scale = np.clip((palm_length - 0.085) / 0.01, -2.5, 2.5)
    # Small basis to keep depth extrapolation bounded with few training subjects.
    a = np.concatenate(
        (
            np.ones_like(scale) * 5,
            (c - [0.1, 0.08, 0.4]) / 0.2,
            scale * 0.35,
            np.clip(vel, -2.0, 2.0) * 1.5,
            (palm - c[:, :, None]).reshape(*v.shape, -1) / 0.12,
        ),
        axis=2,
    )
    b = np.concatenate(
        (np.ones_like(scale) * 3, rel.reshape(*v.shape, -1) / 0.055), axis=2
    )
    return np.clip(a, -5, 5), np.clip(b, -5, 5)


def encode(x, phi):
    return (x[..., None, :] * phi[:, None]).reshape(*x.shape[:-1], -1)


def robust_fit(x, y, penalty, threshold):
    w = np.ones(len(x))
    for _ in range(7):
        rhs = x.T * w
        coef = np.linalg.solve(rhs @ x + np.eye(x.shape[1]) * penalty, rhs @ y)
        dist = np.linalg.norm((y - x @ coef).reshape(len(x), -1, 3), axis=-1).mean(1)
        w = 1 / np.sqrt(1 + (dist / threshold) ** 2)
    return coef


def examples(f):
    with np.load(f) as p, np.load(f.with_suffix(".ref.npz")) as r:
        if (
            not np.array_equal(p["frame_ids"], r["frame_ids"])
            or p["video_sha256"] != r["video_sha256"]
        ):
            raise ValueError("inconsistent training inputs")
        x, v, k = p["xyz"].astype(float), p["valid"], p["K"]
        g = r["gt"]
        if g.shape != x.shape:
            raise ValueError("3D training references required")
        ok = v & r["mask"] & np.isfinite(g).all((2, 3)) & (g[..., 2] > 0).all(2)
        delta = (g - x) * MIRROR[:, None, :]
        pos = delta[:, :, 2:].mean(2)
        ok &= np.linalg.norm(pos, axis=-1) < 0.25
        a, b = features(x, v, p["frame_ids"], p["fps"])
        shape = delta - pos[:, :, None]
        return camera(k, p["size"]), a[ok], b[ok], pos[ok], shape[ok].reshape(-1, 63)


def fit(records):
    records = [row for row in records if len(row[1])]
    if not records:
        raise ValueError("no valid training observations")
    centers = []
    for cam, *_ in records:
        if not centers or max(basis(cam, np.array(centers))) < 0.85:
            centers.append(cam)
    centers = np.stack(centers)
    a, b, trans, shape = map(
        np.concatenate,
        zip(
            *[
                (encode(x, basis(c, centers)), encode(y, basis(c, centers)), t, s)
                for c, x, y, t, s in records
            ]
        ),
    )
    return {
        "centers": centers,
        "translation": robust_fit(a, trans, 110, 0.022),
        "articulation": robust_fit(b, shape, 320, 0.012),
    }


def calibrated_fit(records):
    """Leave whole training clips out to estimate shrinkage for each residual head."""
    weights = fit(records)
    centers = weights["centers"]
    gains = np.linspace(0.0, 1.0, 11)
    risk = np.zeros((len(centers), 2, len(gains)))
    for i, (cam, x, y, t, s) in enumerate(records):
        if not len(x):
            continue
        held = fit(records[:i] + records[i + 1 :])
        phi = basis(cam, held["centers"])
        for j, (key, features_, target) in enumerate(
            [("translation", x, t), ("articulation", y, s)]
        ):
            pred = encode(features_, phi) @ held[key]
            err = target[None] - gains[:, None, None] * pred[None]
            loss = np.linalg.norm(err.reshape(len(gains), len(x), -1, 3), axis=-1).mean(
                (1, 2)
            )
            risk[:, j] += basis(cam, centers)[:, None] * loss
    shrink = gains[risk.argmin(2)]
    for j, key in enumerate(["translation", "articulation"]):
        weights[key].reshape(len(centers), -1, weights[key].shape[1])[:] *= shrink[
            :, j, None, None
        ]
    weights["shrinkage"] = shrink
    return weights


def refine(p, weights):
    k, ids, fps = p["K"], p["frame_ids"], float(p["fps"])
    # Retain detector scores and support. The separate recovery experiment
    # is evaluated by replay.py and is deliberately not deployed.
    x, v, score, filled = merge(p)
    phi = basis(camera(k, p["size"]), weights["centers"])
    a, b = features(x, v, ids, fps)
    translation = encode(a, phi) @ weights["translation"]
    shape = (encode(b, phi) @ weights["articulation"]).reshape(x.shape)
    delta = (translation[:, :, None] + shape) * MIRROR[:, None, :]
    q = x + delta
    safe = (q[..., 2] > 0.025).all(-1) & (np.linalg.norm(translation, axis=-1) < 0.18)
    corrected = np.where((safe & ~filled)[..., None, None], q, x)
    # Symmetric smoothing only on slow, continuous tracks. Do not bridge missing frames.
    if len(ids) > 2:
        t = ids.astype(float) / fps
        dt = np.diff(t)
        run = v[2:] & v[1:-1] & v[:-2] & (np.maximum(dt[:-1], dt[1:])[:, None] < 0.085)
        w = (dt[:-1] / (dt[:-1] + dt[1:]))[:, None, None, None]
        avg = (1 - w) * corrected[:-2] + w * corrected[2:]
        change = avg - corrected[1:-1]
        gain = (
            0.38 * run[..., None] / (1 + (np.linalg.norm(change, axis=-1) / 0.003) ** 2)
        )
        corrected[1:-1] += gain[..., None] * change
    return dict(
        xyz=np.where(v[..., None, None], corrected, 0.0),
        valid=v,
        score=score,
        recovered=filled,
        **{key: p[key] for key in ("frame_ids", "K", "size", "fps")},
    )


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    opt = ap.parse_args()
    files = sorted(
        f
        for f in (opt.root / "train").glob("*/*.npz")
        if not f.name.endswith(".ref.npz")
    )
    if not files:
        raise SystemExit("no training clips")
    records = [examples(f) for f in files]
    if sum(len(r[1]) > 0 for r in records) < 2:
        raise SystemExit("Need at least two clips with matched training observations")
    weights = calibrated_fit(records)
    manifest = {
        str(f.relative_to(opt.root)): {
            "n": len(r[1]),
            "sha256": str(np.load(f)["video_sha256"]),
        }
        for f, r in zip(files, records)
    }
    np.savez(opt.output, **weights, manifest=json.dumps(manifest))
    print(
        len(files),
        "clips",
        sum(len(r[1]) for r in records),
        "hands",
        sum(x.size for x in weights.values()),
        "parameters and basis values",
    )
