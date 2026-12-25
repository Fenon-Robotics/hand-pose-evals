"""Cross-fit conservative camera-specific mixing of two calibrated poses."""

import argparse
import json
from pathlib import Path

import numpy as np

from model import basis, calibrated_fit, camera, examples, refine
from tracks import boxes, project

PILOTS = (Path("runs/pilot"), Path("runs/nv_pilot"))
CHECKPOINTS = (Path("residual.npz"), Path("nv_residual.npz"))


def check_pair(a, b):
    for key in ("frame_ids", "size", "fps", "K", "video_sha256"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"unpaired {key}")


def offsets(a, b):
    # ViDiHand2 owns tracking. Veto disagreements in both image and depth.
    x, y = a["xyz"], b["xyz"]
    u, v = project(x, a["K"]), project(y, a["K"])
    span = np.ptp(u, axis=2).max(-1)
    agree = np.linalg.norm(u[:, :, 0] - v[:, :, 0], axis=2) <= 0.5 * span
    agree &= np.abs(x[:, :, 0, 2] - y[:, :, 0, 2]) < 0.15
    active = a["valid"] & b["valid"] & agree & ~a["recovered"]
    d = np.where(active[..., None, None], y - x, 0)
    center = d[:, :, 2:].mean(axis=2, keepdims=True)
    return center, d - center, active


def mix(a, b, params):
    check_pair(a, b)
    phi = basis(camera(a["K"], a["size"]), params["centers"])
    pos, shape = (phi @ params["gains"]) / max(1.0, phi.sum())
    delta, local, active = offsets(a, b)
    q = a["xyz"] + pos * delta + shape * local
    used = active & (q[..., 2] > 0).all(-1) & (max(pos, shape) > 1e-6)
    x = np.where(used[..., None, None], q, a["xyz"])
    xy = project(x, a["K"])
    return dict(
        xyz=x,
        xy=xy,
        box=boxes(xy, 0),
        fused=used,
        **{
            k: a[k]
            for k in (
                "valid",
                "score",
                "recovered",
                "frame_ids",
                "K",
                "fps",
                "size",
                "video_sha256",
            )
        },
    )


def files(root, split):
    return sorted(
        f.relative_to(root)
        for f in (root / split).glob("*/*.npz")
        if not f.name.endswith(".ref.npz")
    )


def fit_blend():
    train = files(PILOTS[0], "train")
    if not train or train != files(PILOTS[1], "train"):
        raise ValueError("incomplete training pairs")
    records = [[examples(root / f) for f in train] for root in PILOTS]
    centers = calibrated_fit(records[0])["centers"]
    grid = np.linspace(0, 1, 11)
    risk = np.zeros((len(centers), 2, len(grid)))
    seen = []
    for i, f in enumerate(train):
        a, b = [dict(np.load(root / f)) for root in PILOTS]
        check_pair(a, b)
        seen.append(str(a["video_sha256"]))
        # The prediction for a training clip uses no labels from that clip,
        # including during selection of each residual head's shrinkage.
        x, y = [
            refine(p, calibrated_fit(rows[:i] + rows[i + 1 :]))
            for p, rows in zip((a, b), records)
        ]
        delta, local, active = offsets(x, y)
        with np.load((PILOTS[0] / f).with_suffix(".ref.npz")) as r:
            active &= r["mask"]
            err = (r["gt"] - x["xyz"])[active][:, 2:]
        if not len(err):
            continue
        mean = err.mean(1, keepdims=True)
        phi = basis(camera(a["K"], a["size"]), centers)
        for j, (target, proposal) in enumerate(
            ((mean, delta[active]), (err - mean, local[active][:, 2:]))
        ):
            diff = target - grid[:, None, None, None] * proposal
            risk[:, j] += phi[:, None] * np.linalg.norm(diff, axis=-1).mean((1, 2))
    gains = grid[risk.argmin(-1)]
    print("Normalized log focal lengths", centers, "position and shape weights", gains)
    return dict(centers=centers, gains=gains, training_hashes=seen, cv_risk=risk)


def paired_delta(group):
    """Resample whole evaluation clips. Negative favors the blend."""

    def errors(key):
        return np.array([[s["error"], s["matched"] * 19] for s, _ in group[key]])

    a, b = errors("vidi"), errors("blend")
    if not np.array_equal(a[:, 1], b[:, 1]) or (a[:, 1] == 0).any():
        return None
    indices = np.random.default_rng(415).integers(len(a), size=(10000, len(a)))
    delta = b[:, 0] - a[:, 0]
    draws = delta[indices].sum(1) / a[indices, 1].sum(1)
    return dict(
        clips=len(a),
        improved=int((delta < 0).sum()),
        mean_mm=delta.sum() / a[:, 1].sum(),
        ci95_mm=np.percentile(draws, [2.5, 97.5]).tolist(),
    )


def compare(params):
    from score import measure, summary

    names = files(PILOTS[0], "test")
    if not names or names != files(PILOTS[1], "test"):
        raise ValueError("incomplete test pairs")
    models = [dict(np.load(f)) for f in CHECKPOINTS]
    for w in models:
        if sorted(
            r["sha256"] for r in json.loads(str(w["manifest"])).values()
        ) != sorted(params["training_hashes"]):
            raise ValueError("checkpoint trained on different clips")
    rows = {}
    for path in names:
        pred = []
        for root, w in zip(PILOTS, models):
            with np.load(root / path) as p:
                if str(p["video_sha256"]) in params["training_hashes"]:
                    raise ValueError("training overlap")
                pred.append(dict(**refine(p, w), video_sha256=p["video_sha256"]))
        combo = mix(*pred, params)
        with np.load((PILOTS[0] / path).with_suffix(".ref.npz")) as ref:
            check_pair(ref, combo)
            group = rows.setdefault(path.parent.name, {})
            for key, output in zip(("vidi", "egohand", "blend"), [*pred, combo]):
                group.setdefault(key, []).append(measure(output, ref))
    return {
        ds: dict(
            {key: summary(part) for key, part in row.items()},
            blend_minus_vidi=paired_delta(row),
        )
        for ds, row in rows.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    cmd.add_parser("train")
    cmd.add_parser("evaluate")
    cli = cmd.add_parser("infer")
    for key in ("vidi", "egohand", "output"):
        cli.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        np.savez("blend.npz", **fit_blend())
    elif args.mode == "evaluate":
        with np.load("blend.npz") as params:
            report = compare(params)
        Path("runs/blend.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
    else:
        with np.load("blend.npz") as params, np.load(args.vidi) as a, np.load(
            args.egohand
        ) as b:
            outcome = mix(a, b, params)
        with args.output.open("xb") as dest:
            np.savez_compressed(dest, **outcome)
