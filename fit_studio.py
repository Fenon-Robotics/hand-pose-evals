"""Fit two low-capacity heads on subject-disjoint GigaHands calibration clips."""

from studio_pose import consistency
from pathlib import Path
import numpy as np
from studio_pose import (
    features,
    adjust_shape,
    fit_shape,
    gather,
    simulate,
    project,
    boxes,
    check_pair,
)
from score import iou, procrustes, measure, summary


def training():
    for split in ["train", "extra"]:
        for source in sorted(Path("runs/giga_fit/poses", split).glob("*.npz")):
            with np.load(source) as z, np.load(
                Path("runs/views", split, source.name)
            ) as aug, np.load(
                Path(
                    "runs/giga_fit/input",
                    split,
                    "External",
                    source.with_suffix(".ref.npz").name,
                )
            ) as r:
                check_pair(z, r)
                p = simulate(z)
                q, a = gather(p, z, aug)
                a["consistency"] = consistency(q, z, aug)
                yield source.stem, p, q, a, dict(r)


def row(record):
    name, p, q, a, r = record
    x = q["xyz"]
    y = r["gt"]
    xy = project(x, q["K"])
    ref = project(y, q["K"])
    b = boxes(xy, 0)
    gt = boxes(ref, 0)
    span = np.ptp(ref, 2).max(2)
    good = (
        (np.median(np.linalg.norm(xy - ref, axis=-1), axis=2) < 0.38 * span)
        & r["mask"]
        & q["valid"]
    )
    tp = np.array(
        [
            np.max(iou(b[i, s], gt[i]) * r["mask"][i]) >= 0.5
            for i, s in zip(*np.where(q["valid"]))
        ]
    )
    return x[good], y[good], features(q, a)[q["valid"]], tp


def fit(rows):
    from sklearn.linear_model import LogisticRegression

    w = np.concatenate([np.full(len(x), 1 / max(len(x), 10)) for x, *_ in rows])
    x, g, f, t = map(np.concatenate, zip(*rows))
    beta = fit_shape(x, g, w)
    center = f.mean(0)
    sd = np.maximum(f.std(0), 0.06)
    ws = np.concatenate([np.full(len(d), 1 / max(len(d), 10)) for _, _, _, d in rows])
    clf = LogisticRegression(C=0.45, max_iter=500).fit(
        np.clip((f - center) / sd, -3, 3), t, sample_weight=ws
    )
    return dict(
        beta=beta, coef=clf.coef_[0], bias=clf.intercept_[0], center=center, spread=sd
    )


def main():
    records = list(training())
    rows = list(map(row, records))
    subjects = [name.split("-")[0] for name, *_ in records]
    hashes = [str(p["video_sha256"]) for _, p, *_ in records]
    if len(set(subjects)) != 36 or set(hashes) != set(
        np.load("rig_refine.npz")["training_hashes"]
    ):
        raise ValueError("training subjects changed")
    # Existing v2 rig weights stay fixed. Hold out each subject for both new heads.
    grid = np.array([0, 0.25, 0.5, 0.75, 1.0])
    costs = []
    parts = [[] for _ in grid]
    for i, (_, p, q, a, r) in enumerate(records):
        params = fit(rows[:i] + rows[i + 1 :])
        x, g, f, t = rows[i]
        if len(x) >= 5:
            costs.append(
                [
                    procrustes(
                        adjust_shape(x, params["beta"], gain)[:, 2:], g[:, 2:]
                    ).mean()
                    for gain in grid
                ]
            )
        simple = (q["score"] + a["conf"] + a["agreement"] / 3) / 3
        simple = 0.5 * (simple + a["consistency"])
        z = (features(q, a) - params["center"]) / params["spread"]
        learned = 1 / (
            1 + np.exp(-(np.clip(z, -3, 3) @ params["coef"] + params["bias"]))
        )
        for j, gain in enumerate(grid):
            rank = gain * learned + (1 - gain) * simple
            parts[j].append(measure(dict(q, score=rank), r))
    shape = np.mean(costs, axis=0) * 1000
    ap = np.array([summary(part)["box_ap50"] for part in parts])
    sg = grid[(shape + 0.015 * grid**2).argmin()]
    rg = grid[(ap - 0.001 * grid**2).argmax()]
    print("shape", shape, sg, "AP", ap, rg, flush=True)
    np.savez(
        "studio_pose.npz",
        **fit(rows),
        shape_gain=sg,
        rank_gain=rg,
        subjects=subjects,
        training_hashes=hashes,
        shape_loss=shape,
        ap=ap
    )


if __name__ == "__main__":
    main()
