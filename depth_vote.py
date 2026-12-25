"""Test whether cross-model disagreement predicts residual depth on training tasks."""

from pathlib import Path
import numpy as np
from blend import files, check_pair
from model import camera, basis, robust_fit
from crossfit import ROOTS
from fusion import predict, support
from score import measure


def predictors(y, a, b, c):
    x = y["xyz"]
    center = x[:, :, 2:].mean(2)
    z = center[..., 2]

    def length(p):
        pts = p["xyz"]
        return np.linalg.norm(pts[:, :, [5, 9, 13, 17]] - pts[:, :, 0:1], axis=-1).mean(
            2
        )

    ray = center[..., :2] / np.maximum(z[..., None], 0.05)
    fields = [
        np.ones_like(z),
        (z - 0.4) / 0.15,
        np.linalg.norm(ray, axis=2) / 0.65,
        ray[..., 1],
        (length(y) - 0.085) / 0.01,
    ]
    for p in (a, b, c):
        ok = support(y, p)
        diff = p["xyz"][:, :, 2:].mean(2) - center
        dz = np.where(ok, diff[..., 2] / 0.06, 0.0)
        fields.extend(
            [
                ok.astype(float),
                dz,
                np.abs(dz),
                np.where(ok, (length(p) - length(y)) / 0.01, 0.0),
            ]
        )
        med = [np.median(dz[ok[:, s], s]) if ok[:, s].any() else 0.0 for s in range(2)]
        fields.append(np.broadcast_to(med, z.shape))
    return np.clip(np.stack(fields, axis=-1), -2, 2)


def solve(data, lam):
    X, T = map(np.concatenate, zip(*[(d[1], d[2]) for d in data]))
    return robust_fit(X, T, lam, 0.02)[:, 0]


def train():
    rows = []
    for rel in files(ROOTS[0], "train"):
        if rel.parent.name != "EgoDex":
            continue
        a, b, c = [dict(np.load(Path("runs/folds") / p.name / rel)) for p in ROOTS]
        with np.load((ROOTS[0] / rel).with_suffix(".ref.npz")) as ref:
            for p in a, b, c:
                check_pair(ref, p)
            y = predict(a, b, c, np.load("fusion.npz"))
            active = np.empty_like(y["valid"])
            measure(y, ref, match_out=active)
            X = predictors(y, a, b, c)[active]
            x = y["xyz"][active, 2:]
            g = ref["gt"][active, 2:]
            z = x[..., 2].mean(1)
            # Fit the signed metric translation along the mean ray.
            r = x.mean(1) / z[:, None]
            delta = ((g - x).mean(1) * r).sum(1) / (r * r).sum(1)
            target = np.stack([delta, delta * 0, delta * 0], axis=1)
            rows.append(
                (
                    rel.stem.split("__")[0],
                    X,
                    target,
                    x,
                    g,
                    z,
                    camera(y["K"], y["size"]),
                    str(y["video_sha256"]),
                )
            )
    groups = sorted(set(d[0] for d in rows))
    risks = []
    for lam in (100, 500, 2000):
        scores = []
        for task in groups:
            coef = solve([d for d in rows if d[0] != task], lam)
            scores_task = []
            for label, X, _, x, g, z, *rest in rows:
                if label != task:
                    continue
                adjust = np.clip(X @ coef, -0.03, 0.03)
                err = []
                for gain in (0, 0.5, 1):
                    p = x * (1 + gain * adjust / z)[:, None, None]
                    e = np.linalg.norm(p - g, axis=-1)
                    err.append([np.minimum(e, 0.10).mean() * 1e3, (e < 0.02).mean()])
                scores_task.append(err)
            scores.append(np.mean(scores_task, axis=0))
        risks.append(np.mean(scores, axis=0))
    risks = np.array(risks)
    print("Task-level validation", len(groups), "tasks", risks)
    i, j = np.unravel_index(risks[:, :, 0].argmin(), risks.shape[:2])
    if risks[i, j, 0] > risks[0, 0, 0] - 0.25 or risks[i, j, 1] < risks[0, 0, 1]:
        print("Rejected by training validation. Do not enable.")
        return
    coef = solve(rows, (100, 500, 2000)[i]) * (j * 0.5)
    np.savez(
        "depth_vote.npz",
        coefficients=coef,
        center=rows[0][-2],
        risk=risks,
        training_hashes=[q[-1] for q in rows],
    )
    print("Selected", i, j)


if __name__ == "__main__":
    train()
