"""Select the fraction of bidirectional depth on calibration data only."""

from pathlib import Path
import numpy as np
from crossfit import ROOTS
from model import examples, calibrated_fit, refine, basis, camera
from blend import files, check_pair
from fusion import predict
from tracking_v2 import track
from score import measure


def adjusted(v1, v2, amount):
    # Rescale the entire hand along the ray. Preserve v2 image positions, boxes
    # and the full orientation of each pose, including the finger articulation.
    check_pair(v1, v2)
    src = v1["xyz"][:, :, 2:, 2].mean(2)
    dest = v2["xyz"][:, :, 2:, 2].mean(2)
    usable = v1["valid"] & v2["valid"] & ~v2["recovered"]
    ratio = np.clip(src / np.maximum(dest, 0.025), 0.92, 1.08)
    scale = np.where(usable, 1 + (ratio - 1) * (1 - amount), 1)
    return dict(v2, xyz=v2["xyz"] * scale[..., None, None], depth_multiplier=scale)


def guarded(v1, v2, params):
    phi = basis(camera(v2["K"], v2["size"]), params["centers"])
    idx = int(phi.argmax())
    amount = (
        float(params["gain"][idx]) if phi[idx] >= 0.95 and not v2["narrow"] else 1.0
    )
    return adjusted(v1, v2, amount)


def fold_cache():
    names = files(ROOTS[0], "train")
    rows = [examples(ROOTS[0] / f) for f in names]
    for i, name in enumerate(names):
        out = Path("runs/depth_folds") / name
        out.parent.mkdir(exist_ok=True, parents=True)
        if not out.exists():
            params = calibrated_fit(rows[:i] + rows[i + 1 :])
            np.savez(out, **params)
            print("Fit", name, flush=True)


def training():
    weights = dict(np.load("fusion.npz"))
    records = []
    grid = np.linspace(0, 1, 5)
    for rel in files(ROOTS[0], "train"):
        a, b, c = [dict(np.load(Path("runs/folds") / p.name / rel)) for p in ROOTS]
        c["head_xy"] = np.load(ROOTS[2] / rel)["head_xy"]
        with np.load(Path("runs/reverse") / rel) as back, np.load(
            Path("runs/depth_folds") / rel
        ) as w:
            d = dict(**refine(back, w), video_sha256=back["video_sha256"])
        with np.load((ROOTS[0] / rel).with_suffix(".ref.npz")) as ref:
            for p in a, b, c, d:
                check_pair(p, ref)
            v1 = predict(a, b, c, weights)
            v2 = track(a, b, c, d, weights, None, None)
            idx = int(basis(camera(v2["K"], v2["size"]), weights["centers"]).argmax())
            valid = np.empty_like(v2["valid"])
            measure(v2, ref, match_out=valid)
            if not valid.any():
                continue
            g = ref["gt"][valid, 2:]
            loss = []
            for alpha in grid:
                q = adjusted(v1, v2, alpha)
                e = np.linalg.norm(q["xyz"][valid, 2:] - g, axis=-1)
                loss.append([np.minimum(e, 0.1).mean() * 1000, (e <= 0.02).mean()])
            records.append((idx, np.array(loss), str(ref["video_sha256"])))
    gains = []
    scores = []
    for idx in range(len(weights["centers"])):
        values = np.stack([v for i, v, _ in records if i == idx])
        costs = values.mean(0)
        # A reverse update must improve average matched error and must not
        # sacrifice PCK20 or make the majority of calibration windows worse.
        eligible = (costs[:, 1] >= costs[0, 1]) & (
            (values[:, :, 0] <= values[:, 0:1, 0]).mean(0) >= 0.5
        )
        selected = np.argmin(np.where(eligible, costs[:, 0], np.inf))
        print(idx, len(values), costs, "selected", grid[selected])
        gains.append(grid[selected])
        scores.append(costs)
    np.savez(
        "depth_guard.npz",
        centers=weights["centers"],
        gain=gains,
        risk=scores,
        training_hashes=[h for _, _, h in records],
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["folds"]:
        fold_cache()
    else:
        training()
