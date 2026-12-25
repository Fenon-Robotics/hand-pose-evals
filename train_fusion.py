"""Select convex per-camera weights on held-out training predictions."""

import json
from pathlib import Path
import numpy as np

from blend import check_pair, files
from crossfit import ROOTS, WEIGHTS
from fusion import split_pose, features
from model import basis, camera


def simplex():
    return (
        np.asarray(
            [(10 - i - j, i, j) for i in range(11) for j in range(11 - i)], float
        )
        / 10
    )


def clip_loss(poses, ref, grid):
    for p in poses:
        check_pair(p, ref)
    active = ref["mask"] & poses[0]["valid"] & ~poses[0]["recovered"]
    if not active.any():
        return None
    components, confidence = features(*poses)
    target = split_pose(ref["gt"])
    w = grid[:, None] * confidence[active][None]
    w /= np.maximum(w.sum(-1, keepdims=True), 1e-8)
    w[..., 0] += w.sum(-1) < 1e-8
    errors = []
    for i, (value, truth) in enumerate(zip(components, target)):
        d = np.einsum("gnh,nh...->gn...", w, value[active]) - truth[active][None]
        if i == 1:
            d *= target[0][active][
                None
            ]  # convert ray error into metres at reference depth
        if i == 2:
            d = d[:, :, 2:]
        e = np.linalg.norm(d, axis=-1).reshape(len(grid), -1)
        # Each clip has equal influence. Bound the contribution of identity errors.
        errors.append(np.minimum(e, 0.10).mean(-1))
    return np.array(errors)


def train():
    names = files(ROOTS[0], "train")
    if not names:
        raise ValueError("no training data")
    hashes = []
    for f in names:
        with np.load(ROOTS[0] / f) as z:
            hashes.append(str(z["video_sha256"]))
    if len(set(hashes)) != len(hashes):
        raise ValueError("duplicate training input")
    for checkpoint in WEIGHTS:
        with np.load(checkpoint) as w:
            manifest = json.loads(str(w["manifest"]))
            if sorted(x["sha256"] for x in manifest.values()) != sorted(hashes):
                raise ValueError("residual training mismatch")
    with np.load(WEIGHTS[0]) as params:
        centers = params["centers"]
    grid = simplex()
    risks = np.zeros((len(centers), 3, len(grid)))
    support = np.zeros(len(centers))
    for f in names:
        rows = []
        for root in ROOTS:
            with np.load(Path("runs/folds") / root.name / f) as p:
                rows.append(dict(p))
        with np.load((ROOTS[0] / f).with_suffix(".ref.npz")) as ref:
            loss = clip_loss(rows, ref, grid)
            if loss is None:
                continue
            phi = basis(camera(ref["K"], ref["size"]), centers)
            risks += phi[:, None, None] * loss[None]
            support += phi
    if np.any(support < 0.5):
        raise ValueError("unrepresented camera")
    gains = grid[risks.argmin(-1)]
    print("Columns ViDiHand2, EgoHand, FAH. Rows depth, image ray, local shape.")
    print(gains)
    np.savez(
        "fusion.npz",
        gains=gains,
        centers=centers,
        risk=risks,
        grid=grid,
        training_hashes=hashes,
        support=support,
    )


if __name__ == "__main__":
    train()
