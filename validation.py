"""Leave-one-clip-out diagnostics on residual training data only."""

from pathlib import Path

import numpy as np

from model import basis, encode, examples, fit
from score import procrustes


def check(folder):
    files = sorted(f for f in folder.glob("*/*.npz") if ".ref." not in f.name)
    records = [examples(f) for f in files]
    for i, (cam, x, y, t, s) in enumerate(records):
        if len(records) < 2:
            return
        w = fit(records[:i] + records[i + 1 :])
        p = basis(cam, w["centers"])
        shift = encode(x, p) @ w["translation"]
        shape = encode(y, p) @ w["articulation"]
        local = y[:, 1:].reshape(-1, 21, 3)[:, 2:] * 0.055
        truth = s.reshape(-1, 21, 3)[:, 2:]
        adj = shape.reshape(-1, 21, 3)[:, 2:]
        mm = lambda x: np.linalg.norm(x, axis=-1).mean() * 1000
        print(
            files[i].stem,
            len(x),
            *[
                round(v, 2)
                for v in [
                    mm(t[:, None] + truth),
                    mm((t - shift)[:, None] + truth - adj),
                    1000 * procrustes(local, local + truth).mean(),
                    1000 * procrustes(local + adj, local + truth).mean(),
                ]
            ],
        )


if __name__ == "__main__":
    check(Path("runs/pilot/train"))
