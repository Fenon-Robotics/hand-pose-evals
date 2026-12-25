"""Fit calibration heads on training clips only. Cache leave-one-clip-out poses."""

from pathlib import Path
import argparse
import numpy as np

from blend import files, check_pair
from model import examples, calibrated_fit, refine

ROOTS = [Path("runs") / name for name in ("pilot", "nv_pilot", "fah_pilot")]
WEIGHTS = [Path(f) for f in ("residual.npz", "nv_residual.npz", "fah_residual.npz")]


def fit_folds(root):
    names = files(ROOTS[0], "train")
    if not names or names != files(root, "train"):
        raise ValueError("incomplete training cache")
    rows = [examples(root / name) for name in names]
    seen = set()
    for name in names:
        with np.load(root / name) as p, np.load(
            (ROOTS[0] / name).with_suffix(".ref.npz")
        ) as r:
            check_pair(p, r)
            digest = str(p["video_sha256"])
            if digest in seen:
                raise ValueError("duplicate training video")
            seen.add(digest)
    for i, name in enumerate(names):
        params = calibrated_fit(rows[:i] + rows[i + 1 :])
        out = Path("runs/folds") / root.name / name
        out.parent.mkdir(exist_ok=True, parents=True)
        with np.load(root / name) as p:
            pose = refine(p, params)
            np.savez_compressed(out, **pose, video_sha256=p["video_sha256"])
        print(root.name, name.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indices", type=int, nargs="+", choices=range(3))
    for index in parser.parse_args().indices:
        fit_folds(ROOTS[index])
