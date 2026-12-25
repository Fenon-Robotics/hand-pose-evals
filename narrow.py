"""Optional narrow-field camera experiment after the frozen evaluation.
Uses only CPU hand proposals, with temporal support to prevent isolated claims.
"""

import json
from pathlib import Path

import numpy as np

from fallback import proposals
from inputs import sequence
from score import measure, summary


def predict(video, meta):
    k = meta["K"]
    if min(k[0, 0], k[1, 1]) <= max(meta["size"]):
        raise ValueError("Only use with a narrow field of view")
    x, s = proposals(video, k)
    ok = s > 0
    neighbors = np.linalg.norm(np.diff(x[:, :, 0], axis=0), axis=-1) < 0.14
    linked = neighbors & ok[1:] & ok[:-1]
    v = ok & (np.pad(linked, ((1, 0), (0, 0))) | np.pad(linked, ((0, 1), (0, 0))))
    return dict(xyz=np.where(v[..., None, None], x, 0), valid=v, score=s, **meta)


def run(root, dest):
    dest.mkdir(exist_ok=False, parents=True)
    parts = []
    clips = {}
    for path in sorted(root.glob("*.mp4")):
        with np.load(path.with_suffix(".npz")) as data:
            video, meta = sequence(path, data)
            pred = predict(video, meta)
            np.savez_compressed(dest / (path.stem + ".npz"), **pred)
            parts.append(measure(pred, dict(gt=data["xyz"], mask=data["mask"], **meta)))
            clips[path.stem] = summary([parts[-1]])
    report = {"clips": clips, "total": summary(parts)}
    print(report["total"])
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
