"""Apply the common tracking stage to the official monocular EHLE prediction archive."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tracks import boxes, recover

base = Path("runs/vidihand2")
dest = Path("runs/recovered")


def one(meta):
    name = meta["clip_id"] + ".json"
    p = json.loads((base / name).read_text())
    rows = p["left"]
    ids = np.array([r["frame"] for r in rows])
    pts = np.zeros((len(rows), 2, 21, 2))
    score = np.zeros(pts.shape[:2])
    sides = ("left", "right")
    for i, row in enumerate(rows):
        for h in row["hands"]:
            s = sides.index(h["side"])
            pts[i, s] = h["kp2d"]
            score[i, s] = h["score"]
    ok = score >= 0.05
    out, _v, rank, filled = recover(pts, ok, score, ids, meta["fps"])
    b = boxes(out)
    for i, row in enumerate(rows):
        keep = []
        for h in row["hands"]:
            s = sides.index(h["side"])
            if filled[i, s]:
                continue
            if ok[i, s]:
                h["score"] = rank[i, s]
            keep.append(h)
        for s in np.flatnonzero(filled[i]):
            keep.append(
                {
                    "box": b[i, s].tolist(),
                    "score": rank[i, s],
                    "side": sides[s],
                    "track_id": "LR"[s],
                    "kp2d": out[i, s].tolist(),
                }
            )
        row["hands"] = keep
    (dest / name).write_text(
        json.dumps(
            {"clip_id": p["clip_id"], "left": rows, "right": None},
            separators=(",", ":"),
        )
    )
    return [int((filled & ~ok).sum()), int((filled & ok).sum())]


if __name__ == "__main__":
    dest.mkdir(exist_ok=False)
    system = json.loads((base / "system.json").read_text())
    system.update(
        name="ViDiHand2 + two-sided recovery",
        views=["left"],
        context="offline, reviewed timestamps",
        box_source="ViDiHand2, repaired boxes from interpolated joints + 15%",
    )
    (dest / "system.json").write_text(json.dumps(system, indent=2))
    with ProcessPoolExecutor(5) as pool:
        meta = map(
            json.loads, Path("data/ehle/metadata/clips.jsonl").read_text().splitlines()
        )
        print(
            "added, replaced", np.sum(list(pool.map(one, meta, chunksize=20)), axis=0)
        )
