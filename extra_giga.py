"""Extra subject-disjoint GigaHands training and a new ten-subject test split."""

import csv, gzip, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

ROOT = Path("data/giga_fit")
from nv_hand import decode
from blend import check_pair

BASE = Path("runs/giga_fit")


def splits():
    from giga_fit import VIEW

    with gzip.open(ROOT / "index.gz", "rt") as f:
        data = {}
        for r in csv.DictReader(f):
            if (
                r["camera"] != VIEW
                or not r["file"].endswith(".mp4")
                or int(r["sequence"]) != 0
            ):
                continue
            n = int(r["session"].split("-")[0][1:])
            if n > 18 and n not in (36, 41, 44, 52):
                data.setdefault(n, r)
    if len(data) != 34:
        raise ValueError("unexpected dataset index")
    return [
        ("extra" if i < 24 else "unseen", data[n]) for i, n in enumerate(sorted(data))
    ]


def prepare_one(job):
    from giga_fit import prepare

    split, row = job
    name = row["session"]
    label = BASE / "input" / split / "External" / (name + ".ref.npz")
    if not label.exists():
        prepare(job)
    if split == "unseen":
        dest = Path("data/studio/GigaHands")
        dest.mkdir(exist_ok=True, parents=True)
        with np.load(label) as z:
            d = dict(z)
            d["xyz"] = d.pop("gt")
            d.pop("video_sha256")
            np.savez_compressed(dest / (name + ".npz"), **d)
        v = dest / (name + ".mp4")
        if not v.exists():
            v.symlink_to((ROOT / "video/External" / v.name).resolve(strict=True))


def extract():
    import fah_hand

    model = None
    for ref in sorted((BASE / "input/extra/External").glob("*.ref.npz")):
        fname = ref.name.removesuffix(".ref.npz")
        out = BASE / "poses/extra" / (fname + ".npz")
        out.parent.mkdir(exist_ok=True, parents=True)
        with np.load(ref) as z:
            if out.exists():
                with np.load(out) as p:
                    check_pair(p, z)
                continue
            frames, meta, sha = decode(ROOT / "video/External" / (fname + ".mp4"), z)
            if sha != str(z["video_sha256"]):
                raise ValueError(fname)
        if model is None:
            model = fah_hand.build()
        pred = fah_hand.convert(fah_hand.run_clip(model, frames, meta), meta)
        with out.open("xb") as f:
            np.savez_compressed(f, **pred, video_sha256=sha)
        print(fname, pred["valid"].sum(), flush=True)


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        jobs = splits()
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(prepare_one, jobs))
