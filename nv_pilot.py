"""Reproduce the exact decoded windows from the ViDiHand2 pilot."""

import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import nv_hand
from nv_hand import decode


def video_path(split, dataset, name):
    if dataset == "EgoDex":
        base = "data/ego_train" if split == "train" else "vidi/egodex_trial/data"
    elif dataset == "HOT3D":
        base = "data/hot/mp4/rgb_480p"
    else:
        base = "data/external/" + dataset
    return Path(base) / (name + ".mp4")


def pilot(source, dest, split, seconds, check=False, videos=None, backend=nv_hand):
    if dest.resolve() == source.resolve():
        raise ValueError("choose a separate prediction cache")
    start = time.monotonic()
    pipeline = None
    files = sorted((source / split).glob("*/*.ref.npz"))
    if not files:
        raise ValueError("missing reference windows")
    for ref in files:
        ds = ref.parent.name
        name = ref.name.removesuffix(".ref.npz")
        target = dest / split / ds / (name + ".npz")
        label = target.with_suffix(".ref.npz")
        if target.exists() and not check:
            if label.read_bytes() != ref.read_bytes():
                raise ValueError(f"reference changed for {target}")
            with np.load(ref) as r, np.load(target) as pred:
                if str(pred["video_sha256"]) != str(r["video_sha256"]):
                    raise ValueError(f"stale cache {target}")
            continue
        video = videos / ds / (name + ".mp4") if videos else video_path(split, ds, name)
        with np.load(ref) as r:
            frames, meta, digest = decode(video, r, prefix=True)
            if digest != str(r["video_sha256"]):
                raise ValueError(f"{video}: decoded RGB differs")
        if check:
            del frames
            continue
        if pipeline is None:
            pipeline = backend.build()
        tic = time.monotonic()
        raw = backend.convert(backend.run_clip(pipeline, frames, meta), meta)
        if not raw["valid"].any():
            print("No hands detected", video)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **raw, video_sha256=digest)
        shutil.copyfile(ref, label)
        tmp.replace(target)
        print(
            split,
            ds,
            name,
            len(frames),
            raw["valid"].sum(),
            round(time.monotonic() - tic, 2),
        )
        del frames
        if time.monotonic() - start >= seconds:
            print("Paused at clip boundary. Run again to resume.")
            return 75
    print("Complete", split, len(files))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--source", type=Path, default=Path("runs/pilot"))
    parser.add_argument(
        "--videos", type=Path, help="Prepared MP4 root organized by dataset"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/nv_pilot"))
    parser.add_argument("--seconds", type=float, default=250)
    parser.add_argument("--check", action="store_true", help="only verify RGB digests")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    raise SystemExit(
        pilot(args.source, args.out, args.split, args.seconds, args.check, args.videos)
    )
