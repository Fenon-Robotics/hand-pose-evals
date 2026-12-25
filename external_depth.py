"""Scale calibration on new external camera subjects, independent of the original pilot."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from blend import check_pair
from model import camera
from fusion import regularize
from tracks import project

BASE = Path("runs/giga_fit")


def jobs(split):
    refs = sorted((BASE / "input" / split / "External").glob("*.ref.npz"))
    if len(refs) != {"train": 12, "test": 6}[split]:
        raise ValueError(f"incomplete {split} split")
    for f in refs:
        yield f, BASE / "poses" / split / f.name.removesuffix(".ref.npz")


def extract():
    import cv2
    import fah_hand
    from nv_hand import decode

    cv2.setNumThreads(1)
    model = fah_hand.build()
    for split in ("train", "test"):
        for ref, path in jobs(split):
            video = Path("data/giga_fit/video/External") / (path.name + ".mp4")
            dest = path.with_suffix(".npz")
            with np.load(ref) as r:
                frames, meta, digest = decode(video, r)
                if digest != str(r["video_sha256"]):
                    raise ValueError(video)
                if dest.exists():
                    with np.load(dest) as z:
                        check_pair(z, r)
                    continue
            result = fah_hand.convert(fah_hand.run_clip(model, frames, meta), meta)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as stream:
                np.savez_compressed(stream, **result, video_sha256=digest)
            print(split, path.name, result["valid"].sum(), flush=True)


def pairs(split):
    for ref, path in jobs(split):
        with np.load(ref) as r, np.load(path.with_suffix(".npz")) as p:
            check_pair(p, r)
            yield path.name, dict(p), dict(r)


def fit():
    # The same scene observed from two distances gives different normalized
    # training targets. Estimate one scalar per *camera family*, not per clip.
    ratios = []
    hashes = []
    cameras = []
    for name, p, r in pairs("train"):
        x, g = p["xyz"], r["gt"]
        hashes.append(str(p["video_sha256"]))
        xy = project(g, p["K"])
        uv = project(x, p["K"])
        span = np.ptp(xy, axis=2).max(-1)
        ok = (
            p["valid"]
            & r["mask"]
            & (np.linalg.norm(uv[:, :, 0] - xy[:, :, 0], axis=2) < 0.8 * span)
        )
        if ok.sum() < 5:
            continue
        ratios.append(np.median(g[ok][:, 2:, 2].mean(1) / x[ok][:, 2:, 2].mean(1)))
        cameras.append(camera(p["K"], p["size"]))
    if len(ratios) < 5:
        raise ValueError("too few matched training subjects")
    factor = np.median(ratios)
    center = np.median(cameras, 0)
    # Include whole training camera range with a 5% relative focal margin.
    radius = np.max(np.abs(cameras - center), axis=0) + 0.05
    print("Training ratios", ratios, "scale", factor, "center", center, "range", radius)
    np.savez(
        "external_scale.npz",
        factor=factor,
        center=center,
        radius=radius,
        training_hashes=hashes,
    )


def evaluate():
    from score import measure, summary
    from fusion import camera_scale

    scale = dict(np.load("external_scale.npz"))
    heads = dict(np.load("fah_residual.npz"))
    from model import refine

    results = {"original": [], "scaled": []}
    details = {}
    for name, p, r in pairs("test"):
        if str(p["video_sha256"]) in scale["training_hashes"]:
            raise ValueError("overlap")
        pose = refine(p, heads)
        s = camera_scale(p["K"], p["size"], scale)
        x = regularize(pose["xyz"], pose["valid"], p["frame_ids"], float(p["fps"]))
        details[name] = {"scale": float(s), "video_sha256": str(p["video_sha256"])}
        for k, value in (("original", x), ("scaled", s * x)):
            item = measure(dict(pose, xyz=value), r)
            results[k].append(item)
            details[name][k] = summary([item])
    report = {k: summary(v) for k, v in results.items()}
    print(report)
    (BASE / "check.json").write_text(
        json.dumps(dict(**report, clips=details), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["extract", "fit", "evaluate"])
    args = parser.parse_args()
    {"extract": extract, "fit": fit, "evaluate": evaluate}[args.stage]()
