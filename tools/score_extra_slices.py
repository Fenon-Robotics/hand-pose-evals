"""Reassemble the frozen FenHands policy from batched GPU passes and score each view."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blend import check_pair, files
from fenhands import baseline, enhance, load, route
from model import refine
from score import measure, summary


def calibrated(raw, weights):
    return dict(refine(raw, weights), video_sha256=raw["video_sha256"])


def run(group):
    base = Path("runs/extra_slices") / group
    hot = group == "hot"
    primary = base / ("pilot" if hot else "vidi")
    videos = Path("data/extra_slices/hot") if hot else base / "videos"
    paths = files(primary, "test")
    if len(paths) != (13 if hot else 120):
        raise ValueError("Incomplete sample")
    vweights = load("residual.npz")
    eweights = load("nv_residual.npz")
    seen = set()
    training = set(load("studio_pose.npz")["training_hashes"]) | set(
        load("fusion.npz")["training_hashes"]
    )
    windows = {}
    samples = {}
    for i, rel in enumerate(paths):
        raw, ego, fah = [
            load(folder / rel) for folder in (primary, base / "ego", base / "fah")
        ]
        a = calibrated(raw, vweights)
        b = calibrated(ego, eweights)
        digest = str(a["video_sha256"])
        if digest in seen or digest in training:
            raise ValueError(f"Repeated or training video {rel}")
        seen.add(digest)
        rev = load(base / "reverse" / rel) if hot else None
        p = baseline(a, b, fah, rev)
        if route(p) != ("contact" if hot else "standard"):
            raise ValueError(f"Unexpected route for {rel}")
        more = load(base / "observations" / rel.name) if hot else None
        if hot:
            check_pair(p, more)
        pred = enhance(p, b, fah, more)
        dest = base / "predicted" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **pred)
        ref = load((primary / rel).with_suffix(".ref.npz"))
        check_pair(pred, ref)
        source = load(videos / rel.parent.name / rel.name)
        np.testing.assert_array_equal(ref["gt"], source["xyz"])
        np.testing.assert_array_equal(ref["mask"], source["mask"])
        if hot:
            keys = ["hard" if rel.name.startswith("aria_") else "quest"]
            assert len(pred["frame_ids"]) == 41 and float(pred["fps"]) == 30
        else:
            assert int(rel.name[:3]) == i
            assert len(pred["frame_ids"]) == 30 and float(pred["fps"]) == 1
            assert np.array_equal(
                source["source_frame_ids"],
                int(rel.stem.split("_")[-1]) + 15 + 30 * np.arange(30),
            )
            keys = ["hour"] + (["ten"] if i < 20 else [])
        item = measure(pred, ref)
        metrics = summary([item])
        windows[rel.stem] = dict(
            matches=metrics["matched"],
            references=metrics["references"],
            pa_mpjpe_mm=metrics["pa_mpjpe_mm"],
            frames=metrics["frames"],
            slices=keys,
        )
        for key in keys:
            samples.setdefault(key, []).append(item)
    totals = {}
    for k, items in samples.items():
        result = summary(items)
        totals[k] = {
            key: result[key]
            for key in (
                "frames",
                "matched",
                "references",
                "recall",
                "mpjpe_mm",
                "pa_mpjpe_mm",
                "pck20",
                "pck2d",
                "box_ap50",
            )
        }
        print(k, len(items), totals[k], flush=True)
    data = dict(totals=totals, windows=windows)
    target = ROOT / "tools" / (group + "_results.json")
    target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["hot", "inter"])
    run(cli.parse_args().group)
