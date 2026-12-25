"""Recompute the evaluation, check every output and optionally verify a fresh GPU run."""

import argparse
import json
from pathlib import Path
import numpy as np
from blend import check_pair
from evaluate_fusion import evaluate
from nv_verify import verify
from score import measure, summary
from tracks import boxes, project


def close_dict(a, b):
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError("Different keys in evaluation records")
        for key in a:
            close_dict(a[key], b[key])
    elif isinstance(a, (float, list)):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)
    elif a != b:
        raise ValueError(f"Changed evaluation record {a!r} vs {b!r}")


def verify_run(cache, folder, count, seen):
    cache = Path(cache)
    out = cache / folder
    saved = json.loads((out / "summary.json").read_text())
    results = evaluate(cache, scale=Path("external_scale.npz"))
    # Unscaled EHLE run was completed before the optional prior was enabled.
    if "external_scale.npz" not in saved["hashes"]:
        if any(c["metric_scale"] != 1 for c in results["clips"].values()):
            raise ValueError("scale changed prediction")
        results["hashes"].pop("external_scale.npz")
    close_dict(saved, results)
    if len(results["clips"]) != count:
        raise ValueError("unexpected number of clips")
    frames = 0
    for key, item in results["clips"].items():
        digest = item["video_sha256"]
        if digest in seen:
            raise ValueError(f"repeated video {key}")
        seen.add(digest)
        name = Path(key)
        with np.load(out / name.relative_to("test")) as pose, np.load(
            (cache / "pilot" / name).with_suffix(".ref.npz")
        ) as ref:
            check_pair(pose, ref)
            close_dict(item["fusion"], summary([measure(pose, ref)]))
            xy = project(pose["xyz"], pose["K"])
            np.testing.assert_allclose(pose["xy"], xy, atol=1e-7)
            np.testing.assert_allclose(pose["box"], boxes(xy, 0), atol=1e-7)
            if (pose["xyz"][~pose["valid"]] != 0).any():
                raise ValueError("invalid coordinate padding")
            frames += len(pose["frame_ids"])
    print(out, count, "clips", frames, "frames")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", type=Path, help="standalone prediction for the README lamp example"
    )
    args = parser.parse_args()
    seen = set()
    for file, expected in (("fusion.npz", 23), ("external_scale.npz", 12)):
        with np.load(file) as m:
            ids = set(m["training_hashes"])
        if len(ids) != expected or ids & seen:
            raise ValueError("unexpected training manifest")
        seen.update(ids)
    extra = json.loads(Path("runs/giga_fit/check.json").read_text())
    ids = {c["video_sha256"] for c in extra["clips"].values()}
    if len(ids) != 6 or ids & seen:
        raise ValueError("unexpected depth validation manifest")
    seen.update(ids)
    n = verify_run("runs", "fusion_scaled", 24, seen)
    n += verify_run("runs/fresh", "fusion", 9, seen)
    n += verify_run("runs/challenge", "fusion", 4, seen)
    n += verify_run("runs/panel", "fusion", 8, seen)
    print("Verified", n, "test frames")
    if args.example:
        with np.load(
            "runs/fusion_scaled/EgoDex/assemble_disassemble_furniture_bench_lamp__20.npz"
        ) as p:
            verify("standalone", p, args.example)
