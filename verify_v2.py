"""Independent check of released tracking outputs, the CLI and split boundaries."""

import argparse
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from benchmark_v2 import COUNTS, old_run
from crossfit import WEIGHTS, ROOTS
from model import refine
from tracking_v2 import from_predictions
from blend import check_pair
from nv_verify import verify
from score import measure, summary
from verify_fusion import close_dict
from evaluate_fusion import digest


def calibrated(path, weights):
    with np.load(path) as src, np.load(weights) as w:
        return dict(**refine(src, w), video_sha256=src["video_sha256"])


def validate(out, example):
    seen = set()
    for file, size in (("fusion.npz", 23), ("rig_refine.npz", 36)):
        with np.load(file) as p:
            hashes = set(p["training_hashes"])
        if len(hashes) != size or seen & hashes:
            raise ValueError("duplicate training video")
        seen.update(hashes)
    if not set(np.load("external_scale.npz")["training_hashes"]) <= seen:
        raise ValueError("unrecorded calibration")
    hot = defaultdict(set)
    for f in Path("runs/pilot/train/HOT3D").glob("*.ref.npz"):
        with np.load(f) as r:
            hot[f.name.split("_seg_")[0]].update(r["frame_ids"])
    heldout = {
        f.name.split("-")[0] for f in Path("data/studio/GigaHands").glob("*.mp4")
    }
    others = {
        f.name.split("-")[0]
        for split in ("train", "extra", "test")
        for f in Path("runs/giga_fit/input", split, "External").glob("*.ref.npz")
    }
    if heldout & others or len(heldout) != 10:
        raise ValueError("subject reuse")
    clips = frames = 0
    totals = {}
    for group, count in COUNTS.items():
        folder = out / group
        cache, old = old_run(group)
        records = json.loads((folder / "summary.json").read_text())
        for filename, value in records["hashes"].items():
            if digest(Path(filename)) != value:
                raise ValueError("model or scorer changed")
        if len(records["clips"]) != count:
            raise ValueError("missing clips")
        before = frames
        for name, row in records["clips"].items():
            rel = Path(name)
            h = row["video_sha256"]
            if h in seen:
                raise ValueError("video repeated")
            seen.add(h)
            abc = [cache / root.name / rel for root in ROOTS]
            a, b = [calibrated(path, w) for path, w in zip(abc, WEIGHTS[:2])]
            if rel.parent.name == "HOT3D":
                ids = hot[rel.name.split("_seg_")[0]]
                if ids.intersection(a["frame_ids"]):
                    raise ValueError("HOT3D frames repeated")
                ids.update(a["frame_ids"])
            reverse = cache / "reverse" / rel
            rev = None
            if reverse.exists():
                with np.load(reverse) as p:
                    rev = dict(p)
            with np.load(abc[2]) as raw:
                actual = from_predictions(a, b, raw, rev)
            with np.load(folder / rel.relative_to("test")) as saved, np.load(
                abc[0].with_suffix(".ref.npz")
            ) as ref:
                check_pair(saved, ref)
                if h != str(ref["video_sha256"]):
                    raise ValueError("cache changed")
                for k, val in actual.items():
                    if np.asarray(val).dtype.kind == "f":
                        np.testing.assert_allclose(val, saved[k], rtol=0, atol=1e-7)
                    else:
                        np.testing.assert_array_equal(val, saved[k])
                close_dict(summary([measure(saved, ref)]), row["fusion"])
                clips += 1
                frames += len(saved["valid"])
                for key, value in row["tracking"].items():
                    totals[key] = totals.get(key, 0) + value
        print(group, count, "windows", frames - before, "frames")
    if example:
        with np.load(
            out / "pilot/EgoDex/assemble_disassemble_furniture_bench_lamp__20.npz"
        ) as expected, np.load(example) as pose:
            verify("tracking v2", expected, example)
            for key in ("added", "switched", "backward_used", "reverse_switched"):
                np.testing.assert_array_equal(expected[key], pose[key])
    print("Verified", clips, "windows", frames, "frames", totals)
    (out / "verification.json").write_text(
        json.dumps(
            dict(
                clips=clips,
                frames=frames,
                tracking=totals,
                example_checked=example is not None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/v2"))
    cli.add_argument("--example", type=Path)
    args = cli.parse_args()
    validate(args.out, args.example)
