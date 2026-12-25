"""Run the calibrated depth variant on saved predictions or on one CLI clip."""

import argparse, json
from pathlib import Path
import numpy as np
from depth_guard import guarded
from benchmark_v2 import COUNTS, old_run
from score import measure, summary
from evaluate_fusion import comparison
from tracks import project
from verify_fusion import close_dict


def adjust_one(p, q, params):
    if str(q["video_sha256"]) in params["training_hashes"]:
        raise ValueError("training video in validation")
    out = guarded(p, q, params)
    np.testing.assert_allclose(
        project(out["xyz"], out["K"]), q["xy"], rtol=1e-7, atol=1e-6
    )
    return out


def evaluate(root, output, forward_depth=False):
    output.mkdir(exist_ok=False, parents=True)
    pooled = {}
    grouped = {}
    records = {}
    depth = dict(np.load("depth_guard.npz"))
    if forward_depth:
        depth["gain"] = np.zeros_like(depth["gain"])
    if set(depth["training_hashes"]) != set(np.load("fusion.npz")["training_hashes"]):
        raise ValueError("different training samples")
    for group, n in COUNTS.items():
        cache, old = old_run(group)
        folder = root / group
        results = json.loads((folder / "summary.json").read_text())
        if len(results["clips"]) != n:
            raise ValueError("incomplete cache")
        for name, row in results["clips"].items():
            rel = Path(name).relative_to("test")
            dest = output / group / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            ds = rel.parent.name
            with np.load(old / rel) as p, np.load(folder / rel) as q, np.load(
                (cache / "pilot" / name).with_suffix(".ref.npz")
            ) as ref:
                y = adjust_one(p, q, depth)
                np.savez_compressed(dest, **y)
                # Boxes, scores, side, projected joint coordinates and validity are unchanged.
                for k in ("box", "xy", "surface_box", "valid", "score"):
                    np.testing.assert_array_equal(y[k], q[k])
                if ds == "EHLE":
                    np.testing.assert_array_equal(y["xyz"], q["xyz"])
                    continue
                entry = records[f"{group}/{rel}"] = {}
                for label, pred in (("v1", p), ("previous", q), ("fusion", y)):
                    item = measure(pred, ref)
                    entry[label] = summary([item])
                    if label == "previous":
                        close_dict(entry[label], row["fusion"])
                    for key, data in [(ds, pooled), (group + "/" + ds, grouped)]:
                        data.setdefault(key, {}).setdefault(label, []).append(item)
                for field in ("matched", "references", "pck2d", "box_ap50"):
                    if entry["fusion"][field] != entry["previous"][field]:
                        raise ValueError("support or projection changed")
    report = dict(gain=depth["gain"].tolist(), clips=records, sets={})
    for name, methods in {**pooled, **grouped}.items():
        row = report["sets"][name] = {
            key: summary(values) for key, values in methods.items()
        }
        row["vs_v2"] = comparison(methods, "previous")
        print(
            name,
            *[
                round(row[label]["mpjpe_mm"], 3)
                for label in ("v1", "previous", "fusion")
            ],
            flush=True,
        )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, default=Path("runs/v2"))
    cli.add_argument("--out", type=Path, default=Path("runs/guarded"))
    cli.add_argument("--clip", nargs=3, type=Path, metavar=("V1", "V2", "OUTPUT"))
    cli.add_argument("--forward-depth", action="store_true")
    args = cli.parse_args()
    if args.clip:
        v1, v2, dst = args.clip
        with np.load(v1) as a, np.load(v2) as b, np.load("depth_guard.npz") as params:
            # Ordinary inference can be used on any supplied video.
            weights = dict(params)
            if args.forward_depth:
                weights["gain"] = np.zeros_like(weights["gain"])
            result = guarded(a, b, weights)
        with dst.open("xb") as f:
            np.savez_compressed(f, **result)
    else:
        evaluate(args.input, args.out, args.forward_depth)
