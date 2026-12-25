"""Pool matched hands and AP rows across all 3D cohorts. Run a separate local 21-joint check."""

from pathlib import Path
import argparse, json
import numpy as np
from benchmark_v2 import COUNTS, old_run
from evaluate_fusion import comparison, common_errors
from score import measure, summary
from tracks import boxes, project
from FAH.bench.common import match_hands, hand_metrics
from blend import check_pair


def score_21(p, r):
    target = r["gt"]
    bb = boxes(project(target, r["K"]), 0)
    errors = []
    side = 0
    for i in range(len(target)):
        truth = [dict(bbox=bb[i, j], side=j) for j in range(2) if r["mask"][i, j]]
        guesses = [
            dict(bbox=p["box"][i, j], side=j) for j in range(2) if p["valid"][i, j]
        ]
        for t, q in match_hands(guesses, truth)[0]:
            if q is None:
                continue
            s = guesses[q]["side"]
            u = truth[t]["side"]
            side += int(s == u)
            errors.append(float(hand_metrics(p["xyz"][i, s], target[i, u])["pa_mpjpe"]))
    return errors, side


def pooled(root, groups):
    parts = {}
    direct = {}
    for group in groups:
        cache, old = old_run(group)
        folder = root / group
        for f in sorted(folder.glob("*/*.npz")):
            ds = f.parent.name
            if ds == "EHLE":
                continue
            rel = f.relative_to(folder)
            ref = (cache / "pilot/test" / rel).with_suffix(".ref.npz")
            with np.load(f) as current, np.load(old / rel) as before, np.load(ref) as r:
                poses = {"previous": before, "fusion": current}
                masks = {}
                for key, p in poses.items():
                    check_pair(p, r)
                    masks[key] = np.empty_like(p["valid"])
                    measured = measure(p, r, match_out=masks[key])
                    parts.setdefault(ds, {}).setdefault(key, []).append(measured)
                    if ds == "HOT3D":
                        errors, correct = score_21(p, r)
                        rec = direct.setdefault(
                            key, dict(errors=[], correct=0, total=0)
                        )
                        rec["errors"].extend(errors)
                        rec["correct"] += correct
                        rec["total"] += int(r["mask"].sum())
                parts[ds].setdefault("shared", []).append(
                    common_errors(poses, masks, r["gt"])["previous"]
                )
    result = {}
    for key, record in direct.items():
        errors = record.pop("errors")
        record.update(matched=len(errors), pa21=float(np.mean(errors)))
    for ds, methods in parts.items():
        shared = methods.pop("shared")
        n = sum(t["hands"] for t in shared)
        row = result[ds] = dict(
            clips=len(shared), vs_previous=comparison(methods, "previous"), shared=n
        )
        for name, items in methods.items():
            row[name] = summary(items)
            row[name]["shared_mpjpe_mm"] = (
                sum(t[name] for t in shared) / (19 * n) if n else None
            )
            row[name]["box_matches"] = sum(
                tp for _, detections in items for _, tp in detections
            )
            print(
                ds,
                name,
                *(
                    round(row[name][k], 4)
                    for k in [
                        "recall",
                        "mpjpe_mm",
                        "pa_mpjpe_mm",
                        "pck20",
                        "pck2d",
                        "box_ap50",
                    ]
                )
            )
    print("Local HOT3D shape check", direct)
    return dict(sets=result, local_21=direct)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/v2"))
    cli.add_argument("groups", nargs="*")
    args = cli.parse_args()
    result = pooled(args.out, args.groups or COUNTS)
    (args.out / ("partial.json" if args.groups else "pooled.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
