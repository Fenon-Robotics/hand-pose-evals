"""Score the union of two disjoint EHLE cohorts with the release evaluator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from ehle_fusion import ROOT, evaluate, sample, load_metadata


def combined():
    out = Path("runs/ehle_combined")
    out.mkdir(exist_ok=True)
    cohorts = {"challenge": sample(), "panel": sample(True)}
    ids = sum(cohorts.values(), [])
    meta = load_metadata(ROOT)
    if len(ids) != 12 or len({meta[c]["session"] for c in ids}) != 12:
        raise ValueError("duplicate EHLE session")
    for model in ("previous", "fusion", "vidihand2"):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            if model == "vidihand2":
                dest = Path("runs/vidihand2")
            else:
                settings = None
                for cohort, clips in cohorts.items():
                    f = Path("runs") / cohort / ("official_" + model)
                    config = json.loads((f / "system.json").read_text())
                    if settings is not None and config != settings:
                        raise ValueError("system settings differ")
                    settings = config
                    for cid in clips:
                        path = f / (cid + ".json")
                        (dest / path.name).symlink_to(path.resolve(strict=True))
                (dest / "system.json").write_text(json.dumps(settings))
            result = evaluate(str(ROOT), str(dest), clip_ids=ids, workers=2, n_boot=0)
            row = result["views"]["left"]["groups"]["all"]
            if row["frames_missing"] or row["clips_missing"] or row["frames"] != 1212:
                raise ValueError("incomplete predictions")
            (out / (model + ".json")).write_text(json.dumps(result, indent=2))
            print(
                model,
                {
                    k: row[k]
                    for k in (
                        "wearer_recall",
                        "wearer_ap50",
                        "side_error",
                        "kp_recall@0.1",
                        "side_flips_per_100",
                    )
                },
            )


if __name__ == "__main__":
    combined()
