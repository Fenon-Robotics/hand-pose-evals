"""Fixed additional EHLE sessions for a paired evaluation of frozen trackers."""

from pathlib import Path
import json, random
from holdout import selection
from ehle_fusion import ROOT, load_metadata, sample, prepare


def cohorts():
    return dict(challenge=sample(), panel=sample(True), holdout=list(selection()))


def additional():
    meta = load_metadata(ROOT)
    seen = {meta[c]["session"] for ids in cohorts().values() for c in ids}
    randomizer = random.Random(7304)
    chosen = {}
    for condition in (
        ["crossing"] * 3 + ["hand_overlap"] * 3 + ["hand_object", "gloves"]
    ):
        source = "ropedia" if condition in ("hand_object", "gloves") else "xperience10m"
        pool = sorted(
            c
            for c, m in meta.items()
            if m["source"] == source
            and condition in m["conditions"]
            and m["session"] not in seen
            and m["keypoints_final"]
            and m["sampled_condition"] == condition
        )
        c = randomizer.choice(pool)
        seen.add(meta[c]["session"])
        chosen[c] = condition
    return chosen


if __name__ == "__main__":
    ids = additional()
    print(ids, flush=True)
    Path("runs/events_ids.json").write_text(json.dumps(ids, indent=2))
    prepare(ids=ids, folder=Path("data/events/EHLE"))
