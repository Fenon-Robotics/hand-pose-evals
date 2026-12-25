"""Independent EHLE challenge, selected by reviewed conditions and session."""

from pathlib import Path
from ehle_fusion import load_metadata, ROOT, prepare, sample
import random, json


def selection():
    meta = load_metadata(ROOT)
    seen = {meta[c]["session"] for c in sample() + sample(True)}
    rng = random.Random(6972)
    chosen = {}
    for condition in [
        "crossing",
        "crossing",
        "hand_overlap",
        "hand_overlap",
        "fast_motion",
        "bystander",
        "no_hands",
        "low_quality",
    ]:
        pool = sorted(
            c
            for c, m in meta.items()
            if m["source"] == "xperience10m"
            and m["session"] not in seen
            and condition in m["conditions"]
            and m["keypoints_final"]
            and m["sampled_condition"] == condition
        )
        c = rng.choice(pool)
        seen.add(meta[c]["session"])
        chosen[c] = condition
    return chosen


if __name__ == "__main__":
    ids = selection()
    Path("runs/holdout_ids.json").write_text(json.dumps(ids, indent=2))
    prepare(ids=ids, folder=Path("data/holdout/EHLE"))
