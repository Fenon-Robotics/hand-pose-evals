"""Paired event outcomes using the pinned Fenon event definition."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial

import ehle_wearer as events
import numpy as np
from ehle.data import load_metadata
from ehle.predictions import load_system

events.ROOT = "data/ehle"


def score(meta, other="recovered"):
    out = []
    for folder in ("runs/vidihand2", f"runs/{other}"):
        out.append(
            events.one_clip((meta, folder, load_system(folder)["score_threshold"]))
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--other", choices=("recovered", "egohand"), default="recovered"
    )
    other = parser.parse_args().other
    meta = load_metadata(events.ROOT)
    if len(meta) != 3600:
        raise ValueError("expected all clips")
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(partial(score, other=other), meta.values(), chunksize=16))
    report = {}
    sessions = {}
    pairs = Counter()
    outcomes = {}
    for a, b in data:
        assert a[0] == b[0] and set(a[3]) == set(b[3])
        for key, left in a[3].items():
            right = b[3][key]
            outcomes[key] = [a[0], left, right]
            pairs[left + " to " + right] += 1
            sessions.setdefault(a[0], []).append(
                int(right == "kept") - int(left == "kept")
            )
    for name, rows in zip(("baseline", other), zip(*data)):
        speed = np.sum([r[1] for r in rows], axis=0)
        report[name] = {
            "events": dict(sum((Counter(r[2]) for r in rows), Counter())),
            "speed_bins": [
                {"n": int(n), "recall": f / n, "wrong_side": int(w)}
                for n, f, w in speed
            ],
        }
    changes = np.array([[sum(s), len(s)] for s in sessions.values()])
    boot = changes[
        np.random.default_rng(123).integers(len(changes), size=(5000, len(changes)))
    ].sum(1)
    report.update(
        sessions=len(sessions),
        transitions=dict(pairs),
        delta_kept_pp_ci95=np.percentile(
            100 * boot[:, 0] / boot[:, 1], [2.5, 97.5]
        ).tolist(),
    )
    print(json.dumps(report, indent=2))
    Path(
        "runs/events.json" if other == "recovered" else "runs/nv_events.json"
    ).write_text(json.dumps(dict(report, detail=outcomes), indent=2))
