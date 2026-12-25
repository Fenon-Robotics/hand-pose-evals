"""Paired resampling of independent EHLE sessions using official match counts."""

from pathlib import Path
import argparse, json
import numpy as np
from ehle.metrics import score_clip_view
from ehle.predictions import load_system, load_clip_predictions
from ehle_fusion import ROOT, sample, load_metadata, load_clip
from holdout import selection

KEYS = ("wearer_recall", "kp_recall@0.1", "side_error", "side_flips_per_100")


def metrics(count):
    return np.array(
        [
            [count["W_matched"], count["W"]],
            [count["kp_within@0.1"], count["kp_joints"]],
            [count["side_n"] - count["side_ok"], count["side_n"]],
            [count["flips"], count["flip_pairs"]],
        ],
        float,
    )


def compare(counts):
    # Input rows are sessions, then the two systems, then metrics and their denominators.
    ratios = lambda x: np.divide(
        x[..., 0] * 100,
        x[..., 1],
        out=np.full(x.shape[:-1], np.nan),
        where=x[..., 1] > 0,
    )
    totals = ratios(counts.sum(axis=0))
    idx = np.random.default_rng(9912).integers(len(counts), size=(10000, len(counts)))
    stats = ratios(counts[idx].sum(axis=1))
    changes = stats[:, 1] - stats[:, 0]
    result = {}
    for j, key in enumerate(KEYS):
        a, b = totals[:, j]
        if np.isfinite(a + b):
            valid = np.isfinite(changes[:, j])
            result[key] = dict(
                v1=a,
                v2=b,
                delta=b - a,
                ci95=(
                    np.percentile(changes[valid, j], [2.5, 97.5]).tolist()
                    if len(counts) >= 5 and valid.mean() > 0.95
                    else None
                ),
            )
    return result


def paired(folder):
    meta = load_metadata(ROOT)
    original = sample() + sample(True)
    new = list(selection())
    ids = original + new
    if len({meta[k]["session"] for k in ids}) != len(ids):
        raise ValueError("duplicate sessions")
    clips = {cid: load_clip(ROOT, meta[cid]) for cid in ids}
    scores = {}
    for cid, clip in clips.items():
        rows = []
        for method in ["v1", "v2"]:
            run = folder / method
            pred = load_clip_predictions(run, cid)
            conf = load_system(run)
            rows.append(
                [
                    metrics(score_clip_view(clip, pred, "left", conf, window=w).counts)
                    for w in (None, clip.meta["event_window"])
                ]
            )
        scores[cid] = np.array(rows)
    groups = dict(all=ids, holdout=new, original=original)
    for cond in ["crossing", "hand_overlap", "fast_motion", "bystander"]:
        groups[cond] = [cid for cid in ids if cond in meta[cid]["conditions"]]
    report = {}
    for label, cids in groups.items():
        observations = np.stack([scores[cid] for cid in cids])
        report[label] = dict(
            sessions=len(cids),
            full=compare(observations[:, :, 0]),
            event=compare(observations[:, :, 1]),
        )
    for method in ["v1", "v2"]:
        official = json.loads((folder / (method + ".json")).read_text())["views"][
            "left"
        ]["groups"]["all"]
        for name, record in report["all"]["full"].items():
            expected = official[name] * (1 if name == "side_flips_per_100" else 100)
            np.testing.assert_allclose(record[method], expected, atol=1e-8)
    (folder / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path, nargs="?", default=Path("runs/v2/ehle"))
    paired(cli.parse_args().directory)
