"""Stress the association code independently from the EHLE evaluation."""

from pathlib import Path
import argparse, json
import numpy as np
from benchmark_v3 import (
    load,
    old_run,
    calibrated,
    write,
    ROOT,
    load_metadata,
    load_clip,
    load_system,
    load_clip_predictions,
    score_clip_view,
    check_pair,
)
from contact_tracking import track
from nv_verify import verify
from studio_pose import simulate, predict, margin_diagnostic
from score import measure, summary
from evaluate_fusion import digest


def common_pairs(out):
    meta = load_metadata(ROOT)
    rows = {}
    systems = [out / "ehle" / k for k in ("previous", "fusion")]
    for f in sorted(systems[0].glob("*.json")):
        c = f.stem
        if c == "system":
            continue
        clip = load_clip(ROOT, meta[c])
        records = []
        for folder in systems:
            tracks = score_clip_view(
                clip, load_clip_predictions(folder, c), "left", load_system(folder)
            ).tracks
            obs = {}
            for tid, tracklet in tracks.items():
                for i, s, ok, d, _ in tracklet:
                    if ok and d in ("L", "R"):
                        obs[tid, s, i] = d
            records.append(obs)
        # Consecutive reviewed frames, same reference, both methods matched both endpoints.
        shared = records[0].keys() & records[1].keys()
        for group in ["all"] + meta[c]["conditions"]:
            r = rows.setdefault(group, dict(pairs=0, before=0, after=0))
            for tid, s, i in shared:
                if (tid, s, i - 1) not in shared:
                    continue
                r["pairs"] += 1
                for k, d in zip(("before", "after"), records):
                    r[k] += int(d[tid, s, i] != d[tid, s, i - 1])
    return rows


def failures(out):
    tests = []
    for src in sorted((out / "previous").glob("*/*/*.npz")):
        group, ds, name = src.relative_to(out / "previous").parts
        if ds not in ("EgoDex", "HOT3D"):
            continue
        p = load(src)
        v = p["valid"]
        cache = old_run(group)[0]
        ob = load(Path("runs/observations", group, ds, name))
        b = calibrated(load(cache / "nv_pilot/test" / ds / name), "nv_residual.npz")
        c = load(cache / "fah_pilot/test" / ds / name)
        ref = load((cache / "pilot/test" / ds / name).with_suffix(".ref.npz"))
        check_pair(p, ref)
        valid = np.flatnonzero(
            np.convolve(v.all(1).astype(int), np.ones(7), mode="same") == 7
        )
        if not len(valid):
            continue
        palm = p["xy"][:, :, [0, 5, 9, 13, 17]].mean(2)
        distance = np.linalg.norm(palm[:, 0] - palm[:, 1], axis=1)
        i = valid[distance[valid].argmin()]
        segment = np.arange(i - 1, i + 2)
        q = {k: a.copy() for k, a in p.items()}
        for k in ["xyz", "xy", "score", "surface_box", "box", "valid"]:
            q[k][segment] = q[k][segment, ::-1]
        z = track(q, ob, [b, c])
        row = dict(
            clip=name,
            time=int(i),
            swaps_fixed=int(z["reassociated"][segment].sum()),
            incorrect=int(z["reassociated"].sum() - z["reassociated"][segment].sum()),
            gaps=6,
            repaired=0,
            eligible=0,
            within_20=0,
            joints=0,
        )
        for s in (0, 1):
            q = {k: a.copy() for k, a in p.items()}
            for k in ["xyz", "xy", "score", "surface_box", "box", "valid"]:
                q[k][segment, s] = 0
            z = track(q, ob, [b, c])
            row["repaired"] += int(z["bridged"][segment, s].sum())
            for j in segment:
                if not ref["mask"][j, s]:
                    continue
                row["eligible"] += 1
                row["joints"] += 19
                if z["bridged"][j, s]:
                    e = np.linalg.norm(ref["gt"][j, s, 2:] - z["xyz"][j, s, 2:], axis=1)
                    row["within_20"] += int((e <= 0.02).sum())
        tests.append(row)
    return dict(
        clips=tests,
        totals={
            k: sum(t[k] for t in tests) for k in tests[0] if k not in ("clip", "time")
        },
    )


def calibration():
    stats = {}
    for label, sets in [
        ("calibration", ["train", "extra"]),
        ("six_other_subjects", ["test"]),
    ]:
        vals = [[], []]
        for split in sets:
            for f in sorted(Path("runs/views", split).glob("*.npz")):
                r = load(
                    Path(
                        "runs/giga_fit/input",
                        split,
                        "External",
                        f.with_suffix(".ref.npz").name,
                    )
                )
                raw = load(Path("runs/giga_fit/poses", split, f.name))
                aug = load(f)
                check_pair(raw, r)
                q = predict(simulate(raw), raw, aug, load("studio_pose.npz"))
                for j, model in enumerate((q, margin_diagnostic(q, raw, aug))):
                    vals[j].append(measure(model, r))
        if len(vals[0]) != (36 if label == "calibration" else 6):
            raise ValueError("missing camera observations")
        stats[label] = [summary(v)["box_ap50"] for v in vals]
    return stats


def run(out):
    report = json.loads((out / "summary.json").read_text())
    for f, h in report["hashes"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    assert len(report["clips"]) == 78 and report["frames"] == 5603
    tests = failures(out)
    common = common_pairs(out)
    print("stress", len(tests["clips"]), tests["totals"])
    print("matched pairs", {k: common[k] for k in ["all", "crossing", "hand_overlap"]})
    evidence = calibration()
    print("AP calibrations", evidence)
    examples = []
    for suffix, rel in [
        ("", "events/EHLE/d07cb52f.npz"),
        ("_studio", "studio/GigaHands/p047-folder.npz"),
    ]:
        src = Path("runs/v3" + suffix + "_example.npz")
        if not src.exists():
            continue
        expected = load(out / "fusion" / rel)
        actual = load(src)
        verify(rel, expected, src)
        for key in ("surface_box", "xy", "score"):
            np.testing.assert_allclose(
                actual[key], expected[key], rtol=1.0e-5, atol=1.0e-3
            )
        examples.append(rel)
    write(
        out / "validation.json",
        dict(stress=tests, common_pairs=common, edge_ap=evidence, cli=examples),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path, nargs="?", default=Path("runs/v3"))
    run(cli.parse_args().directory)
