"""Rebuild and pair the v2 forward-depth and v3 trackers from identical image features."""

import argparse, json
from pathlib import Path
import numpy as np
from tracking_v3 import baseline, enhance, load, route
from blend import check_pair, files
from studio_pose import margin_diagnostic
from benchmark_v2 import (
    old_run,
    COUNTS,
    export,
    ROOT,
    load_metadata,
    load_clip,
    check_run,
    evaluate_boxes,
    score_clip_view,
    load_system,
    load_clip_predictions,
    latency,
)
from extra_tracking import cohorts, additional
from score import measure, summary
from evaluate_fusion import comparison, digest
from paired_ehle import compare, metrics
from verify_fusion import close_dict
from model import refine
from pool_v2 import score_21


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def calibrated(raw, checkpoint):
    return dict(refine(raw, load(checkpoint)), video_sha256=raw["video_sha256"])


def pair(group, name):
    root = old_run(group)[0]
    raw, nv, fah = [load(root / k / name) for k in ("pilot", "nv_pilot", "fah_pilot")]
    rev = root / "reverse" / name
    a = calibrated(raw, "residual.npz")
    b = calibrated(nv, "nv_residual.npz")
    base = baseline(a, b, fah, load(rev) if rev.exists() else None)
    rel = name.relative_to("test")
    previous = Path("runs/forward_depth", group, rel)
    if group != "events":
        saved = load(previous)
        check_pair(base, saved)
        for key in ("valid", "score", "xyz", "surface_box"):
            np.testing.assert_allclose(base[key], saved[key], rtol=1e-8, atol=1e-9)
    mode = route(base)
    more = None
    if mode == "contact":
        more = load(Path("runs/observations", group, rel))
    if mode == "views":
        more = load(Path("runs/views", group, name.name))
    new = enhance(base, b, fah, more)
    return base, new, margin_diagnostic(new, fah, more) if mode == "views" else None


def run(out, groups, only=None):
    train = set(load("studio_pose.npz")["training_hashes"]) | set(
        load("fusion.npz")["training_hashes"]
    )
    subjects = {int(x[1:]) for x in load("studio_pose.npz")["subjects"]}
    seen = set()
    parts = {}
    direct = {}
    detailed = {}
    sides = {}
    frames = 0
    for group, count in groups.items():
        root = old_run(group)[0] / "pilot"
        names = files(root, "test")
        if len(names) != count:
            raise ValueError("wrong cache size")
        for name in names:
            ds = name.parent.name
            if only and ds != only:
                continue
            p, q, exp = pair(group, name)
            digest_ = str(p["video_sha256"])
            if digest_ in seen | train:
                raise ValueError("repeated or training video")
            if ds == "GigaHands" and int(name.stem.split("-")[0][1:]) in subjects:
                raise ValueError("calibration subject")
            seen.add(digest_)
            frames += len(p["valid"])
            ref = load((root / name).with_suffix(".ref.npz"))
            check_pair(p, ref)
            check_pair(q, ref)
            rel = Path(group) / name.relative_to("test")
            record = detailed[str(rel)] = dict(
                sha256=digest_, route=route(p), frames=len(q["valid"])
            )
            for k in ("reassociated", "bridged", "box_update", "view_update"):
                if k in q:
                    record[k] = int(np.count_nonzero(q[k]))
            masks = {}
            outputs = {"previous": p, "fusion": q}
            if exp is not None:
                outputs["edge_experiment"] = exp
            for key, pred in outputs.items():
                if key != "edge_experiment":
                    dst = out / key / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(dst, **pred)
                if ds == "EHLE":
                    continue
                masks[key] = np.empty_like(p["valid"])
                item = measure(pred, ref, match_out=masks[key])
                record[key] = summary([item])
                for label in (ds, group + "/" + ds):
                    parts.setdefault(label, {}).setdefault(key, []).append(item)
                if ds == "HOT3D":
                    err, _ = score_21(pred, ref)
                    direct.setdefault(key, []).extend(err)
            if ds != "EHLE":
                shared = masks["previous"] & masks["fusion"]
                record["common"] = int(shared.sum())
                for key in ("previous", "fusion"):
                    d = outputs[key]["xyz"][shared][:, 2:] - ref["gt"][shared][:, 2:]
                    record[key]["common_sum"] = float(
                        1000 * np.linalg.norm(d, axis=-1).sum()
                    )
            if ds == "EHLE":
                sides[name.stem] = rel
        print(group, len(seen), frames, flush=True)
    pooled = {}
    for ds, d in parts.items():
        pooled[ds] = {k: summary(v) for k, v in d.items()}
        pooled[ds]["change"] = comparison(d, "previous")
        if "/" not in ds:
            subset = [r for n, r in detailed.items() if n.split("/")[1] == ds]
            pooled[ds]["common"] = n = sum(r["common"] for r in subset)
            for label in ("previous", "fusion"):
                pooled[ds][label]["common_mm"] = (
                    sum(r[label]["common_sum"] for r in subset) / (19 * n)
                    if n
                    else None
                )
            expected = json.loads(Path("runs/forward_depth/pooled.json").read_text())[
                "sets"
            ][ds]["fusion"]
            for k in (
                "matched",
                "references",
                "mpjpe_mm",
                "pa_mpjpe_mm",
                "box_ap50",
                "pck2d",
                "pck20",
            ):
                close_dict(expected[k], pooled[ds]["previous"][k])
            print(
                ds,
                *[
                    tuple(
                        round(m[k], 4)
                        for k in (
                            "mpjpe_mm",
                            "pa_mpjpe_mm",
                            "box_ap50",
                            "pck2d",
                            "pck20",
                        )
                    )
                    for m in (pooled[ds]["previous"], pooled[ds]["fusion"])
                ],
                flush=True
            )
    report = dict(
        frames=frames,
        clips=detailed,
        sets=pooled,
        pa21={k: float(np.mean(v)) for k, v in direct.items()},
        hashes={
            f: digest(Path(f))
            for f in [
                "contact_tracking.py",
                "tracking_v3.py",
                "studio_pose.py",
                "studio_pose.npz",
                "view_ensemble.py",
                "observed_boxes.py",
                "score.py",
                "benchmark_v3.py",
            ]
        },
    )
    write(out / "summary.json", report)
    if sides:
        official(out, sides)


def official(out, paths):
    ids = list(paths)
    meta = load_metadata(ROOT)
    if len({meta[c]["session"] for c in ids}) != len(ids):
        raise ValueError("duplicate session")
    clips = {c: load_clip(ROOT, meta[c]) for c in ids}
    extra = {
        "prior": [c for c, rel in paths.items() if rel.parts[0] != "events"],
        "new": [c for c, rel in paths.items() if rel.parts[0] == "events"],
    }
    extra = {k: v for k, v in extra.items() if v}
    if "new" in extra and set(extra["new"]) != set(additional()):
        raise ValueError("new clips changed")
    if set(extra["prior"]) != {c for cohort in cohorts().values() for c in cohort}:
        raise ValueError("incorrect prior sessions")
    obs = {c: [] for c in ids}
    for label in ("previous", "fusion"):
        dest = out / "ehle" / label
        dest.mkdir(parents=True, exist_ok=True)
        system = dict(
            name="v2 forward depth" if label == "previous" else "v3",
            score_threshold=0.05,
            outputs=dict(
                score=True, side=True, owner="wearer_only", track_id=True, kp2d=True
            ),
            views=["left"],
            temporal_context="offline, full clip",
            box_source=(
                "projected surface"
                if label == "previous"
                else "depth-aware surface and RT-DETR"
            ),
        )
        write(dest / "system.json", system)
        for cid, rel in paths.items():
            export(out / label / rel, dest, cid, True)
        issues = check_run(
            dest, clips, {cid: c.reviewed_frames for cid, c in clips.items()}
        )
        if issues:
            raise ValueError(issues[:4])
        result = evaluate_boxes(
            str(ROOT), str(dest), clip_ids=ids, n_boot=0, workers=2, extra_groups=extra
        )
        rows = result["views"]["left"]["groups"]
        if rows["all"]["frames_missing"] or rows["all"]["frames"] != sum(
            len(c.reviewed_frames) for c in clips.values()
        ):
            raise ValueError("incomplete reviewed frames")
        if label == "previous":
            old = json.loads(Path("runs/v2/ehle/v2.json").read_text())["views"]["left"][
                "groups"
            ]["all"]
            close_dict(old, rows["prior"])
        details = {}
        for cid, clip in clips.items():
            pred = load_clip_predictions(dest, cid)
            score = score_clip_view(clip, pred, "left", system)
            event = clip.meta["event_window"]
            ev = score_clip_view(clip, pred, "left", system, window=event)
            obs[cid].append([metrics(score.counts), metrics(ev.counts)])
            for idx, track in score.tracks.items():
                entry = latency(track, event, clip.reviewed_frames, clip.meta["fps"])
                if entry is not None:
                    details[cid + "/" + str(idx)] = entry
        result["post_event"] = details
        write(out / "ehle" / (label + ".json"), result)
        for group in (
            "prior",
            "new",
            "all",
            "condition=crossing",
            "condition=hand_overlap",
            "condition=hand_object",
            "condition=gloves",
        ):
            if group in rows:
                print(
                    label,
                    group,
                    *[
                        (
                            round(rows[group][k], 5)
                            if rows[group].get(k) is not None
                            else None
                        )
                        for k in (
                            "wearer_recall",
                            "wearer_ap50",
                            "kp_recall@0.1",
                            "partly_hidden_recall",
                            "side_error",
                            "side_flips_per_100",
                        )
                    ],
                    flush=True
                )
    paired = {}
    for key, cohort in dict(
        all=ids,
        **extra,
        **{
            k: [c for c in ids if k in meta[c]["conditions"]]
            for k in ["crossing", "hand_overlap", "hand_object", "gloves"]
        }
    ).items():
        if not cohort:
            continue
        samples = np.array([obs[c] for c in cohort])
        paired[key] = {}
        for i, window in enumerate(["full", "event"]):
            row = compare(samples[:, :, i])
            for val in row.values():
                val["previous"] = val.pop("v1")
                val["fusion"] = val.pop("v2")
            paired[key][window] = row
        paired[key]["counts"] = samples[:, :, 0].sum(0).tolist()
    write(out / "ehle/paired.json", paired)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("runs/v3"))
    cli.add_argument("--prior-only", action="store_true")
    cli.add_argument("--dataset", choices=["GigaHands", "EHLE"])
    a = cli.parse_args()
    groups = dict(COUNTS)
    if a.dataset == "GigaHands":
        groups = {k: groups[k] for k in ["pilot", "studio"]}
    elif not a.prior_only:
        groups["events"] = 8
    a.out.mkdir(parents=True, exist_ok=False)
    run(a.out, groups, a.dataset)
