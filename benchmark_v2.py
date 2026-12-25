"""Paired rerun using frozen raw predictions, fresh reverse passes and the public EHLE scorer."""

from pathlib import Path
import json
import argparse
import numpy as np
from ehle.data import load_metadata, load_clip
from ehle.evaluate import evaluate as evaluate_boxes
from ehle.metrics import score_clip_view
from ehle.predictions import check_run, load_system, load_clip_predictions
from ehle_fusion import sample, ROOT
from holdout import selection
from ehle_recovery import latency
from tracks import boxes
from evaluate_fusion import evaluate, digest
from verify_fusion import close_dict
from blend import check_pair

COUNTS = dict(pilot=24, fresh=9, challenge=4, panel=8, holdout=8, studio=10, motion=7)


def old_run(group):
    if group == "pilot":
        return Path("runs"), Path("runs/fusion_scaled")
    folder = Path("runs") / group
    return folder, folder / "fusion"


def compare(group, base):
    cache, original = old_run(group)
    dest = base / group
    old = json.loads((original / "summary.json").read_text())
    if dest.exists():
        result = json.loads((dest / "summary.json").read_text())
        for f, h in result["hashes"].items():
            if digest(Path(f)) != h:
                raise ValueError(f"changed input {f}, use new output folder")
    else:
        result = evaluate(cache, dest, v2=True)
    if (
        set(old["clips"]) != set(result["clips"])
        or len(result["clips"]) != COUNTS[group]
    ):
        raise ValueError("unexpected benchmark sample")
    for name, row in result["clips"].items():
        prior = old["clips"][name]
        if row["video_sha256"] != prior["video_sha256"]:
            raise ValueError("reference video changed")
        close_dict(prior["fusion"], row["previous"])
        relative = Path(name).relative_to("test")
        with np.load(original / relative) as v1, np.load(dest / relative) as v2:
            check_pair(v1, v2)
            for f in ("xyz", "xy", "box", "surface_box", "score"):
                if not np.isfinite(v2[f]).all():
                    raise ValueError("nonfinite prediction")
            if (v2["xyz"][~v2["valid"]] != 0).any():
                raise ValueError("invalid padding")
    for ds, m in result["sets"].items():
        if ds == "EHLE":
            continue
        for method in ["previous", "fusion"]:
            print(
                group,
                ds,
                method,
                *(
                    round(m[method][k], 4)
                    for k in (
                        "recall",
                        "mpjpe_mm",
                        "pa_mpjpe_mm",
                        "box_ap50",
                        "pck2d",
                        "pck20",
                        "jitter_mm_frame2",
                    )
                ),
                flush=True,
            )
    return {row["video_sha256"] for row in result["clips"].values()}


def export(src, dest, cid, physical):
    with np.load(src) as p:
        xy = p["xy"]
        bb = p["surface_box"] if physical else boxes(xy)
        frames = []
        for i, frame in enumerate(p["frame_ids"]):
            hands = [
                dict(
                    score=float(p["score"][i, s]),
                    side=side,
                    track_id=side[0].upper(),
                    kp2d=xy[i, s].tolist(),
                    box=bb[i, s].tolist(),
                )
                for s, side in enumerate(("left", "right"))
                if p["valid"][i, s]
            ]
            frames.append(dict(frame=int(frame), hands=hands))
    (dest / (cid + ".json")).write_text(
        json.dumps(dict(clip_id=cid, left=frames), allow_nan=False)
    )


def ehle(base, include_new=True):
    cohorts = {"challenge": sample(), "panel": sample(True)}
    more = list(selection()) if include_new else []
    old = sum(cohorts.values(), [])
    if more:
        cohorts["holdout"] = more
    ids = old + more
    meta = load_metadata(ROOT)
    if len({meta[c]["session"] for c in ids}) != len(ids):
        raise ValueError("duplicate session")
    clips = {c: load_clip(ROOT, meta[c]) for c in ids}
    bucket = base / ("ehle" if more else "early_ehle")
    extra = {"original": old}
    if more:
        extra["holdout"] = more
    for method in ("v1", "v2_fixed_margin", "v2"):
        dest = bucket / method
        dest.mkdir(exist_ok=True, parents=True)
        physical = method == "v2"
        system = dict(
            name=method,
            score_threshold=0.05,
            outputs=dict(
                score=True, side=True, owner="wearer_only", track_id=True, kp2d=True
            ),
            box_source=(
                "projected joint disks, transverse wrist and 3.5% padding"
                if physical
                else "projected joints + 15% padding"
            ),
        )
        (dest / "system.json").write_text(json.dumps(system))
        for group, keys in cohorts.items():
            for cid in keys:
                folder = old_run(group)[1] if method == "v1" else base / group
                export(folder / "EHLE" / (cid + ".npz"), dest, cid, physical)
        issues = check_run(
            dest, clips, {cid: c.reviewed_frames for cid, c in clips.items()}
        )
        if issues:
            raise ValueError(issues[:5])
        result = evaluate_boxes(
            str(ROOT), str(dest), clip_ids=ids, n_boot=0, workers=2, extra_groups=extra
        )
        rows = result["views"]["left"]["groups"]
        if rows["all"]["frames"] != 101 * len(ids) or rows["all"]["frames_missing"]:
            raise ValueError("missing EHLE frames")
        if method == "v1":
            reference = json.loads(Path("runs/ehle_combined/fusion.json").read_text())[
                "views"
            ]["left"]["groups"]["all"]
            close_dict(reference, rows["original"])
        details = {}
        for cid, clip in clips.items():
            preds = load_clip_predictions(dest, cid)
            tracks = score_clip_view(clip, preds, "left", load_system(dest)).tracks
            for idx, observations in tracks.items():
                x = latency(
                    observations,
                    clip.meta["event_window"],
                    clip.reviewed_frames,
                    clip.meta["fps"],
                )
                if x is not None:
                    details[f"{cid}/{idx}"] = x
        result["post_event"] = details
        (bucket / (method + ".json")).write_text(json.dumps(result, indent=2))
        for key in [
            "all",
            "original",
            "holdout",
            "condition=crossing",
            "condition=hand_overlap",
            "condition=bystander",
            "condition=fast_motion",
        ]:
            if key in rows:
                print(
                    method,
                    key,
                    *(
                        round(rows[key][k], 4) if rows[key][k] != None else "-"
                        for k in [
                            "wearer_recall",
                            "wearer_ap50",
                            "kp_recall@0.1",
                            "side_error",
                            "side_flips_per_100",
                        ]
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/v2"))
    cli.add_argument("groups", nargs="*")
    args = cli.parse_args()
    groups = args.groups or list(COUNTS)
    seen = set()
    for group in groups:
        ids = compare(group, args.out)
        if seen & ids or len(ids) != COUNTS[group]:
            raise ValueError("repeated decoded frames")
        seen.update(ids)
    if {"challenge", "panel"} <= set(groups):
        ehle(args.out, "holdout" in groups)
