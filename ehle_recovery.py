"""Post-event wearer track diagnostic, based on EHLE's one-to-one IoU matches."""

from pathlib import Path
import json
from statistics import median
from ehle.metrics import score_clip_view
from ehle.predictions import check_run, load_clip_predictions, load_system
from ehle_fusion import ROOT, load_metadata, load_clip, sample


def latency(observations, window, ids, fps):
    """Time to START of three successive correct, visible frames after an event."""
    start, end = window
    if not any(start <= i <= end for i, *_ in observations):
        return None
    post = {
        i: hit and side == label for i, label, hit, side, _ in observations if i > end
    }
    eligible = [i for i in sorted(post) if i + 1 in post and i + 2 in post]
    if not eligible:
        return None
    first = next((i for i in eligible if post[i] and post[i + 1] and post[i + 2]), None)
    return dict(
        first_eligible=eligible[0],
        first_correct=first,
        delay_ms=(
            1000 * (ids[first] - ids[eligible[0]]) / fps if first is not None else None
        ),
        correct=sum(post.values()),
        visible=len(post),
    )


def report(panel):
    base = Path("runs/panel" if panel else "runs/challenge")
    meta = load_metadata(ROOT)
    clips = {cid: load_clip(ROOT, meta[cid]) for cid in sample(panel)}
    out = {}
    for method in ["previous", "fusion"]:
        folder = base / ("official_" + method)
        issues = check_run(
            folder, clips, {cid: c.reviewed_frames for cid, c in clips.items()}
        )
        if issues:
            raise ValueError(issues[:5])
        system = load_system(folder)
        tracks = {}
        for cid, clip in clips.items():
            preds = load_clip_predictions(folder, cid)
            result = score_clip_view(clip, preds, "left", system)
            if result.counts["frames_missing"]:
                raise ValueError(cid)
            for track, rows in result.tracks.items():
                item = latency(
                    rows,
                    clip.meta["event_window"],
                    clip.reviewed_frames,
                    clip.meta["fps"],
                )
                if item is not None:
                    tracks[f"{cid}/{track}"] = item
        times = [r["delay_ms"] for r in tracks.values() if r["delay_ms"] is not None]
        stats = dict(
            eligible=len(tracks),
            recovered=len(times),
            within_250ms=sum(t <= 250 for t in times),
            median_ms=median(times) if times else None,
            correct=sum(x["correct"] for x in tracks.values()),
            visible=sum(x["visible"] for x in tracks.values()),
        )
        out[method] = dict(summary=stats, tracks=tracks)
        print(base, method, stats)
    if out["previous"]["tracks"].keys() != out["fusion"]["tracks"].keys():
        raise ValueError("different eligible reference tracks")
    (base / "recovery.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    for panel in (False, True):
        report(panel)
