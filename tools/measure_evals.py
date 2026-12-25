"""Collect FenHands article data from a completed evaluation and the EHLE scorer."""

import json
import math
import sys
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EHLE"))

from shape_groups import groups as shape_groups
from ehle.data import load_metadata, load_clip
from ehle.metrics import score_clip_view
from ehle.predictions import load_system, load_clip_predictions


def measure(run):
    def read(name):
        return json.loads((run / (name + ".json")).read_text())

    report = read("ehle/fusion")
    groups = report["views"]["left"]["groups"]
    data = ROOT / "data/ehle"
    meta = load_metadata(data)
    folder = run / "ehle/fusion"
    system = load_system(folder)
    clips = {}
    bins = [[0, 0, 0] for _ in range(4)]
    for path in sorted(folder.glob("*.json")):
        cid = path.stem
        if cid == "system":
            continue
        clip = load_clip(data, meta[cid])
        predictions = load_clip_predictions(folder, cid)
        result = score_clip_view(clip, predictions, "left", system)
        counts = result.counts
        assert counts["W_matched"] == counts["side_n"]
        clips[cid] = [int(counts[k]) for k in ("W", "W_matched", "side_ok")]
        # Same wearer track, adjacent reviewed frames. Use the later detection.
        boxes = {}
        for i, frame in enumerate(clip.refs["left"]):
            for g in frame:
                if g.role == "W":
                    x, y, u, v = g.box
                    boxes[i, g.track] = (
                        (x + u) / 2,
                        (y + v) / 2,
                        math.hypot(u - x, v - y),
                    )
        for tid, track in result.tracks.items():
            for before, after in zip(track, track[1:]):
                j, prev_side = before[:2]
                i, side, hit, pred, _ = after
                if j + 1 != i or prev_side != side:
                    continue
                dt = (clip.reviewed_frames[i] - clip.reviewed_frames[j]) / clip.meta[
                    "fps"
                ]
                x, y, d = boxes[j, tid]
                u, v, e = boxes[i, tid]
                speed = 2 * math.hypot(u - x, v - y) / ((d + e) * dt)
                row = bins[bisect_right([0.5, 1.5, 3], speed)]
                row[0] += 1
                row[1] += int(hit)
                row[2] += int(hit and side == pred)
    assert len(clips) == groups["all"]["clips"]
    assert sum(c[0] for c in clips.values()) == groups["all"]["wearer_boxes"]
    summary = read("summary")
    delays = [
        v["delay_ms"]
        for v in report["post_event"].values()
        if v["first_eligible"] is not None
    ]
    keys = [
        "clips",
        "wearer_boxes",
        "wearer_recall",
        "partly_hidden_recall",
        "side_error",
        "side_flips_per_100",
        "kp_recall@0.1",
    ]
    conditions = {}
    for name in (
        "all",
        "crossing",
        "hand_overlap",
        "hand_object",
        "bystander",
        "fast_motion",
    ):
        group = groups[name if name == "all" else "condition=" + name]
        assert group["side_output_coverage"] == 1
        conditions[name] = {k: group[k] for k in keys}
    return dict(
        shape_groups=shape_groups(summary),
        jitter={
            ds: v["fusion"]["jitter_mm_frame2"]
            for ds, v in summary["sets"].items()
            if "/" not in ds
        },
        frames=summary["frames"],
        windows=len(summary["clips"]),
        clips=clips,
        speed=bins,
        conditions=conditions,
        recovery=[
            len(delays),
            sum(t is not None for t in delays),
            sum(t is not None and t <= 250 for t in delays),
        ],
        stress=read("validation")["stress"]["totals"],
        studio={
            k: summary["sets"][k + "/GigaHands"]["fusion"]["mpjpe_mm"]
            for k in ("pilot", "studio")
        },
    )
