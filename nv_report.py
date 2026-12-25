"""Validate the paired pilot and print Markdown tables for NV_RESULTS.md."""

import hashlib
import json
from pathlib import Path

import numpy as np


def load(name):
    return json.loads(Path("runs", name + ".json").read_text())


def show(value, percent=False):
    if value is None:
        return "—"
    return f"{value * 100 if percent else value:.2f}"


def main():
    ensemble = load("blend")
    old = load("comparison/summary")
    new = load("nv_comparison/summary")
    for report, weights in [(old, "residual.npz"), (new, "nv_residual.npz")]:
        if (
            hashlib.sha256(Path(weights).read_bytes()).hexdigest()
            != report["checkpoint_sha256"]
        ):
            raise ValueError("wrong checkpoint")
    print(
        "| Dataset | Model | Matched / eligible | Recall % | MPJPE mm | PA-MPJPE mm | PCK20 % | 2D PCK % | AP50 % | Jitter |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, count in [
        ("EgoDex", 10),
        ("HOT3D", 6),
        ("InterHand2.6M", 3),
        ("GigaHands", 5),
    ]:
        before = old["sets"][ds]
        after = new["sets"][ds]
        hashes = lambda entry: {k: v["video_sha256"] for k, v in entry["clips"].items()}
        if len(after["clips"]) != count or hashes(before) != hashes(after):
            raise ValueError("missing or unpaired clips")
        methods = ensemble[ds]
        if (
            before["candidate"] != methods["vidi"]
            or after["candidate"] != methods["egohand"]
        ):
            raise ValueError("model scores do not match independent evaluation")
        for name, row in [
            ("EgoHand", after["baseline"]),
            ("EgoHand calibrated", methods["egohand"]),
            ("ViDiHand2 calibrated", methods["vidi"]),
            ("Blend", methods["blend"]),
        ]:
            values = [ds, name, f"{row['matched']} / {row['references']}"]
            for k in (
                "recall",
                "mpjpe_mm",
                "pa_mpjpe_mm",
                "pck20",
                "pck2d",
                "box_ap50",
                "jitter_mm_frame2",
            ):
                values.append(
                    show(row[k], k in ("recall", "pck20", "pck2d", "box_ap50"))
                )
            print("| " + " | ".join(values) + " |")
    print()
    print(
        "| Release | Recall % | Precision % | Keypoint recall % | Side error % | Flips / 100 | Fast recall % | Kept | Taken | Lost |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    events = load("nv_events")
    for system, prefix in [("baseline", "baseline"), ("egohand", "nv")]:
        report = load(prefix + "_ehle")
        row = report["views"]["left"]["groups"]["all"]
        if row["clips"] != 3600 or row["frames_missing"] or row["clips_missing"]:
            raise ValueError("incomplete EHLE results")
        speed = events[system]["speed_bins"][-1]
        outcomes = events[system]["events"]
        values = [report["system"]["name"]] + [
            show(row[k], True)
            for k in ("wearer_recall", "precision", "kp_recall@0.1", "side_error")
        ]
        values += [show(row["side_flips_per_100"]), show(speed["recall"], True)]
        values += [str(outcomes[k]) for k in ("kept", "taken", "lost")]
        print("| " + " | ".join(values) + " |")


if __name__ == "__main__":
    main()
