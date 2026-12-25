"""Create the pilot report from measured outputs only."""

import json
from pathlib import Path

import numpy as np

root = Path("runs")


def read(name):
    return json.loads((root / name).read_text())


def fmt(v, multiplier=1):
    return "—" if v is None else f"{v * multiplier:.2f}"


def report():
    scores = read("comparison/summary.json")
    rows = []
    ego = scores["sets"]["EgoDex"]
    wins = sum(
        c["candidate"]["mpjpe_mm"] < c["baseline"]["mpjpe_mm"]
        for c in ego["clips"].values()
        if c["candidate"]["matched"] and c["baseline"]["matched"]
    )
    with np.load("residual.npz") as w:
        train = json.loads(str(w["manifest"]))
    sets = [(name, entry) for name, entry in scores["sets"].items() if "clips" in entry]
    count = sum(len(e["clips"]) for _, e in sets)
    rows.extend(
        [
            "# Hand pose research results",
            "",
            "**No paired HART-21 result is available.** Humyn’s [published ranges](https://humynlabs.ai/humyn-hart-21) cover different slices. Its exact clips, native labels, scoring configuration and predictions were unavailable.",
            "",
            f"The calibration model used {sum(r['n'] for r in train.values()):,} matched hands from {len(train)} training clips. The evaluation below uses {count} separate clips and at most 81 consecutive frames each. All 3D rows compare the same decoded frames and calibration with and without the new model. The local baseline is the FP16 ViDiHand2 port.",
            "",
            f"On EgoDex, camera-space error improved on {wins} of {len(ego['clips'])} windows. Overall it changed from {fmt(ego['baseline']['mpjpe_mm'])} to {fmt(ego['candidate']['mpjpe_mm'])} mm. External-camera performance and coworker identity remain unresolved.",
            "",
            "## Camera-space results",
            "",
            "Lower errors are better. PCK20 counts missing hands as failures. MPJPE and PA-MPJPE exclude misses. Reported jitter measures the second difference of matched joints, in mm/frame².",
            "",
            "| Source | Method | Matched / eligible | Recall % | MPJPE mm | PA-MPJPE mm | PCK20 % | 2D PCK % | Box AP50 | Jitter |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, e in sets:
        for method in ["baseline", "candidate"]:
            r = e[method]
            fields = [
                name,
                method,
                f"{r['matched']} / {r['references']}",
                fmt(r["recall"], 100),
                fmt(r["mpjpe_mm"]),
                fmt(r["pa_mpjpe_mm"]),
                fmt(r["pck20"], 100),
                fmt(r["pck2d"], 100),
                f"{r['box_ap50']:.3f}",
                fmt(r["jitter_mm_frame2"]),
            ]
            rows.append("| " + " | ".join(fields) + " |")
    rows.extend(
        [
            "",
            "### Published HART-21 targets on different samples",
            "",
            "These are the [reported ranges](published.json) for the frozen system. They cannot be used to rank the models on this pilot. EHLE uses 2D keypoint recall. HOT3D excludes the separate FAH experiment.",
            "",
            "| Source | Clips | Recall % | MPJPE mm | PA-MPJPE mm | AP50 | 2D % | PCK20 % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, (clips, *values) in json.loads(Path("published.json").read_text())[
        "sets"
    ].items():
        fields = [name, str(clips)]
        for limits, scale in zip(values, (100, 1, 1, 1, 100, 100)):
            fields.append(
                "—"
                if limits is None
                else "–".join(f"{n * scale:g}" for n in dict.fromkeys(limits))
            )
        rows.append("| " + " | ".join(fields) + " |")
    rows.extend(["", "### Coverage and interpretation", ""])
    for name, e in sets:
        a, b = e["baseline"], e["candidate"]
        rows.append(
            f"- {name} used {len(e['clips'])} clips and {b['frames']} frames. The fallback supplied {b['recovered']} additional hand predictions."
        )
    rows.extend(
        [
            "",
            "EgoDex references are headset estimates. Better agreement may reflect calibration or annotation conventions. HOT3D uses fitted MANO joints from EgoHandBench. Humyn scores native landmarks in its main comparison. InterHand2.6M uses external views and fully annotated hands. GigaHands has a major reference discrepancy. The median reprojection gap between triangulated points and supplied 2D estimates varies from 7 to 767 pixels by clip and side. Treat it as an alignment investigation. Sample sizes are too small for a generalization claim.",
            "",
            "EgoStandard and Ego-Exo4D were unavailable. The full candidate has no official EHLE result. Neither a measured HART-21 comparison nor a seven-dataset win can be inferred from this pilot.",
            "",
            "## Separate EHLE tracking experiment",
            "",
            "Replayed the released ViDiHand2 predictions on the official left-view benchmark, full clip, IoU 0.5, reviewed keypoints. No fitting on these clips. The experiment added two-sided gap repair and confidence reranking to the released predictions only. It was rejected after AP50 regressed and identity outcomes stayed unchanged.",
            "",
            "| Condition | Wearer recall % | AP50 % | Side error % | Flips / 100 | Keypoint recall at 0.1 % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    if (root / "narrow/summary.json").exists():
        r = read("narrow/summary.json")["total"]
        rows[
            rows.index("## Separate EHLE tracking experiment") : rows.index(
                "## Separate EHLE tracking experiment"
            )
        ] = [
            "### External camera failure analysis",
            "",
            f"On the two-hand InterHand2.6M sequence, the frozen system missed every eligible hand under the side-and-wrist rule. After seeing this failure I tested the [supplemental detector alone](runs/narrow/summary.json) on the same three sequences. It reached {fmt(r['recall'], 100)}% recall but produced {fmt(r['mpjpe_mm'])} mm MPJPE and {fmt(r['jitter_mm_frame2'])} mm/frame² jitter. I kept this exploratory version out of the model.",
            "",
        ]
    a, b = [
        read(s + "_ehle.json")["views"]["left"]["groups"]
        for s in ["baseline", "candidate"]
    ]
    for label in [
        "all",
        "bystander",
        "crossing",
        "hand_overlap",
        "hand_object",
        "frame_boundary",
        "gloves",
        "low_quality",
        "no_hands",
    ]:
        key = label if label == "all" else "condition=" + label
        vals = [label.replace("_", " ")]
        for metric in [
            "wearer_recall",
            "wearer_ap50",
            "side_error",
            "side_flips_per_100",
            "kp_recall@0.1",
        ]:
            vals.append(
                " → ".join(
                    fmt(d[key][metric], 1 if metric == "side_flips_per_100" else 100)
                    for d in [a, b]
                )
            )
        rows.append("| " + " | ".join(vals) + " |")
    events = read("events.json")
    rows += [
        "",
        "Each cell goes from released ViDiHand2 to experimental recovery. The no-hands condition uses full clips, including frames outside the empty window.",
        "",
        f"Across {a['all']['clips']:,} clips and {a['all']['sessions']:,} sessions, both runs covered {a['all']['frames']:,} reviewed frames. The separate Fenon overlap test found {len(events['detail'])} events across {events['sessions']} sessions. Both runs kept 58, switched to a coworker 22 times and lost 6. No individual outcome changed. In the fastest bin, over three box diagonals per second, recall changed from {fmt(events['baseline']['speed_bins'][-1]['recall'], 100)}% to {fmt(events['recovered']['speed_bins'][-1]['recall'], 100)}%.",
        "",
        "## Evidence",
        "",
        "[Reproduction and assumptions](README.md) · [3D clip results](runs/comparison/summary.json) · [EHLE baseline](runs/baseline_ehle.json) · [EHLE recovery](runs/candidate_ehle.json) · [Events](runs/events.json) · [Reprojection audit](runs/giga_reprojection_px.json)",
        "",
        "Residual checkpoint SHA-256 `" + scores["checkpoint_sha256"] + "`",
        "",
    ]
    if (root / "infer.log").exists() and (root / "verification.log").exists():
        line = (root / "infer.log").read_text().splitlines()[-1]
        i = rows.index("## Evidence")
        rows[i:i] = [
            "## Runtime and verification",
            "",
            f"On the Quadro RTX 6000 the standalone run logged {line}. Model loading was excluded. This was the InterHand2.6M two-hand failure at 334 × 512. The timing cannot establish sustained throughput at acceptable quality.",
            "",
            "[Standalone run](runs/infer.log) · [Checks](runs/verification.log) · [Unit tests](runs/tests.log)",
            "",
        ]
    Path("RESULTS.md").write_text("\n".join(rows))


if __name__ == "__main__":
    report()
