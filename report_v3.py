"""Export all 56 published targets for which the workspace has reference entries."""

import argparse, csv, json
from pathlib import Path
from fusion_report import table


def main(base, output):
    def read(f):
        return json.loads((base / f).read_text())

    data = read("summary.json")
    validation = read("validation.json")
    paired = read("ehle/paired.json")
    keys = ["previous", "fusion"]
    results = [read(f"ehle/{k}.json") for k in keys]
    groups = [res["views"]["left"]["groups"] for res in results]
    output.mkdir(exist_ok=True, parents=True)
    sets = data["sets"]
    with Path("HART21_REFERENCE.csv").open() as f, (output / "HART21_V3.csv").open(
        "w", newline=""
    ) as out:
        w = csv.writer(out)
        w.writerow(
            [
                "source",
                "metric",
                "unit",
                "preferred",
                "published_clips",
                "published_min",
                "published_max",
                "local_windows",
                "v2_forward_depth",
                "v3",
                "comparison_limit",
            ]
        )
        for row in csv.DictReader(f):
            name, key = row["source"], row["metric"]
            count = int(row["local_windows"])
            if name.startswith("EHLE"):
                label = "all" if name == "EHLE" else "condition=" + name.split(" ")[1]
                pair = [g[label].get(key) for g in groups]
                count = groups[0][label]["clips"]
            elif name == "HOT3D FAH protocol":
                pair = [data["pa21"][k] for k in keys]
            elif count:
                pair = [sets[name.split(" ")[0]][k][key] for k in keys]
            else:
                pair = [None, None]
            w.writerow([*list(row.values())[:7], count, *pair, row["comparison_limit"]])
    lines = [
        "# Crossings, occlusion and external-camera pose",
        "",
        f"**{len(data['clips'])} windows, {data['frames']:,} decoded frames, five datasets.** v3 improved GigaHands position accuracy and reduced some hand-overlap flips. Crossings did not improve. On the eight additional EHLE sessions, both recall and side stability were worse. Keep v2 forward depth as the reference for general tracking.",
        "",
        "[Reproduce the experiment](FENHANDS.md) · [56 target rows in CSV](HART21_V3.csv) · [HART-21 results](https://humynlabs.ai/humyn-hart-21)",
        "",
        "These are local comparisons with the previous ensemble. Humyn’s 3,148 clips, 28 slices, ground truth, scoring configuration and paired outputs were unavailable. The local samples and the 3D diagnostic differ from Humyn’s protocol. No head-to-head win is established. EgoStandard and Ego-Exo4D still require provider access.",
        "",
        "## What changed on real video",
        "",
        "Arrows run from v2 with forward depth to v3 on identical frames. The official EHLE evaluator reviews 101 frames per clip in the left view. The 28 sessions include 20 earlier sessions and eight additional ones. Each row covers full clips, and conditions may overlap. Lower side error and flips are better. Higher recall and AP are better. A dash indicates no eligible measurement.",
        "",
    ]

    def fmt(x, kind):
        if x is None:
            return "–"
        return f"{x:.2f}" if kind == "number" else f"{100*x:.2f}%"

    def change(items, field, kind="pct"):
        return " → ".join(fmt(r.get(field), kind) for r in items)

    rows = []
    for name, key in [
        ("All", "all"),
        ("Earlier", "prior"),
        ("New", "new"),
        ("Crossing", "condition=crossing"),
        ("Overlap", "condition=hand_overlap"),
        ("Hand and object", "condition=hand_object"),
        ("Gloves", "condition=gloves"),
        ("Bystander", "condition=bystander"),
    ]:
        items = [g[key] for g in groups]
        rows.append(
            [
                name,
                items[0]["clips"],
                change(items, "wearer_recall"),
                change(items, "partly_hidden_recall"),
                change(items, "wearer_ap50"),
                change(items, "kp_recall@0.1"),
                change(items, "side_error"),
                change(items, "side_flips_per_100", "number"),
            ]
        )
    table(
        lines,
        [
            "EHLE",
            "Clips",
            "Recall",
            "Partly hidden recall",
            "AP50",
            "Keypoint recall",
            "Side error",
            "Flips / 100",
        ],
        rows,
    )
    ci = paired["all"]["full"]["side_flips_per_100"]
    records = [r for k, r in data["clips"].items() if "/EHLE/" in k]
    totals = lambda k: sum(r.get(k, 0) for r in records)
    lines.extend(
        [
            f"At the same score threshold of 0.05, v3 changed the box extent for {totals('box_update'):,} hand observations. The association solver reassigned {totals('reassociated')} frames and filled {totals('bridged')} gaps. The differences in side metrics came from which detections the evaluator matched. The model has yet to demonstrate a real swap repair in these sessions.",
            "",
            f"Pooled flip rate changed by {ci['delta']:+.2f} per 100 pairs. A paired bootstrap over sessions gave a 95% interval of [{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}] with 10,000 draws. The interval includes zero. Humyn reports 0.26 for crossings and 0.32 for overlap.",
            "",
            "### Did misses hide flips?",
            "",
            "The official metric compares consecutive matched observations and can span a gap. A second check counts adjacent reviewed frames of the same reference track only when both versions matched both endpoints. It keeps the denominator identical across versions.",
            "",
        ]
    )
    rows = []
    for label, k in [
        ("All", "all"),
        ("Crossing", "crossing"),
        ("Overlap", "hand_overlap"),
        ("Hand and object", "hand_object"),
    ]:
        shared = validation["common_pairs"][k]
        raw = paired[k]["counts"]
        rows.append(
            [
                label,
                *[f"{int(a[3][0])} / {int(a[3][1])}" for a in raw],
                shared["pairs"],
                shared["before"],
                shared["after"],
            ]
        )
    table(
        lines,
        [
            "Condition",
            "v2 flips / pairs",
            "v3 flips / pairs",
            "Common pairs",
            "v2 flips",
            "v3 flips",
        ],
        rows,
    )
    rec = []
    for label, r in zip(["v2", "v3"], results):
        d = list(r["post_event"].values())
        rec.append(
            [
                label,
                len(d),
                sum(x["delay_ms"] is not None for x in d),
                sum(x["delay_ms"] is not None and x["delay_ms"] <= 250 for x in d),
                sum(x["correct"] for x in d),
                sum(x["visible"] for x in d),
            ]
        )
    lines += [
        "Post-event success requires three consecutive correct-side visible matches. Delay is measured to the start of the first successful triplet.",
        "",
    ]
    table(
        lines,
        [
            "Version",
            "Eligible tracks",
            "Recovered",
            "Within 250 ms",
            "Correct hand frames",
            "Visible hand frames",
        ],
        rec,
    )
    lines += [
        "## GigaHands and the other 3D datasets",
        "",
        "Position error (MPJPE) and shape error after similarity alignment (PA-MPJPE) use 19 joints on matched hands. PCK includes misses. AP50 uses tight projected boxes with pooled ranking. Jitter measures second differences in mm per frame squared and includes real motion.",
        "",
    ]
    rows = []
    for ds in [
        "GigaHands",
        "pilot/GigaHands",
        "studio/GigaHands",
        "HOT3D",
        "EgoDex",
        "InterHand2.6M",
    ]:
        z = sets[ds]
        items = [z[k] for k in keys]
        rows.append(
            [
                ds,
                change(items, "recall"),
                change(items, "mpjpe_mm", "number"),
                change(items, "pa_mpjpe_mm", "number"),
                change(items, "box_ap50"),
                change(items, "pck2d"),
                change(items, "pck20"),
                change(items, "jitter_mm_frame2", "number"),
            ]
        )
    table(
        lines,
        [
            "Dataset",
            "Recall",
            "Position mm",
            "Shape mm",
            "AP50",
            "2D PCK",
            "PCK20",
            "Jitter",
        ],
        rows,
    )
    g = sets["GigaHands"]
    m = g["change"]["mpjpe_mm"]
    lines += [
        f"The GigaHands row combines five demo windows and ten subject-disjoint studio windows. Both versions matched the same {g['common']:,} hands. Position error fell in {m['better']} of {m['paired']} windows. The paired window bootstrap interval for the change was [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}] mm. Some windows share subjects, so this interval can understate uncertainty. Camera calibration used separate subjects from the same rig family. Humyn flags errors in the GigaHands reference labels.",
        "",
        f"**The GigaHands targets still missed are 6.3 mm shape error and 65% AP50.** An exploratory image-margin ranking reached {g['edge_experiment']['box_ap50']:.2%} AP50 on the 15 windows after inspection. It hurt precision on both calibration checks and is disabled. The checks below use a standalone FAH-H branch without cross-model fallback.",
        "",
    ]
    table(
        lines,
        ["Confidence ranking", "v3 AP50", "Image-margin AP50"],
        [
            [label, *[fmt(x, "pct") for x in validation["edge_ap"][k]]]
            for label, k in [
                ("36 calibration subjects", "calibration"),
                ("Six other subjects", "six_other_subjects"),
            ]
        ],
    )
    stress = validation["stress"]
    s = stress["totals"]
    lines += [
        f"HOT3D references here are fitted landmarks. Humyn uses native landmarks in its main table. Our separate local 21-joint diagnostic measured {data['pa21']['fusion']:.3f} mm against a published 3.979 mm under a different FAH evaluation. InterHand2.6M includes only three local windows. Its AP50 trails Humyn’s alternate 93% detector result.",
        "",
        "## Controlled tracking failures",
        "",
        f"In {len(stress['clips'])} eligible EgoDex and HOT3D clips, each test took a three-frame interval around the closest predicted palms with both tracks available. Swapping both outputs for that interval produced {s['swaps_fixed']} repaired frames out of {len(stress['clips'])*3}, with {s['incorrect']} additional switches. Erasing each primary hand separately led to {s['repaired']} reconstructions out of {s['gaps']}. Of {s['joints']:,} eligible reconstructed joints, {s['within_20']/s['joints']:.2%} were within 20 mm of the reference.",
        "",
        "These tests corrupted the fused pose after inference. Both auxiliary networks and both detector views retained their observations. Real occlusion can hide a hand from every model at once.",
        "",
        f"Reconstruction verified the prior 70-window baseline. Independent full GPU inference checks completed for {len(validation['cli'])} clips. The CSV provides the published values and local measurements for each available target.",
        "",
    ]
    (output / "V3_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("base", type=Path, nargs="?", default=Path("runs/v3"))
    cli.add_argument("--output", type=Path, default=Path("."))
    a = cli.parse_args()
    main(a.base, a.output)
