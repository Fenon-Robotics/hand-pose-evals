"""Publish paired measurements for the validated v2 run."""

import json
from pathlib import Path
from fusion_report import table, percent
from tracking_chart import draw

BASE = Path("runs/v2")


def read(file):
    return json.loads((BASE / file).read_text())


def pair(row, key, fmt):
    return " → ".join(fmt(row[k][key]) for k in ("previous", "fusion"))


def number(x):
    return "–" if x is None else f"{x:.2f}"


def build():
    verified = read("verification.json")
    pooled = read("pooled.json")
    data = pooled["sets"]
    official = {k: read("ehle/" + k + ".json") for k in ["v1", "v2_fixed_margin", "v2"]}
    rows = {k: r["views"]["left"]["groups"] for k, r in official.items()}
    paired = read("ehle/paired.json")
    lines = [
        "# Hand tracking v2 results",
        "",
        f"**{verified['clips']} local windows and {verified['frames']:,} frames across five datasets.** The previous three-model ensemble and v2 were scored on the same decoded frames. [Implementation and reproduction](TRACKING.md) · [Published targets and local values](HART21_REFERENCE.csv)",
        "",
        "**No verified HART-21 wins.** [Humyn](https://humynlabs.ai/humyn-hart-21) evaluates 3,148 clips across 28 slices. We lack the selected windows, native labels, official scoring configuration and paired HART-21 predictions. EgoStandard and Ego-Exo4D were unavailable. No local value below certifies a win.",
        "",
        "## Recommended experimental setting",
        "",
        "Use `--forward-depth` for the next independent evaluation. On calibrated wide views it keeps the forward depth estimate while retaining the new projected pose. All runs below use identical windows. The depth variants were developed after inspecting the HOT3D regression. These are exploratory results on reused data.",
        "",
    ]
    learned = json.loads(Path("runs/guarded/summary.json").read_text())["sets"]
    fixed = json.loads(Path("runs/forward_depth/summary.json").read_text())["sets"]
    depth_rows = []
    for key in [
        "EgoDex",
        "GigaHands",
        "InterHand2.6M",
        "HOT3D",
        "pilot/HOT3D",
        "fresh/HOT3D",
        "motion/HOT3D",
    ]:
        current = fixed[key]
        models = [
            current["v1"],
            current["previous"],
            learned[key]["fusion"],
            current["fusion"],
        ]
        depth_rows.append(
            [
                key,
                *[number(m["mpjpe_mm"]) for m in models],
                percent(models[0]["pck20"]),
                percent(models[-1]["pck20"]),
            ]
        )
    table(
        lines,
        [
            "Source",
            "v1 mm",
            "v2 mm",
            "Learned blend mm",
            "Forward depth mm",
            "v1 PCK20",
            "Forward depth PCK20",
        ],
        depth_rows,
    )
    lines += [
        "Lower camera-space error in millimetres is better. PCK20 is the share of joints within 20 mm. The last three rows break down the pooled HOT3D row. On the three new HOT3D windows, the forward-depth option still trails v1. Only the EgoDex clips in the motion group were selected for high wrist motion. Both depth options preserve the v2 image coordinates, validity and boxes. All EHLE outputs used for scoring are unchanged.",
        "",
        "## Reading the original v2 results",
        "",
        "The sections below and the chart compare the previous ensemble with the original v2 before depth adjustments. Higher recall, AP50 and PCK are better. Lower errors and fewer side flips are better. Camera-space error (MPJPE) and aligned shape error (PA-MPJPE) use 19 joints on matched hands. Misses count against recall and PCK. The 3D diagnostic computes AP from tight projected boxes. EHLE uses its own official evaluator.",
        "",
        "## 3D results pooled across windows",
        "",
        "Each row pools all eligible hand observations and recomputes AP across predictions. The number of clips varies across tasks and capture systems.",
        "",
    ]

    def details(items):
        table(
            lines,
            [
                "Source",
                "Windows",
                "Recall",
                "MPJPE mm",
                "PA mm",
                "Box AP50",
                "2D PCK",
                "PCK20",
            ],
            [
                [
                    name,
                    d["clips"],
                    pair(d, "recall", percent),
                    pair(d, "mpjpe_mm", number),
                    pair(d, "pa_mpjpe_mm", number),
                    pair(d, "box_ap50", percent),
                    pair(d, "pck2d", percent),
                    pair(d, "pck20", percent),
                ]
                for name, d in items
            ],
        )

    details(data.items())
    lines += [
        "### Changes on exactly the same hands",
        "",
        "These MPJPE comparisons restrict both methods to the same matched reference hands. Jitter uses matched equally spaced triples for each method, in millimetres per frame squared. It includes actual movement.",
        "",
    ]
    table(
        lines,
        [
            "Dataset",
            "Matched / eligible in v2",
            "Common hands",
            "Common MPJPE mm",
            "Jitter",
            "Box matches in v2",
        ],
        [
            [
                name,
                f'{d["fusion"]["matched"]} / {d["fusion"]["references"]}',
                d["shared"],
                pair(d, "shared_mpjpe_mm", number),
                pair(d, "jitter_mm_frame2", number),
                d["fusion"]["box_matches"],
            ]
            for name, d in data.items()
        ],
    )
    groups = [
        (g, read(g + "/summary.json")["sets"])
        for g in ["pilot", "fresh", "motion", "studio"]
    ]
    lines += [
        "### New windows collected for this run",
        "",
        "The four EgoDex test tasks use 41-frame windows chosen for large in-view wrist movement before inference. Three HOT3D windows are non-overlapping segments from previously represented recordings. Ten new GigaHands subjects each contribute 20 frames. They share camera hardware with calibration subjects.",
        "",
    ]
    details(
        [(ds, m) for g, r in groups if g in ("motion", "studio") for ds, m in r.items()]
    )
    lines += [
        "### Earlier windows rerun",
        "",
        "The pilot uses up to 81 frames per clip. The earlier follow-up uses up to 41. One HOT3D follow-up window has no eligible hands. Position error worsened on the six original HOT3D windows and improved on the three earlier follow-up windows.",
        "",
    ]
    details(
        [
            (("Pilot " if g == "pilot" else "Follow-up ") + ds, m)
            for g, r in groups
            if g in ("pilot", "fresh")
            for ds, m in r.items()
        ]
    )
    fa = pooled["local_21"]
    lines += [
        "### Separate 21-joint shape check",
        "",
        f"On the available HOT3D windows, FAH's side-independent IoU matcher at 0.3 and 21-joint shape metric gave {fa['previous']['pa21']:.3f} → {fa['fusion']['pa21']:.3f} mm ({fa['fusion']['matched']} matched of {fa['fusion']['total']} eligible in v2). This local diagnostic uses tight projected joint boxes and our available fitted MANO references. It does not replicate the 98-clip FAH harness behind Humyn’s 3.979 mm. The full upstream loader requires both MANO templates. Only the licensed right template was installed here.",
        "",
        "## EHLE tracking",
        "",
        "All 20 clips use different Xperience-10M sessions. The 12 earlier sessions are reported separately from eight new sessions selected before scoring. The [EHLE evaluator](https://github.com/Ropedia/EHLE) ran on all 101 reviewed frames per left video, using the released reference labels, IoU ≥ 0.5 and a 0.05 score threshold. Reviewed condition groups can overlap. These small samples have substantial uncertainty.",
        "",
        "![Paired session changes in keypoint recall, side error and flip rates](TRACKING_RESULTS.png)",
        "",
    ]
    metrics = [
        "wearer_recall",
        "wearer_ap50",
        "kp_recall@0.1",
        "side_error",
        "side_flips_per_100",
    ]

    def values(pair_rows):
        return [
            " → ".join(
                (number if key == metrics[-1] else percent)(r[key]) for r in pair_rows
            )
            for key in metrics
        ]

    table(
        lines,
        [
            "Full clips",
            "N",
            "Wearer recall",
            "AP50",
            "Keypoint recall",
            "Side error",
            "Flips / 100",
        ],
        [
            [
                key.removeprefix("condition=").replace("_", " ").capitalize(),
                rows["v2"][key]["clips"],
                *values([rows[m][key] for m in ("v1", "v2")]),
            ]
            for key in (
                "all",
                "original",
                "holdout",
                "condition=crossing",
                "condition=hand_overlap",
                "condition=bystander",
                "condition=fast_motion",
            )
        ],
    )
    lines += [
        "The main improvement is keypoint recall. Crossing clips still have more side flips in v2, and bystander clips have lower wearer recall. Across the 99 frames in the single labeled no-hands window, neither version made a false detection. This is too little evidence to establish performance on empty scenes. Gloves were not sampled as a dedicated condition.",
        "",
        "### What changed in the boxes",
        "",
        "The middle row holds box padding at 15% while changing pose and tracking. The last row uses projected finger, palm and wrist extents. These variants use the same threshold and scorer.",
        "",
    ]
    table(
        lines,
        ["Version", "Recall", "AP50", "Keypoint recall", "Side error", "Flips / 100"],
        [
            [label, *values([rows[k]["all"]])]
            for k, label in [
                ("v1", "Previous"),
                ("v2_fixed_margin", "v2 with prior padding"),
                ("v2", "v2 with hand contours"),
            ]
        ],
    )
    lines += [
        "### Paired uncertainty and recovery",
        "",
        "Changes are v2 minus the previous prediction, in percentage points except flips per 100 matched observation pairs. Brackets give the central 95% interval across 10,000 paired session bootstrap resamples. Event windows are the shorter annotated periods inside each clip. These intervals describe sampling variability only.",
        "",
    ]

    def change(x):
        ci = x["ci95"]
        return (
            f'{x["delta"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'
            if ci
            else f'{x["delta"]:+.2f}'
        )

    table(
        lines,
        ["Sample", "Wearer recall", "Keypoint recall", "Side error", "Flips / 100"],
        [
            [
                label,
                *[change(paired[g][window][k]) for k in metrics if k != "wearer_ap50"],
            ]
            for g, window, label in [
                ("all", "full", "20 full clips"),
                ("holdout", "full", "8 new clips"),
                ("all", "event", "20 events"),
                ("holdout", "event", "8 new events"),
            ]
        ],
    )
    lines += [
        "The post-event diagnostic requires a wearer track present during the event with three consecutive annotated frames afterward. Success requires three consecutive correct-side, matched boxes. Delay starts at the first eligible triplet and ends at the start of the first successful triplet. Continuously correct tracks get zero delay.",
        "",
    ]
    rec = []
    for label in ("v1", "v2"):
        tracks = list(official[label]["post_event"].values())
        times = [t["delay_ms"] for t in tracks if t["delay_ms"] is not None]
        rec.append(
            [
                label,
                len(tracks),
                len(times),
                sum(t <= 250 for t in times),
                f'{sum(t["correct"] for t in tracks)} / {sum(t["visible"] for t in tracks)}',
            ]
        )
    table(
        lines,
        [
            "Version",
            "Eligible tracks",
            "Successful",
            "Within 250 ms",
            "Correct post-event hand frames",
        ],
        rec,
    )
    lines += [
        "## Remaining gaps against published targets",
        "",
        "These values are orientation points on different footage. Slice ranges are not confidence intervals. No count of metrics won is inferred from them.",
        "",
    ]
    g = data["GigaHands"]["fusion"]
    table(
        lines,
        ["Measure", "Local v2", "HART-21 publication"],
        [
            [
                "Crossing flips / 100",
                number(rows["v2"]["condition=crossing"]["side_flips_per_100"]),
                "0.26",
            ],
            [
                "Overlap flips / 100",
                number(rows["v2"]["condition=hand_overlap"]["side_flips_per_100"]),
                "0.32",
            ],
            ["GigaHands shape error", number(g["pa_mpjpe_mm"]) + " mm", "6.3 mm"],
            ["GigaHands AP50", percent(g["box_ap50"]), "65%"],
            ["GigaHands 2D PCK", percent(g["pck2d"]), "43%"],
            [
                "InterHand2.6M AP50",
                percent(data["InterHand2.6M"]["fusion"]["box_ap50"]),
                "40% frozen, 93% alternate",
            ],
            [
                "EHLE keypoint recall",
                percent(rows["v2"]["all"]["kp_recall@0.1"]),
                "19–55%",
            ],
        ],
    )
    lines += [
        "HOT3D references here use MANO fits. Humyn’s main comparison uses native landmarks. GigaHands includes disputed labels and large reprojection discrepancies. Our camera correction uses separate training subjects from the same camera family, whereas Humyn reports one frozen pipeline without dataset-specific tuning. Public backbone training overlap cannot be excluded.",
        "",
    ]
    draw(BASE)
    Path("TRACKING_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    build()
