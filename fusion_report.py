"""Build a reviewable report from the paired score files on this machine."""

from pathlib import Path
import json
import re


def load(path):
    return json.loads(Path("runs", path).read_text())


def table(lines, header, rows):
    lines.extend(
        ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    )
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    lines.append("")


def percent(x):
    return "–" if x is None else f"{x*100:.2f}%"


def timing():
    times = [0.0, 0.0, 0.0]
    for cohort in ("challenge", "panel"):
        path = Path("runs") / (cohort + ".log")
        if not path.exists():
            return []
        entries = {}
        for clip, t in re.findall(
            r"test EHLE ([0-9a-f]{8}) 101 [0-9]+ ([0-9.]+)", path.read_text()
        ):
            entries.setdefault(clip, []).append(float(t))
        if len(entries) != {"panel": 8, "challenge": 4}[cohort] or any(
            len(row) != 3 for row in entries.values()
        ):
            return []
        times = [
            t + sum(row[i] for row in entries.values()) for i, t in enumerate(times)
        ]
    return [
        "## Runtime on the Quadro RTX 6000",
        "",
        f"The per-clip timers across 1,212 EHLE frames totaled {times[0]:.1f} s for ViDiHand2, {times[1]:.1f} s for EgoHand and {times[2]:.1f} s for FAH-H. Their sum gives approximately {1212/sum(times):.1f} frames/s of serial model processing. These timers exclude model loading, queue time, some decoding and final fusion. End-to-end throughput will be lower. The 20 FPS source clips were processed offline.",
        "",
    ]


def report():
    sets = [
        ("Pilot", load("fusion_scaled/summary.json")["sets"]),
        ("New", load("fresh/fusion/summary.json")["sets"]),
    ]
    rows = [
        (f"{sample} {ds}", group) for sample, data in sets for ds, group in data.items()
    ]
    lines = [
        "# Three-model pilot results",
        "",
        "**No verified HART-21 wins.** These measurements cover 45 clips or windows and 3,400 frames from five public sources. The [Humyn benchmark](https://humynlabs.ai/humyn-hart-21) uses 3,148 selected clips and 28 slices. Its exact windows, scorer and paired predictions were unavailable. EgoStandard and Ego-Exo4D remain untested. [Run the model](FUSION.md) · [Published targets](published.json)",
        "",
        "## 3D performance",
        "",
        "Fusion combines ViDiHand2, EgoHand-v1 and FAH-H. MPJPE measures camera-space joint error in millimetres, PA measures error after similarity alignment. Both use matched hands only. Recall and PCK count misses. Jitter is mean second difference in mm per frame squared on matched triples. It includes real movement.",
        "",
    ]
    table(
        lines,
        [
            "Window",
            "Clips",
            "Matched / eligible",
            "Recall",
            "MPJPE ↓",
            "PA ↓",
            "AP50",
            "PCK2D",
            "PCK20",
            "Jitter",
        ],
        [
            [
                label,
                m["clips"],
                f'{s["matched"]} / {s["references"]}',
                percent(s["recall"]),
                f'{s["mpjpe_mm"]:.2f}',
                f'{s["pa_mpjpe_mm"]:.2f}',
                f'{s["box_ap50"]:.3f}',
                percent(s["pck2d"]),
                percent(s["pck20"]),
                f'{s["jitter_mm_frame2"]:.2f}',
            ]
            for label, m in rows
            for s in [m["fusion"]]
        ],
    )
    lines += [
        "The original EgoDex, HOT3D and InterHand2.6M pilot aggregates fall beyond the favorable end of the six published frozen-pipeline ranges. Those are different samples with approximate scoring. On new HOT3D recordings, 14.74 mm is inside the published 14–21 mm range. GigaHands misses the published 6.3 mm shape error, 0.65 AP50 and 43% 2D PCK. InterHand AP50 trails Humyn’s separate alternative-detector result of 0.93.",
        "",
        "## What changed on the same videos",
        "",
        "Errors below are in millimetres. Previous combines calibrated ViDiHand2 and EgoHand. FAH-H is the locally calibrated single model without the external scale prior. The first three error columns use each method’s own matches. The last two restrict both methods to the identical set of reference hands.",
        "",
    ]
    table(
        lines,
        [
            "Window",
            "Previous",
            "FAH-H",
            "Fusion",
            "Previous recall",
            "Shared hands",
            "Previous shared",
            "Fusion shared",
        ],
        [
            [
                label,
                *[f'{m[k]["mpjpe_mm"]:.2f}' for k in ("previous", "fah", "fusion")],
                percent(m["previous"]["recall"]),
                d["common_hands"],
                *[f'{d["common_mpjpe_mm"][k]:.2f}' for k in ("previous", "fusion")],
            ]
            for label, m in rows
            for d in [m["vs_previous"]]
        ],
    )
    lines += [
        "The largest gains on the new egocentric clips come from adding FAH-H. It alone does better on new HOT3D, with higher jitter than fusion. The new HOT3D set includes one window with no eligible hands. Only two recordings contribute 3D error. The new EgoDex sample has six different tasks. The model weights stayed fixed across both groups.",
        "",
        "A paired clip bootstrap with 10,000 resamples estimates changes from the previous model. Negative MPJPE and positive PCK changes favor fusion. Small cohorts and related recordings make uncertainty estimates exploratory. An interval is omitted when a resample has no eligible matches.",
        "",
    ]

    def delta(d):
        val = f'{d["delta"]:+.2f}'
        ci = d["ci95"]
        return val + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")

    table(
        lines,
        [
            "Window",
            "MPJPE change [95%]",
            "PCK20 change in points [95%]",
            "Lower MPJPE / comparable clips",
        ],
        [
            [
                label,
                delta(d["mpjpe_mm"]),
                delta(d["pck20_pp"]),
                f'{d["mpjpe_mm"]["better"]} / {d["mpjpe_mm"]["paired"]}',
            ]
            for label, m in rows
            for d in [m["vs_previous"]]
        ],
    )
    depth = load("giga_fit/check.json")
    initial = load("fusion/summary.json")["sets"]["GigaHands"]["fusion"]
    lines += [
        "## External depth check",
        "",
        f'The first GigaHands run exposed a depth bias ({initial["mpjpe_mm"]:.2f} mm). The follow-up fit used 12 separate subjects, nine with enough matches. Multiplying XYZ by 1.316 near that camera calibration cut pilot error to 61.74 mm. The correction leaves projection and aligned shape error unchanged and increases jitter. It can mis-scale another camera with similar optics.',
        "",
        f'On a separate 120-frame FAH-H component check across six more subjects, mean error changed from {depth["original"]["mpjpe_mm"]:.2f} to {depth["scaled"]["mpjpe_mm"]:.2f} mm and PCK20 from {percent(depth["original"]["pck20"])} to {percent(depth["scaled"]["pck20"])}. Five subjects had matches and improved. The sixth had zero detections, giving 189 matches across 230 reference hands. These extra subjects are excluded from the 45-clip total.',
        "",
        "## EHLE left view",
        "",
        "The three models ran on 12 complete clips from distinct Xperience-10M sessions. Four were sampled by the proposed condition and eight by confirmed labels. One proposed crossing lacked a confirmed crossing. The official [EHLE evaluator](https://github.com/Ropedia/EHLE) uses the confirmed groups below, which can overlap. Keypoint recall uses reviewed annotations at 0.1 and AP50 uses wearer boxes. The released ViDiHand2 predictions use the upstream pipeline. Previous and fusion were run locally.",
        "",
    ]
    systems = {
        k: load("ehle_combined/" + f + ".json")["views"]["left"]["groups"]
        for k, f in [
            ("Released ViDiHand2", "vidihand2"),
            ("Previous", "previous"),
            ("Fusion", "fusion"),
        ]
    }
    table(
        lines,
        [
            "Group",
            "Model",
            "Clips",
            "Wearer recall",
            "Precision",
            "AP50",
            "Keypoint recall",
            "Side error ↓",
            "Flips / 100 ↓",
        ],
        [
            [
                g,
                name,
                s["clips"],
                percent(s["wearer_recall"]),
                percent(s["precision"]),
                f'{s["wearer_ap50"]:.3f}',
                percent(s["kp_recall@0.1"]),
                percent(s["side_error"]),
                f'{s["side_flips_per_100"]:.2f}',
            ]
            for g in ("all", "crossing", "hand_overlap", "bystander", "fast_motion")
            for name, data in systems.items()
            for s in [data["all" if g == "all" else "condition=" + g]]
        ],
    )
    lines += [
        "Fusion increased overall wearer recall and keypoint recall over both baselines. It made more side errors than released ViDiHand2. Side flips remain a priority. The crossing and overlap groups show 2.11 and 3.18 flips per 100 pairs respectively, compared with Humyn’s published 0.26 and 0.32 on its own selection. On the two fast-motion clips, precision was only 63.61% for all three methods.",
        "",
        "For the local post-event diagnostic a wearer track must be annotated during the event and have three consecutive annotated frames after it. Success requires IoU ≥ 0.5 and the correct side for three consecutive frames. Delay measures the start of that run from the first eligible post-event triplet. A continuously correct track gets zero delay. This measures continuity and recovery together. It cannot establish identity through an unobserved gap.",
        "",
    ]
    table(
        lines,
        [
            "Cohort",
            "Model",
            "Tracks",
            "Successful",
            "Within 250 ms",
            "Correct post-event hand frames",
        ],
        [
            [
                cohort,
                method,
                s["eligible"],
                s["recovered"],
                s["within_250ms"],
                f'{s["correct"]} / {s["visible"]}',
            ]
            for cohort in ("challenge", "panel")
            for method, data in load(cohort + "/recovery.json").items()
            for s in [data["summary"]]
        ],
    )
    lines += timing()
    lines += [
        "## Evidence limits",
        "",
        "- The original pilot uses up to 81 frames per clip. New windows use 41. Some test subjects may recur across recordings. Test hashes are distinct from calibration inputs. Upstream pretraining overlap remains unknown.",
        "- HOT3D references are fitted MANO joints. Humyn uses native landmarks for the main benchmark. Its separate 3.979 mm result uses a different 98-clip protocol. The EgoDex clips do not reproduce the curated difficult subset.",
        "- GigaHands has large reprojection discrepancies on several hands. Calibration on the same camera family limits the generality of this improvement. The external branch was developed after seeing pilot failures.",
        "- [Scoring details](README.md#fresh-prepared-data-and-paired-hart-21-outputs) include wrist matching and projection conventions. The official EHLE tables use a different matching rule. Track IDs follow anatomical slots. The new model has no independently trained wearer classifier.",
        "",
    ]
    Path("FUSION_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
