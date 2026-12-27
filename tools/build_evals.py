"""Build the FenHands article and public comparison file from saved measurements."""

import argparse
import csv
import json
import re
from html import escape
from pathlib import Path

from examples import EXAMPLES
from ensemble_gallery import gallery
from comparisons import comparisons

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "archive"
TOOLS = ROOT / "tools"
DATASETS = ("HOT3D", "EgoDex", "InterHand2.6M", "GigaHands", "EHLE")
LABELS = {
    "all": "All sessions",
    "crossing": "Crossing",
    "hand_overlap": "Overlap",
    "hand_object": "With object",
    "bystander": "Bystander",
    "fast_motion": "Fast motion",
}


def export(source):
    with source.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        del r["v2_forward_depth"]
        r["FenHands"] = r.pop("v3")
        r["comparison_limit"] = r.pop("comparison_limit")
    with (DOCS / "fenhands.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def chart(title, hint, rows, step, ticks, fmt, caption):
    content = []
    for name, note, val, ours in rows:
        pct = 100 * val / (step * ticks)
        if not 0 <= pct <= 100:
            raise ValueError((title, name, val))
        extra = f"<small>{escape(note)}</small>" if note else ""
        content.append(
            f'<div class="row{" ours" if ours else ""}"><div class="name">{escape(name)}{extra}</div>'
            f'<div class="plot"><i style="width:{pct:.3f}%"></i><b style="left:{pct:.3f}%">{fmt.format(val)}</b></div></div>'
        )
    axis = "".join(
        f'<span style="left:{100*i/ticks:g}%">{i*step:g}</span>'
        for i in range(ticks + 1)
    )
    return (
        f'<figure><div class="label"><span>{title}</span><em>{hint}</em></div>'
        f'<div class="chart" style="--t:{100/ticks:g}%">{"".join(content)}'
        f'<div class="row axis"><div></div><div class="plot">{axis}</div></div></div>'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def stacks(groups):
    content = []
    for key, g in groups.items():
        total = g["wearer_boxes"]
        found = round(total * g["wearer_recall"])
        wrong = round(found * g["side_error"])
        counts = [found - wrong, wrong, total - found]
        bars = "".join(
            f'<i class="{kind}" style="width:{100*n/total:.4f}%">{round(100*n/total) if n/total>=.065 else ""}</i>'
            for kind, n in zip(("kept", "taken", "lost"), counts)
        )
        desc = f"{counts[0]:,} correct, {wrong:,} wrong side, {total-found:,} missed"
        content.append(
            f'<div class="row stack ours"><div class="name">{LABELS[key]}</div>'
            f'<div class="track" title="{desc}" role="img" aria-label="{desc}">{bars}</div>'
            f'<div class="big">{counts[0]/total:.1%}<small>n={total:,}</small></div></div>'
        )
    return "".join(content)


def motion(bins):
    svg = []
    y = lambda pct: 258 - (pct - 75) * 8
    for tick in range(75, 101, 5):
        svg.append(
            f'<line class="grid" x1="55" x2="745" y1="{y(tick)}" y2="{y(tick)}"/>'
            f'<text x="44" y="{y(tick)+4}" text-anchor="end">{tick}%</text>'
        )
    xs = [106, 302, 498, 694]
    for x, label, row in zip(xs, ["&lt;0.5", "0.5–&lt;1.5", "1.5–&lt;3", "≥3"], bins):
        svg.append(
            f'<text x="{x}" y="280" text-anchor="middle">{label}</text>'
            f'<text x="{x}" y="299" text-anchor="middle">n={row[0]:,}</text>'
        )
    for col, color, offset in [(1, "var(--orange)", -12), (2, "var(--ink)", 22)]:
        points = []
        for x, row in zip(xs, bins):
            pct = 100 * row[col] / row[0]
            pos = y(pct)
            points.append(f"{x},{pos:.2f}")
            svg.append(
                f'<circle cx="{x}" cy="{pos:.2f}" r="5" fill="{color}"/>'
                f'<text x="{x}" y="{pos+offset:.2f}" text-anchor="middle">{pct:.1f}%</text>'
            )
        svg.append(
            f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="3" fill="none"/>'
        )
    return "".join(svg)


def videos(group, clips):
    items = []
    titles = {
        "overlap": [
            "Crossing with a bystander",
            "Overlapping hands",
            "Crossing",
            "Crossing",
        ],
        "tracking": [
            "Gloves",
            "Crossing and overlap",
            "Hand and object",
            "Object and overlap",
            "Crossing",
            "Bystander",
            "Overlap",
            "Crowded crossing",
        ],
        "studio": ["Folder", "Baking"],
    }
    for cid, title in zip(EXAMPLES[group], titles[group], strict=True):
        if group == "studio":
            text = f"GigaHands subject {cid[1:4]} · 20 frames at 30 fps."
        else:
            total, hit, correct = clips[cid]
            text = f"{hit} of {total} wearer hands matched across the clip. "
            text += (
                f"{hit-correct} matches had the wrong side."
                if hit > correct
                else "Every match had the correct side."
            )
        items.append(
            f'<div class="clip"><video src="assets/{cid}.mp4" poster="assets/{cid}.jpg" controls muted loop playsinline preload="none" aria-label="{title}. {text}"></video>'
            f"<p><b>{title}.</b> {text}</p></div>"
        )
    return "\n".join(items)


def duel(table):
    cases = [
        ("bystander", "Left/right errors, bystanders"),
        ("crossing", "Left/right errors, crossing"),
        ("hand_overlap", "Left/right errors, overlap"),
        ("hand_object", "Left/right errors, objects"),
        ("gloves", "Left/right errors, gloves"),
        ("frame_boundary", "Left/right errors, frame edge"),
        ("low_quality", "Left/right errors, low quality"),
        ("no_hands", "False boxes per frame, no hands"),
        ("crossing", "Flips per 100, crossing"),
        ("hand_overlap", "Flips per 100, overlap"),
        ("gloves", "Wearer recall, gloves"),
    ]
    content = []
    for group, title in cases:
        metric = (
            "side_flips_per_100"
            if title.startswith("Flips")
            else (
                "fp_per_image_no_hands_window"
                if group == "no_hands"
                else "wearer_recall" if title.startswith("Wearer") else "side_error"
            )
        )
        row = table["EHLE " + group, metric]
        values = [float(row[k]) for k in ("published_min", "FenHands")]
        fmt = (
            "{:.2%}"
            if row["unit"] == "fraction"
            else "{:.3f}" if group == "no_hands" else "{:.2f}"
        )
        n = int(row["local_windows"])
        bars = "".join(
            f'<div class="pair" aria-label="{name} {fmt.format(v)}"><i class="{style}" style="width:{70*v/max(values):.3f}%"></i><b>{fmt.format(v)}</b></div>'
            for v, style, name in zip(values, ("them", "kept"), ("HART-21", "FenHands"))
        )
        content.append(
            f'<div><h4>{title}</h4><p>{row["preferred"]} is better · {n} local clip{"s" if n!=1 else ""}</p>{bars}</div>'
        )
    return "".join(content)


def make_site(s):
    with (DOCS / "fenhands.csv").open() as f:
        table = {(r["source"], r["metric"]): r for r in csv.DictReader(f)}
    measured = [r for (ds, _), r in table.items() if ds in DATASETS and r["FenHands"]]

    def beyond(r):
        val = float(r["FenHands"])
        return (
            val < float(r["published_min"])
            if r["preferred"] == "lower"
            else val > float(r["published_max"])
        )

    ahead = sum(map(beyond, measured))
    value = lambda ds, m: float(table[ds, m]["FenHands"])
    groups = s["conditions"]

    def conditions(title, field, caption, percent=True, step=25, ticks=4):
        rows = [
            (LABELS[k], "", g[field] * (100 if percent else 1), True)
            for k, g in groups.items()
            if g[field] is not None
        ]
        return chart(
            title,
            "higher is better" if "recall" in field else "lower is better",
            rows,
            step,
            ticks,
            "{:.1f}%" if percent else "{:.2f}",
            caption,
        )

    def metric(title, field, step, ticks, caption):
        rows = [
            (ds, table[ds, field]["local_windows"] + " windows", value(ds, field), True)
            for ds in DATASETS[:-1]
        ]
        return chart(title, "lower is better", rows, step, ticks, "{:.2f} mm", caption)

    rec = s["recovery"]
    stress = s["stress"]
    runtime = json.loads((TOOLS / "timings.json").read_text())
    diagnostic = table["HOT3D FAH protocol", "pa_mpjpe_21"]
    total, found, correct = map(sum, zip(*s["clips"].values()))
    slow, fast = s["speed"][0], s["speed"][-1]
    values = dict(
        **gallery(DOCS),
        **comparisons(s, table),
        CROSSFLIPS=f'{value("EHLE crossing","side_flips_per_100"):.2f}',
        OVERFLIPS=f'{value("EHLE hand_overlap","side_flips_per_100"):.2f}',
        EGOSHAPE=f'{value("EgoDex","pa_mpjpe_mm"):.2f}',
        GIGAPOS=f'{value("GigaHands","mpjpe_mm"):.2f}',
        FOUND=f"{found:,}",
        TOTAL=f"{total:,}",
        WRONG=f"{found-correct:,}",
        SLOW=f"{slow[1]/slow[0]:.1%}",
        FAST=f"{fast[1]/fast[0]:.1%}",
        ELIGIBLE=rec[0],
        FRAMES=f'{s["frames"]:,}',
        WINDOWS=s["windows"],
        AHEAD=ahead,
        MEASURED=len(measured),
        EVENTUAL=rec[1],
        STACKS=stacks(groups),
        MOTION=motion(s["speed"]),
        DUEL=duel(table),
        OVERLAP=videos("overlap", s["clips"]),
        TRACKING=videos("tracking", s["clips"]),
        STUDIO=videos("studio", s["clips"]),
        FLIPS=conditions(
            "Side flips per 100 matched pairs",
            "side_flips_per_100",
            "A flip counts when the side changes between successive matches on a wearer’s track. Matches can span a gap.",
            False,
            2,
            4,
        ),
        ERRORS=conditions(
            "Left/right errors · %",
            "side_error",
            "Among matches, how often did FenHands label a left hand as right or a right hand as left?",
            True,
            2,
            3,
        ),
        PARTIAL=conditions(
            "Partly hidden wearer hands found · %",
            "partly_hidden_recall",
            "Each row covers all frames in clips tagged with that condition. A single clip can appear in several rows.",
        ),
        RECALL=conditions(
            "Wearer hands found · EHLE · %",
            "wearer_recall",
            "The predicted box must overlap the reference box with an intersection over union of at least 0.5.",
        ),
        JOINTS=conditions(
            "Keypoints found · EHLE · %",
            "kp_recall@0.1",
            "Each reviewed joint must fall within 10% of the reference hand size. Missed hands count against recall.",
        ),
        RECOVERY=chart(
            "Correct side after an event · %",
            "higher is better",
            [
                ("By 250 ms", "", 100 * rec[2] / rec[0], True),
                ("By clip end", "", 100 * rec[1] / rec[0], True),
            ],
            25,
            4,
            "{:.1f}%",
            "A track qualifies once there are three consecutive visible matches with the correct side. We time the first of those three.",
        ),
        REPAIRS=chart(
            "Controlled failures repaired · %",
            "higher is better",
            [
                (
                    "Swaps",
                    f'{stress["swaps_fixed"]+stress["incorrect"]} frames',
                    100
                    * stress["swaps_fixed"]
                    / (stress["swaps_fixed"] + stress["incorrect"]),
                    True,
                ),
                (
                    "Gaps",
                    f'{stress["gaps"]} hands',
                    100 * stress["repaired"] / stress["gaps"],
                    True,
                ),
            ],
            25,
            4,
            "{:.1f}%",
            "We swapped sides for three frames or removed one hand at a time. The auxiliary predictions still contained evidence of both hands.",
        ),
        PRECISION=chart(
            "Reconstructed joints within 20 mm · %",
            "higher is better",
            [
                (
                    "FenHands",
                    "Simulated gaps",
                    100 * stress["within_20"] / stress["joints"],
                    True,
                )
            ],
            25,
            4,
            "{:.2f}%",
            f'{stress["within_20"]:,} of {stress["joints"]:,} joints with a reference landed within 20 mm. Filling a gap can still leave a large pose error.',
        ),
        SHAPE=metric(
            "Aligned hand shape · 19 joints · mm",
            "pa_mpjpe_mm",
            2,
            4,
            "We align each matched hand for translation, rotation and scale before averaging joint errors. The GigaHands target is 6.30 mm.",
        ),
        HOT=chart(
            "HOT3D shape · 21 joints · mm",
            "lower is better",
            [
                (
                    "HART-21",
                    "98 published clips",
                    float(diagnostic["published_min"]),
                    False,
                ),
                ("FenHands", "12 local windows", float(diagnostic["FenHands"]), True),
            ],
            1,
            5,
            "{:.3f} mm",
            "Humyn reports a separate 21-joint result under the FAH protocol. Our local diagnostic uses different clips and reference boxes.",
        ),
        POSITION=chart(
            "GigaHands position error · 19 joints · mm",
            "lower is better",
            [
                ("Demo", "5 windows", s["studio"]["pilot"], True),
                ("Held-out subjects", "10 windows", s["studio"]["studio"], True),
                ("All subjects", "15 windows", value("GigaHands", "mpjpe_mm"), True),
            ],
            20,
            5,
            "{:.2f} mm",
            f'We held the studio subjects out of camera calibration. Position error includes depth and scale and averages over matched hands. Across all 15 windows, FenHands missed Humyn’s targets for shape error ({value("GigaHands","pa_mpjpe_mm"):.2f} vs 6.30 mm) and box AP50 ({value("GigaHands","box_ap50"):.2%} vs 65%).',
        ),
        RUNTIME=chart(
            "Full run time · seconds",
            "one Quadro RTX 6000",
            [
                (k, f'{r["frames"]} frames', r["seconds"], True)
                for k, r in runtime.items()
            ],
            30,
            5,
            "{:.1f} s",
            "One fresh process per clip, from launch through saving predictions. Includes loading weights, decoding, GPU lock waits and all inference passes. These short runs measure startup and processing together.",
        ),
    )
    template = (TOOLS / "evals_template.html").read_text()
    html = re.sub(r"@@([A-Z]+)@@", lambda m: str(values[m[1]]), template)
    if "@@" in html or re.search(r"\bv[23]\b", html, re.IGNORECASE):
        raise ValueError("Invalid article placeholder or model name")
    for src in re.findall(r'(?:src|poster)="(assets/[^"]+)"', html):
        if not (DOCS / src).is_file():
            raise FileNotFoundError(src)
    (DOCS / "ensemble.html").write_text(html)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--refresh",
        type=Path,
        help="Completed run with evaluation data and a comparison report",
    )
    args = cli.parse_args()
    snapshot = TOOLS / "eval_summary.json"
    if args.refresh:
        from measure_evals import measure

        data = measure(args.refresh)
        export(args.refresh / "HART21_V3.csv")
        snapshot.write_text(json.dumps(data, indent=2) + "\n")
    make_site(json.loads(snapshot.read_text()))
