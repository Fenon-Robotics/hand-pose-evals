"""Build a standalone GitHub Pages article from the checked-in benchmark results."""

import argparse
import csv
import json
import math
import re
import shutil
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "GigaHands",
    "EgoDex",
    "HOT3D",
    "InterHand2.6M",
    "EHLE",
    "EgoStandard",
    "Ego-Exo4D",
)
NAMES = {
    "recall": "Hand recall",
    "mpjpe_mm": "Position error",
    "pa_mpjpe_mm": "Shape error",
    "box_ap50": "Box AP50",
    "pck2d": "2D PCK",
    "pck20": "3D PCK at 20 mm",
    "wearer_recall": "Wearer recall",
    "wearer_ap50": "Wearer AP50",
    "kp_recall@0.1": "Keypoint recall",
}


def refresh(run, snapshot):
    def read(rel):
        return json.loads((run / rel).read_text())

    summary = read("summary.json")
    raw = [
        read("ehle/" + key + ".json")["views"]["left"]["groups"]
        for key in ("previous", "fusion")
    ]
    slices = {
        name: [g[key]["side_flips_per_100"] for g in raw]
        for name, key in [
            ("All sessions", "all"),
            ("Crossing", "condition=crossing"),
            ("Hand overlap", "condition=hand_overlap"),
            ("New sessions", "new"),
        ]
    }
    snapshot.write_text(
        json.dumps(
            dict(
                frames=summary["frames"],
                windows=len(summary["clips"]),
                sessions=raw[1]["all"]["clips"],
                flips=slices,
            ),
            indent=2,
        )
        + "\n"
    )


def score(value, unit):
    if not value:
        return "—"
    number = float(value)
    return f"{100*number:.2f}%" if unit == "fraction" else f"{number:.2f} mm"


def dataset_table(ds, rows):
    cells = []
    for row in rows:
        direction = "↓" if row["preferred"] == "lower" else "↑"
        unit = row["unit"]
        low, high = (score(row[k], unit) for k in ("published_min", "published_max"))
        target = low if low == high else f"{low} – {high}"
        cells.append(
            f'<tr><td>{escape(NAMES[row["metric"]])} {direction}</td><td>{score(row["v2_forward_depth"],unit)}</td><td>{score(row["v3"],unit)}</td><td>{target}</td></tr>'
        )
    count = int(rows[0]["local_windows"])
    scope = f"{count} local windows" if count else "Provider access required"
    return (
        f'<div class="dataset" data-name="{escape(ds)}"><p class="scope">{escape(ds)} · {scope} · '
        f'{rows[0]["published_clips"]} published clips</p><div class="tablewrap"><table aria-label="{escape(ds)} measurements">'
        '<thead><tr><th scope="col">Metric</th><th scope="col">v2</th><th scope="col">v3</th><th scope="col">HART-21 range</th></tr></thead>'
        f'<tbody>{"".join(cells)}</tbody></table></div></div>'
    )


def make_site(snapshot):
    with (ROOT / "HART21_V3.csv").open() as source:
        all_rows = list(csv.DictReader(source))
    groups = {ds: [r for r in all_rows if r["source"] == ds] for ds in DATASETS}
    measured = [r for rows in groups.values() for r in rows if r["v3"]]
    ahead = sum(
        (
            float(r["v3"]) < float(r["published_min"])
            if r["preferred"] == "lower"
            else float(r["v3"]) > float(r["published_max"])
        )
        for r in measured
    )
    chart = []
    maximum = max(1, math.ceil(max(max(pair) for pair in snapshot["flips"].values())))
    for name, values in snapshot["flips"].items():
        bars = "".join(
            f'<div class="bar" aria-label="{label} {value:.2f}"><i class="{color}" style="width:{value*100/maximum:.4f}%"></i><b>{value:.2f}</b></div>'
            for value, color, label in zip(values, ["grey", "orange"], ["v2", "v3"])
        )
        chart.append(
            f'<div class="barrow"><span>{escape(name)}</span><div class="barpair">{bars}</div></div>'
        )
    cards = []
    for key, title in (
        ("mpjpe_mm", "Mean position error"),
        ("pa_mpjpe_mm", "Aligned shape error"),
    ):
        row = next(r for r in groups["GigaHands"] if r["metric"] == key)
        vals = [float(row[k]) for k in ("v2_forward_depth", "v3")]
        cards.append(
            f'<figure class="metric"><h3>{title}</h3><p class="reading">{vals[0]:.2f}<small>→</small><span class="new">{vals[1]:.2f}</span><small>mm</small></p><figcaption class="unit">v2 → v3 · lower is better</figcaption></figure>'
        )
    replacements = dict(
        WINDOWS=snapshot["windows"],
        FRAMES=f"{snapshot['frames']:,}",
        DATASETS=len({r["source"] for r in measured}),
        SESSIONS=snapshot["sessions"],
        FLIPS="".join(chart),
        STUDIO="".join(cards),
        AHEAD=ahead,
        MEASURED=len(measured),
        OPTIONS="".join(f"<option>{escape(ds)}</option>" for ds in DATASETS),
        TABLES="".join(dataset_table(ds, rows) for ds, rows in groups.items()),
    )
    page = (ROOT / "tools/evals_template.html").read_text()
    page = re.sub("@@([A-Z]+)@@", lambda m: str(replacements[m.group(1)]), page)
    (ROOT / "docs/index.html").write_text(page)
    shutil.copyfile(ROOT / "HART21_V3.csv", ROOT / "docs/HART21_V3.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refresh", type=Path, help="path to the verified v3 run")
    args = cli.parse_args()
    snapshot = ROOT / "tools/eval_summary.json"
    if args.refresh:
        refresh(args.refresh, snapshot)
    make_site(json.loads(snapshot.read_text()))
