"""Build side-by-side FenHands and published HART-21 tables.

Humyn's EHLE system table and 3D heatmap are transcribed from
https://humynlabs.ai/humyn-hart-21. No HART-21 predictions are available.
"""

import csv
import json
import math
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "archive"
HART = "Humyn HART-21"
FEN = "FenHands"
BASELINES = [
    ("RopediaXHand-Mono", "1.5", "0.2", "0.7", "0.43", "0.60"),
    ("ViDiHand2", "0.6", "0.1", "0.6", "0.40", "1.08"),
    ("HaMeR", "6.1", "2.1", "2.8", "2.68", "3.17"),
    ("EgoHand-v1", "17.1", "3.5", "19.8", "3.60", "2.33"),
]
SETS = (
    "EgoDex",
    "HOT3D",
    "GigaHands",
    "InterHand2.6M",
    "EHLE",
    "EgoStandard",
    "Ego-Exo4D",
)
KEYS = ("recall", "pa_mpjpe_mm", "mpjpe_mm", "box_ap50", "pck2d", "pck20")


def write_csv(name, rows):
    with (DOCS / name).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def model_table(title, columns, rows, style=""):
    assert rows[-1][0] == FEN
    head = "".join(f'<th scope="col">{col}</th>' for col in columns)
    body = []
    for row in rows:
        model, *cells = row
        assert len(row) == len(columns)
        cls = "fen" if model == FEN else "hart" if model == HART else ""
        values = "".join(
            f'<td data-label="{escape(label)}">{value}</td>'
            for label, value in zip(columns[1:], cells)
        )
        body.append(f'<tr class="{cls}"><th scope="row">{model}</th>{values}</tr>')
    return (
        f'<div class="table-frame {style}"><table aria-label="{escape(title)}">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def systems(table):
    columns = [
        "System",
        "Side error, bystanders (%)",
        "Side error, gloves (%)",
        "Side error, crossing (%)",
        "Flips per 100, crossing",
        "Flips per 100, overlap",
    ]
    records = [
        table["EHLE " + condition, metric]
        for condition, metric in (
            ("bystander", "side_error"),
            ("gloves", "side_error"),
            ("crossing", "side_error"),
            ("crossing", "side_flips_per_100"),
            ("hand_overlap", "side_flips_per_100"),
        )
    ]

    def values(k):
        return [
            (
                f"{float(r[k])*100:.{1 if k=='published_min' else 2}f}"
                if r["unit"] == "fraction"
                else f"{float(r[k]):.2f}"
            )
            for r in records
        ]

    rows = [*BASELINES, (HART, *values("published_min")), (FEN, *values(FEN))]
    write_csv("ehle-systems.csv", [columns, *rows])
    return model_table("EHLE side errors and side flips", columns, rows, "systems")


def score(row, local):
    if not row:
        return "n/a"
    if local and not row[FEN]:
        return "—"

    def fmt(n):
        if row["unit"] == "fraction":
            return f"{100*float(n):.2f}".rstrip("0").rstrip(".")
        return f"{float(n):.2f}" if local else n

    if local:
        return fmt(row[FEN]) + ("%" if row["unit"] == "fraction" else "")
    a, b = map(fmt, (row["published_min"], row["published_max"]))
    return (a if a == b else f"{a}–{b}") + ("%" if row["unit"] == "fraction" else "")


def datasets(table):
    blocks = []
    columns = [
        "System",
        "Clips",
        "Recall ↑",
        "Shape mm ↓",
        "Position mm ↓",
        "Box AP50 ↑",
        "2D PCK ↑",
        "PCK 20 mm ↑",
    ]
    for ds in SETS:
        keys = (
            KEYS
            if ds != "EHLE"
            else ("wearer_recall", None, None, "wearer_ap50", "kp_recall@0.1", None)
        )
        metrics = [table.get((ds, k)) for k in keys]
        base = metrics[0]
        rows = [(HART, base["published_clips"], *[score(m, False) for m in metrics])]
        if ds == "InterHand2.6M":
            rows.append(
                (
                    "HART-21 · alt.",
                    "—",
                    *[
                        (
                            score(table.get((ds + " alternate", k)), False)
                            if k not in ("mpjpe_mm", "pa_mpjpe_mm")
                            else "—"
                        )
                        for k in keys
                    ],
                )
            )
        rows.append((FEN, base["local_windows"], *[score(m, True) for m in metrics]))
        labels = (
            columns
            if ds != "EHLE"
            else [*columns[:6], "Keypoint recall ↑", columns[-1]]
        )
        blocks.append(f"<h3>{ds}</h3>" + model_table(ds, labels, rows, "dataset-table"))
    return "".join(blocks)


def heat_cell(value, note):
    if value is None:
        return '<td class="missing" aria-label="Dataset access required"><a href="#access">Access required</a></td>'
    t = min(1, max(0, (float(value) - 4) / 11))
    color = tuple(
        round(a + (b - a) * t) for a, b in zip((255, 242, 234), (255, 105, 53))
    )
    return f'<td style="background:rgb{color}"><b>{float(value):.2f} mm</b><small>{note}</small></td>'


SUPPLEMENTAL = {
    "hard": (
        "HOT3D",
        "Hard clips",
        30,
        "Labeled Aria training split. Six local difficulty selections and an easier control.",
    ),
    "quest": (
        "HOT3D",
        "Quest 3",
        30,
        "Labeled Quest 3 training split. Central windows from the left monochrome camera.",
    ),
    "ten": (
        "InterHand2.6M",
        "10 camera minutes",
        1,
        "First 20 views from the one-hour sample, one frame per second.",
    ),
    "hour": (
        "InterHand2.6M",
        "60 camera minutes",
        1,
        "120 views, one frame per second. Includes multiple cameras filming the same actions.",
    ),
}


def supplemental(sources):
    rows = [
        [
            "dataset",
            "local_sample",
            "fps",
            "windows",
            "frames",
            "matched_hands",
            "reference_hands",
            "recall",
            "pa_mpjpe_mm",
            "mpjpe_mm",
            "box_ap50",
            "pck2d",
            "pck20",
            "scope",
        ]
    ]
    individual = [
        [
            "window",
            "local_group",
            "frames",
            "matched_hands",
            "reference_hands",
            "pa_mpjpe_mm",
        ]
    ]
    for batch in ("hot", "inter"):
        run = json.loads((HERE / f"{batch}_results.json").read_text())
        for name, item in run["windows"].items():
            individual.append(
                [
                    name,
                    " + ".join(item["slices"]),
                    item["frames"],
                    item["matches"],
                    item["references"],
                    item["pa_mpjpe_mm"],
                ]
            )
        for key, totals in run["totals"].items():
            ds, label, fps, scope = SUPPLEMENTAL[key]
            windows = [
                dict(source=name, **item)
                for name, item in run["windows"].items()
                if key in item["slices"]
            ]
            sources[key] = windows
            for name, col in [
                ("frames", "frames"),
                ("matches", "matched"),
                ("references", "references"),
            ]:
                if sum(w[name] for w in windows) != totals[col]:
                    raise ValueError(f"{key}: inconsistent {col}")
            if not math.isclose(
                sum(w["matches"] * (w["pa_mpjpe_mm"] or 0) for w in windows),
                totals["matched"] * totals["pa_mpjpe_mm"],
            ):
                raise ValueError(f"{key}: inconsistent matched-hand error")
            rows.append(
                [
                    ds,
                    label,
                    fps,
                    len(windows),
                    *[
                        totals[k]
                        for k in (
                            "frames",
                            "matched",
                            "references",
                            "recall",
                            "pa_mpjpe_mm",
                            "mpjpe_mm",
                            "box_ap50",
                            "pck2d",
                            "pck20",
                        )
                    ],
                    scope,
                ]
            )
    write_csv(
        "supplemental.csv", [rows[0], *sorted(rows[1:], key=lambda r: (r[0], r[4]))]
    )
    write_csv("slice-windows.csv", individual)


def heatmap(s):
    sources = s["shape_groups"].copy()
    supplemental(sources)
    extra = json.loads((HERE / "egodex_slices.json").read_text())
    sources.update({k: [v] for k, v in extra.items()})
    with (HERE / "hart_shape.csv").open() as f:
        records = list(csv.DictReader(f))
    assert (
        len(records) == 20 and len({(r["dataset"], r["slice"]) for r in records}) == 20
    )
    out = [
        [
            "dataset",
            "slice",
            "HART-21_mm",
            "HART-21_95_low",
            "HART-21_95_high",
            "FenHands_mm",
            "windows",
            "matched_hands",
            "reference_hands",
            "local_sources",
            "scope",
        ]
    ]
    sections = []
    measured = 0
    ahead = 0
    for ds in dict.fromkeys(r["dataset"] for r in records):
        lines = []
        for rec in records:
            if rec["dataset"] != ds:
                continue
            label, hart, lo, hi, key = [
                rec[k]
                for k in ("slice", "HART-21_mm", "ci95_low", "ci95_high", "local_group")
            ]
            rows = sources[key] if key else []
            n = sum(r["matches"] for r in rows)
            refs = sum(r["references"] for r in rows)
            local = (
                sum(r["pa_mpjpe_mm"] * r["matches"] for r in rows if r["matches"]) / n
                if n
                else None
            )
            interval = f"[{lo}, {hi}]" if lo else "No interval"
            note = f'{len(rows)} window{"s" if len(rows)!=1 else ""} · {n:,} matches'
            if local is not None:
                measured += 1
                ahead += int(local < float(hart))
            if key in SUPPLEMENTAL:
                scope = SUPPLEMENTAL[key][3]
                note = f"{n:,}/{refs:,} matched · {SUPPLEMENTAL[key][2]}&nbsp;Hz"
            elif key in extra:
                note += " *"
                scope = "Supplemental EgoDex test window"
            elif key == "studio":
                note = f"{len(rows)} windows · pooled"
                scope = "Pooled demo and studio windows, different sampling"
            elif key == "aria":
                scope = "Fitted landmarks, different samples"
            elif not rows:
                scope = "Dataset access required"
            else:
                scope = "Local task grouping, different samples"
            lines.append(
                f'<tr><th scope="row">{escape(label)}</th>{heat_cell(hart,interval)}{heat_cell(local,note)}</tr>'
            )
            out.append(
                [
                    ds,
                    label,
                    hart,
                    lo,
                    hi,
                    local,
                    len(rows),
                    n if rows else "",
                    refs if rows else "",
                    " | ".join(r["source"] for r in rows),
                    scope,
                ]
            )
        sections.append(
            f'<tbody><tr><th colspan="3" scope="rowgroup">{ds}</th></tr>{"".join(lines)}</tbody>'
        )
    write_csv("shape-slices.csv", out)
    return (
        measured,
        ahead,
        (
            '<table class="heatmap" aria-label="Hand shape error by 3D slice"><thead><tr>'
            '<th scope="col">3D slice</th><th scope="col">Humyn HART-21</th><th scope="col">FenHands</th></tr></thead>'
            + "".join(sections)
            + "</table>"
        ),
    )


def comparisons(s, table):
    measured, ahead, slices = heatmap(s)
    jitter = s["jitter"]
    motion = model_table(
        "Jitter in millimetres per frame squared",
        ["System", "Published range", *jitter],
        [
            ("Reference labels", "1.83–2.23", *(["—"] * len(jitter))),
            (HART, "1.35–1.90", *(["—"] * len(jitter))),
            (FEN, "—", *[f"{v:.2f}" for v in jitter.values()]),
        ],
        "jitter",
    )
    return dict(
        SYSTEMS=systems(table),
        DATASETTABLES=datasets(table),
        SLICES=slices,
        COVERED=measured,
        LOWER=ahead,
        JITTER=motion,
    )
