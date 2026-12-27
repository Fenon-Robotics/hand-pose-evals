"""Compare one checkpoint to Humyn's published slice estimates and system rows."""

import csv
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs/replay/results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (RESULTS / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups():
    # Use the study's existing, preassigned task categories and window IDs.
    by_group = defaultdict(list)
    windows = read(RESULTS / "shape-windows.csv")
    for w in windows:
        n = w["clip"]
        sample = w["sample"]
        keys = []
        if sample == "EgoDex":
            task = n.split("_", 1)[1].split("__")[0]
            if task.startswith("assemble_disassemble_furniture_bench_"):
                keys = ["assembly"]
            elif task == "boil_serve_egg":
                keys = ["cooking"]
            elif task in {
                "pick_up_and_put_down_case_or_bag",
                "vertical_pick_place",
                "pick_place_food",
                "stock_unstock_fridge",
            }:
                keys = ["pick"]
        elif sample == "EgoDex supplemental":
            keys = [n.removeprefix("tasks_")]
        elif sample == "HOT3D":
            keys = ["aria"]
        elif sample == "HOT3D supplemental":
            keys = ["hard"] if n.startswith("hot_aria_") else ["quest"]
        elif sample == "InterHand2.6M supplemental":
            keys = ["hour"]
            if int(n.split("_")[1]) < 20:
                keys.append("ten")
        elif sample == "GigaHands":
            keys = ["studio"]
        for key in keys:
            by_group[key].append(w)
    assert {k: len(v) for k, v in by_group.items()} == dict(
        assembly=3,
        cooking=1,
        pick=4,
        fold_stack_unstack_unfold_cloths=1,
        play_piano=1,
        aria=12,
        hard=7,
        quest=6,
        hour=120,
        ten=20,
        studio=15,
    )
    return by_group


def shape_slices():
    local = groups()
    output = []
    for h in read(ROOT / "tools/hart_shape.csv"):
        windows = local.get(h["local_group"], [])
        count = sum(int(w["matched"]) for w in windows)
        value = (
            sum(float(w["pa_mpjpe_mm"] or 0) * int(w["matched"]) for w in windows)
            / count
            if count
            else None
        )
        output.append(
            dict(
                **h,
                FenHands_mm=value if value is not None else "",
                difference_mm=value - float(h["HART-21_mm"]) if value is not None else "",
                windows=len(windows),
                matched_hands=count,
                reference_hands=sum(int(w["references"]) for w in windows),
            )
        )
    return output


def systems():
    # Non-FenHands rows transcribed from Humyn's EHLE comparison table.
    rows = [
        ["RopediaXHand-Mono", "1.5", "0.2", "0.7", "0.43", "0.60"],
        ["HaMeR", "6.1", "2.1", "2.8", "2.68", "3.17"],
        ["EgoHand-v1", "17.1", "3.5", "19.8", "3.60", "2.33"],
        ["Humyn HART-21", "0.4", "0.1", "1.2", "0.26", "0.32"],
    ]
    c = {r["condition"]: r for r in read(RESULTS / "conditions.csv")}
    errors = [
        f"{100 * float(c[k]['side_error']):.2f}"
        for k in ["bystander", "gloves", "crossing"]
    ]
    flips = [
        f"{float(c[k]['side_flips_per_100']):.2f}" for k in ["crossing", "hand overlap"]
    ]
    rows.append(["FenHands", *errors, *flips])
    names = [
        "System",
        "Side error, bystanders (%)",
        "Side error, gloves (%)",
        "Side error, crossing (%)",
        "Flips per 100, crossing",
        "Flips per 100, overlapping",
    ]
    return [dict(zip(names, r, strict=True)) for r in rows]


def handedness():
    # HART-21 reports the share of correct side assignments by EHLE condition.
    published = [
        ("no hands", "No hands", 100.0),
        ("low quality", "Low quality", 99.9),
        ("gloves", "Gloves", 99.9),
        ("frame boundary", "Frame edge", 99.9),
        ("hand object", "Object occlusion", 99.7),
        ("bystander", "Bystanders", 99.6),
        ("crossing", "Crossing", 98.8),
        ("hand overlap", "Overlap", 98.4),
    ]
    local = {r["condition"]: r for r in read(RESULTS / "conditions.csv")}
    hart = {"System": "Humyn HART-21"}
    fen = {"System": "FenHands"}
    for key, label, target in published:
        r = local[key]
        column = f"{label} ({r['clips']} local clips)"
        hart[column] = f"{target:.1f}%"
        fen[column] = f"{100 * (1 - float(r['side_error'])):.2f}%"
    return [hart, fen]


def system_table(rows, table_id="systems"):
    head = "".join(f'<th scope="col">{escape(k)}</th>' for k in rows[0])
    body = ""
    for r in rows:
        name, *vals = r.values()
        body += (
            f'<tr><th scope="row">{name}</th>'
            + "".join(f"<td>{v}</td>" for v in vals)
            + "</tr>"
        )
    return f'<div class="paper wide"><table id="{table_id}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def heatmap(rows):
    def cell(x, meta):
        t = min(1, max(0, (float(x) - 4) / 11))
        return f'<td style="background:rgb(255 {round(238 - 133 * t)} {round(227 - 170 * t)})"><b>{float(x):.2f} mm</b><small>{meta}</small></td>'

    out = ""
    prev = None
    for r in rows:
        if prev != r["dataset"]:
            prev = r["dataset"]
            out += f'<tr class="dataset"><th colspan="3">{prev}</th></tr>'
        ci = f"[{r['ci95_low']}, {r['ci95_high']}]" if r["ci95_low"] else "No interval"
        h = cell(r["HART-21_mm"], ci)
        n = int(r["windows"])
        if n:
            gap = r["difference_mm"]
            direction = "lower" if gap < 0 else "higher" if gap > 0 else "equal"
            f = cell(
                r["FenHands_mm"],
                f'<span class="difference">{abs(gap):.2f} mm {direction}</span>'
                f"{n} window{'s' if n != 1 else ''} · {int(r['matched_hands']):,} matches",
            )
        else:
            f = '<td class="missing">Untested</td>'
        out += f'<tr class="slice"><th scope="row">{escape(r["slice"])}</th>{h}{f}</tr>'
    return out


def score_tables(measures):
    panels = []
    for ds in dict.fromkeys(r["dataset"] for r in measures):
        data = [r for r in measures if r["dataset"] == ds]

        def num(r, k):
            v = float(r[k])
            return f"{v:.2f} mm" if r["unit"] == "mm" else f"{100 * v:.2f}%"

        heads = '<th scope="col">System</th>' + "".join(
            f"""<th scope="col">{escape(r["label"])} {"↑" if r["direction"] == "higher" else "↓"}</th>"""
            for r in data
        )
        hart = "".join(f"<td>{num(r, 'target')}</td>" for r in data)
        fen = ""
        cleared = 0
        for r in data:
            higher = r["direction"] == "higher"
            gap = (float(r["fenhands"]) - float(r["target"])) * (
                1 if r["unit"] == "mm" else 100
            )
            good = gap > 0 if higher else gap < 0
            assert good == (r["clears_target"] == "True")
            cleared += int(good)
            unit = "mm" if r["unit"] == "mm" else "pp"
            fen += f"<td>{num(r, 'fenhands')}<small>{gap:+.2f} {unit}</small></td>"
        panels.append(f'''<div class="score-block"><div class="label"><span>{ds} · {cleared}/{len(data)} targets cleared</span><em>{data[0]["hart_clips"]} HART-21 clips / {data[0]["local_windows"]} local windows</em></div>
<div class="wide paper"><table class="scores" aria-label="{ds} benchmark"><thead><tr>{heads}</tr></thead><tbody>
<tr><th scope="row">Humyn HART-21</th>{hart}</tr><tr><th scope="row">FenHands</th>{fen}</tr></tbody></table></div></div>''')
    return "".join(panels)
