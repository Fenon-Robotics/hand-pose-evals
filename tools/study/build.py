"""Build the public FenHands research note from its published CSVs, without GPU dependencies."""

import csv
import hashlib
import re
from collections import defaultdict
from html import escape as E
from pathlib import Path

T = Path(__file__).resolve().parent
D = T.parents[1] / "docs"
R = D / "replay"


def read(file):
    with (R / file).open() as f:
        return list(csv.DictReader(f))


if __package__:
    from .compare import (
        handedness,
        heatmap,
        score_tables,
        shape_slices,
        system_table,
        systems,
        write,
    )
else:
    from compare import (
        handedness,
        heatmap,
        score_tables,
        shape_slices,
        system_table,
        systems,
        write,
    )

icons = {
    "play": '<path class="playicon" fill="currentColor" d="M6 4L19 12 6 20Z"/><path class="pauseicon" stroke-width="4" d="M8 5V19M16 5V19"/>',
    "back": '<path d="M5 5v14M19 5L9 12l10 7Z"/>',
    "forward": '<path d="M19 5v14M5 5l10 7-10 7Z"/>',
    "expand": '<path d="M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6"/>',
}


def btn(kind, title):
    return f'<button type="button" title="{title}" aria-label="{title}" class="{kind}"><svg viewBox="0 0 24 24" aria-hidden="true">{icons[kind]}</svg></button>'


def clip(r):
    name, title, a, b, first, last = (
        r["id"],
        E(r["title"]),
        r["left"],
        r["right"],
        r["first"],
        r["last"],
    )
    ratio = r["width"] / r["height"]
    width = ratio
    cl = "single"
    label = "FenHands"
    return f"""<article class="clip">
<div class="player {cl}" tabindex="0" role="group" aria-label="{title} controls" id="clip-{name}" data-playing="false" data-speed="{r["speed"]}" data-first="{first}" data-outputs="{r["presence"]}" data-fps="{r["fps"]}" data-ratio="{ratio}" data-poster="{r["poster_frame"]}" style="--ratio:{width};--vid-ratio:{width};--band:{3100 / r["height"]:.5f}%">
<div class="screen">
<video data-src="replay/videos/{name}.mp4" poster="replay/videos/{name}.jpg" preload="none" playsinline muted loop aria-label="{label} · {title}"></video>
<div class="names"><span>FenHands</span></div>
</div>
<div class="error" hidden>Couldn’t load the video. Open this page in a browser that supports H.264 video.</div>
<div class="seek"><input type="range" aria-label="Source frame for {title}" min="0" max="{last - first}" step="1" value="0"></div>
<div class="controls">
{btn("play", "Play")}{btn("back", "Previous frame")}{btn("forward", "Next frame")}
<span class="frame"></span><span class="status"></span>
<button class="rate" title="Change playback speed" aria-label="Change playback speed">{r["speed"]}×</button>{btn("expand", "Enlarge video")}
</div>
</div>
<div class="caption"><h3>{title}</h3><a href="replay/videos/{name}.mp4" aria-label="Open FenHands video for {title}" target="_blank" rel="noopener">Frames {first}–{last} ↗</a></div>
<p class="sub">FenHands · Left in {a}/{r["frames"]} frames · Right in {b}/{r["frames"]}</p></article>"""


def bar_chart(data, ceiling=100, suffix="%", ticks=4):
    bars = []
    for label, number in data:
        length = 100 * number / ceiling
        assert 0 <= length <= 100
        bars.append(
            f'<div class="row ours"><div class="name">{label}</div><div class="plot"><i style="width:{length:.4f}%"></i><b style="left:{length:.4f}%">{number:.1f}{suffix}</b></div></div>'
        )
    axis = "".join(
        f'<span style="left:{100 * i / ticks}%">{ceiling * i / ticks:g}</span>'
        for i in range(ticks + 1)
    )
    return (
        f'<div class="chart" style="--t:{100 / ticks}%">'
        + "".join(bars)
        + f'<div class="row axis"><div></div><div class="plot">{axis}</div></div></div>'
    )


def motion(data):
    # Recall is traced from the later frame of each consecutive same-hand pair.
    vals = [100 * int(r["matched"]) / int(r["total"]) for r in data]
    xx = [94, 254, 414, 574]

    def y(v):
        return 215 - (v - 50) * 5

    svg = '<div class="wide"><svg viewBox="0 0 660 266" role="img" aria-label="FenHands wearer recall by hand speed">'
    for v in (50, 60, 70, 80, 90):
        svg += f'<path class="grid" d="M54 {y(v)}H650"/><text x="44" y="{y(v) + 4}" text-anchor="end">{v}%</text>'
    pts = " ".join(f"{x},{y(v)}" for x, v in zip(xx, vals))
    svg += f'<polyline points="{pts}" fill="none" stroke="var(--orange)" stroke-width="3"/>'
    for x, v, r in zip(xx, vals, data):
        svg += f'<circle cx="{x}" cy="{y(v)}" r="5" fill="var(--orange)"/><text x="{x}" y="{y(v) - 15}" text-anchor="middle">{v:.1f}%</text><text x="{x}" y="241" text-anchor="middle">{r["diagonals_per_second"]}</text>'
    return svg + "</svg></div>"


def render():
    rows = read("replays.csv")
    frames = defaultdict(list)
    for f in read("frames.csv"):
        frames[f["clip"]].append(f)
    assert len(rows) == len(frames) == len({r["rgb_sha256"] for r in rows}) == 28
    checkpoint = (T / "checkpoint.sha256").read_text().split()[0]
    assert {r["checkpoint_sha256"] for r in rows} == {checkpoint}
    for r in rows:
        n = r["id"]
        for (
            k
        ) in "frames first last source_width width height left right both none fps".split():
            r[k] = int(r[k])
        assert [int(f["source_frame"]) for f in frames[n]] == list(
            range(r["first"], r["last"] + 1)
        )
        r["presence"] = "".join(
            str(int(f["left_output"]) + 2 * int(f["right_output"])) for f in frames[n]
        )
        assert len(r["presence"]) == r["frames"]
        assert [int(f["video_frame"]) for f in frames[n]] == list(range(r["frames"]))
        for field, digits in (
            ("left", "13"),
            ("right", "23"),
            ("both", "3"),
            ("none", "0"),
        ):
            assert r[field] == sum(c in digits for c in r["presence"]), (n, field)
        assert (
            hashlib.sha256((R / "videos" / (n + ".mp4")).read_bytes()).hexdigest()
            == r["video_sha256"]
        )
        assert (R / "videos" / (n + ".jpg")).is_file()
    assert sum(r["frames"] for r in rows) == 3436
    assert all(
        int(r["source_width"]) == r["width"] and int(r["source_height"]) == r["height"]
        for r in rows
    )
    blocks = {
        "CSS": "\n".join(
            (T / f).read_text() for f in ["local.css", "base.css", "style.css"]
        ),
        "JS": (T / "player.js").read_text(),
        "HASH": rows[0]["checkpoint_sha256"],
        "CREDITS": (T / "credits.html").read_text(),
    }
    for name, i, j in [
        ("OVERLAP", 0, 4),
        ("TABLE", 4, 12),
        ("MOTION", 12, 14),
        ("CROSS", 14, 18),
        ("TRACK", 18, 26),
        ("STUDIO", 26, 28),
    ]:
        blocks[name] = "".join(map(clip, rows[i:j]))
    blocks["ROWS"] = "".join(
        f'<tr><td><a href="replay/videos/{r["id"]}.mp4">{E(r["title"])} · {E(r["source"][:8])}</a></td><td>{r["first"]}–{r["last"]}</td><td>{r["fps"]}</td><td>{r["left"]}</td><td>{r["right"]}</td><td>{r["none"]}</td></tr>'
        for r in rows
    )
    blocks["SPEED"] = motion(read("results/speed.csv"))
    measures = read("results/scores.csv")
    assert len(measures) == 27 and {m["checkpoint_sha256"] for m in measures} == {
        checkpoint
    }
    slices = shape_slices()
    tracking = systems()
    tested = [r for r in slices if r["windows"]]
    shape_lower = sum(r["FenHands_mm"] < float(r["HART-21_mm"]) for r in tested)
    side_lower = sum(
        float(a) < float(b)
        for a, b in zip(
            list(tracking[-1].values())[1:], list(tracking[-2].values())[1:]
        )
    )
    blocks["COUNT"] = str(sum(m["clears_target"] == "True" for m in measures))
    blocks["CROSS_FLIPS"], blocks["OVERLAP_FLIPS"] = list(tracking[-1].values())[-2:]
    lookup = {(r["dataset"], r["slice"]): r["FenHands_mm"] for r in tested}
    blocks["ASSEMBLY_MM"] = format(lookup["EgoDex", "Assembly and repair"], ".2f")
    blocks["STUDIO_MM"] = format(lookup["GigaHands", "Studio, random"], ".2f")
    blocks["SCORES"] = score_tables(measures)
    blocks["HEATMAP"] = heatmap(slices)
    blocks["SYSTEMS"] = system_table(tracking)
    blocks["CORRECT"] = system_table(handedness(), "handedness")
    conditions = {r["condition"]: r for r in read("results/conditions.csv")}
    blocks["GLOVE_RECALL"] = format(float(conditions["gloves"]["wearer_recall"]), ".1%")
    stats = [
        (
            f"{sum(r['clears_target'] == 'True' for r in measures)}/{len(measures)}",
            "published HART-21 targets cleared by FenHands on local samples",
        ),
        (
            f"{shape_lower}/{len(tested)}",
            "measured 3D slices with lower hand-shape error for FenHands",
        ),
        (
            f"{len(tracking[-1]) - 1 - side_lower}/5",
            "tracking measures with lower error or fewer flips for HART-21",
        ),
    ]
    blocks["STATS"] = "".join(
        f"<div><b>{v}</b><span>{txt}</span></div>" for v, txt in stats
    )
    groups = {r["clip"]: r for r in read("results/overlaps.csv")}
    bars = []
    for r in rows[:4]:
        g = groups[r["source"]]
        counts = [
            int(g[k])
            for k in ["matched", "missed_with_output", "missed_without_output"]
        ]
        total = sum(counts)
        tr = "".join(
            f'<i class="{style}" style="width:{100 * n / total:.4f}%">{n if n / total > 0.12 else ""}</i>'
            for style, n in zip(["kept", "taken", "lost"], counts)
            if n
        )
        bars.append(
            f'<div class="row stack ours"><div class="name">{r["title"]}<small>{total} hands</small></div><div class="track">{tr}</div><div class="big">{100 * counts[0] / total:.0f}%<small>Found</small></div></div>'
        )
    blocks["OVERLAP_CHART"] = "".join(bars)
    tasks = read("results/tasks.csv")
    assert [t["clip"] for t in tasks] == ["human_gen_1", "human_gen_2"]
    blocks["TASKS"] = bar_chart(
        [(r["title"], float(m["mpjpe_mm"])) for r, m in zip(rows[12:14], tasks)],
        40,
        "",
        4,
    )
    runtime = read("results/runtime.csv")
    assert [r["clip"] for r in runtime] == [r["id"] for r in rows]
    assert {r["checkpoint_sha256"] for r in runtime} == {checkpoint}
    for timing, video in zip(runtime, rows):
        assert timing["dataset"] == video["dataset"]
        assert int(timing["frames"]) == video["frames"]
        assert float(timing["seconds"]) > 0
    rates = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        g = [r for r in runtime if r["dataset"] == ds]
        rates.append(
            (ds, sum(int(r["frames"]) for r in g) / sum(float(r["seconds"]) for r in g))
        )
    blocks["ANALYSIS"] = (T / "analysis.html").read_text()
    blocks["RUNTIME"] = bar_chart(rates, 12, "")
    html = re.sub(
        r"@@([A-Z_]+)@@", lambda m: blocks[m[1]], (T / "article.html").read_text()
    )

    # A new checkpoint replaces files at the same Pages paths. Keep older cached
    # videos, posters and CSVs from appearing with a newer scorecard.
    return re.sub(
        r'"(replay/(?:videos/|results/)?[\w.-]+\.(?:jpg|mp4|csv))"',
        rf'"\1?run={checkpoint[:12]}"',
        html,
    )


if __name__ == "__main__":
    html = render()
    write("shape-slices.csv", shape_slices())
    write("systems.csv", systems())
    write("handedness.csv", handedness())
    (D / "index.html").write_text(html)
