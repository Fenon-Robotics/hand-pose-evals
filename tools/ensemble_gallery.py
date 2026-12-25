"""Static, self-contained links for the ensemble player, including no-script access."""

import csv
from html import escape

TITLES = {
    "EHLE": ["Sorting pieces", "Two sets of hands", "Across the table", "Turning away"],
    "EgoHands": [
        "Chess · living room",
        "Puzzle · courtyard",
        "Chess · living room",
        "Chess · office",
        "Puzzle · courtyard",
        "Jenga · courtyard",
        "Jenga · living room",
        "Jenga · living room",
    ],
    "Gen-HumanEgo": ["Kitchen", "Salon"],
}


def gallery(docs):
    with (docs / "ensemble.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len({r["clip"] for r in rows}) != len(rows) or len(rows) != 14:
        raise ValueError("Expected exactly 14 different camera windows")
    groups, tiles = [], []
    for ds, titles in TITLES.items():
        subset = [r for r in rows if r["dataset"] == ds]
        groups.append(
            f'<button type="button" data-group="{ds}">{ds} <small>{len(subset)}</small></button>'
        )
        for i, (row, title) in enumerate(zip(subset, titles, strict=True), 1):
            stem = escape(row["clip"])
            base = "assets/ensemble/" + stem
            for suffix in (".mp4", "-pair.mp4", ".jpg"):
                if not (docs / (base + suffix)).is_file():
                    raise FileNotFoundError(base + suffix)
            caption = f"{i:02d} · {title}"
            tiles.append(
                f'<a href="{base}.mp4" data-id="{stem}" data-group="{ds}" '
                f'data-empty="{int(row["frames_without_pose"])}" '
                f'data-reference="{escape(row["reference"])}" data-frames="{int(row["frames"])}" '
                f'data-fps="{int(row["fps"])}" data-label="{caption}" aria-label="{ds} {caption}">'
                f'<img alt="" src="{base}.jpg" loading="lazy"><span>{caption}</span></a>'
            )
    first = "assets/ensemble/" + rows[0]["clip"]
    return dict(
        GROUPS="".join(groups),
        TILES="".join(tiles),
        FIRST=first,
        GALLERYFRAMES=f'{sum(int(r["frames"]) for r in rows):,}',
    )
