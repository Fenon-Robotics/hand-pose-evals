"""Map local windows to activity and device groups without using model scores."""

from pathlib import Path

# Headsets verified by recording ID at https://explorer.projectaria.com/hot3d-aria/
ARIA = {
    "P0001_83b755aa",
    "P0001_95eabc0a",
    "P0003_5766eae8",
    "P0003_f4730606",
    "P0009_5bb7cc2a",
    "P0010_924e574e",
    "P0011_0c2d00ed",
    "P0011_76ea6d47",
    "P0014_65c6a968",
}

# Only literal task matches. Paper folding, keyboard use and kitchen cleaning
# are excluded from the cloth, music and cooking comparisons.
TASKS = {
    "assemble_disassemble_furniture_bench_lamp": "assembly",
    "assemble_disassemble_furniture_bench_chair": "assembly",
    "assemble_disassemble_furniture_bench_drawer": "assembly",
    "boil_serve_egg": "cooking",
    "pick_up_and_put_down_case_or_bag": "pick",
    "vertical_pick_place": "pick",
    "pick_place_food": "pick",
    "stock_unstock_fridge": "pick",
}


def groups(summary):
    slices = {}
    for name, clip in sorted(summary["clips"].items()):
        path = Path(name)
        ds = path.parent.name
        if ds == "EgoDex":
            key = TASKS.get(path.stem.split("__")[0])
        elif ds == "HOT3D" and path.stem.split("_seg_")[0] in ARIA:
            key = "aria"
        elif ds == "GigaHands":
            key = "studio"
        else:
            continue
        if key:
            r = clip["fusion"]
            slices.setdefault(key, []).append(
                dict(
                    source=path.stem,
                    matches=r["matched"],
                    references=r["references"],
                    pa_mpjpe_mm=r["pa_mpjpe_mm"],
                )
            )
    return slices
