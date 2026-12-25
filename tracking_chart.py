"""Paired confidence intervals using each of 20 source sessions once."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker


def draw(root):
    paired = json.loads((root / "ehle/paired.json").read_text())
    for f in Path("/usr/share/fonts/truetype/lato").glob("*.ttf"):
        fm.fontManager.addfont(f)
    if "Lato" in {f.name for f in fm.fontManager.ttflist}:
        plt.rcParams.update({"font.family": "Lato"})
    navy = "#112B3C"
    gray = "#486070"
    line = "#DBE4E9"
    teal = "#007567"
    red = "#AE4221"
    fig = plt.figure(figsize=(11, 6.4), dpi=155)
    fig.text(
        0.04,
        0.929,
        "Hand tracking on 20 EHLE sessions",
        fontsize=22,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.04,
        0.873,
        "Change from the previous ensemble with paired 95% bootstrap intervals. Each session contributes one clip.",
        fontsize=11.8,
        color=gray,
    )
    rows = [
        ("all", "All clips"),
        ("holdout", "New sessions"),
        ("crossing", "Crossing"),
        ("hand_overlap", "Overlap"),
        ("bystander", "Bystanders"),
    ]
    fig.text(0.04, 0.766, "Full clips", weight="bold", fontsize=12, color=navy)
    for i, (key, title) in enumerate(rows):
        y = 0.69 - i * 0.106
        fig.text(
            0.04,
            y,
            title,
            va="center",
            color=navy,
            fontsize=11.8,
            weight="bold" if not i else "normal",
        )
        fig.text(
            0.205,
            y,
            str(paired[key]["sessions"]),
            ha="right",
            va="center",
            color=gray,
            fontsize=11.8,
        )
        if i:
            fig.add_artist(
                plt.Line2D(
                    [0.04, 0.95],
                    [y + 0.053] * 2,
                    transform=fig.transFigure,
                    lw=0.72,
                    color=line,
                    zorder=-1,
                )
            )
    fig.text(0.205, 0.766, "N", ha="right", color=gray, fontsize=11.8)
    for j, (key, label, sign, limits, step) in enumerate(
        [
            ("kp_recall@0.1", "Keypoint recall gain", 1, (-5, 16), 5),
            ("side_error", "Side error reduction", -1, (-1.5, 5.5), 1),
            ("side_flips_per_100", "Fewer side flips per 100", -1, (-1.5, 5.5), 1),
        ]
    ):
        left = 0.245 + 0.245 * j
        ax = fig.add_axes([left, 0.213, 0.208, 0.53], facecolor="none")
        fig.text(left, 0.766, label, weight="bold", fontsize=11.7, color=navy)
        ax.axvline(0, lw=1.3, c="#82909D")
        for i, (group, title) in enumerate(rows):
            row = paired[group]["full"][key]
            delta = sign * row["delta"]
            ci = row["ci95"]
            clr = teal if delta >= 0 else red
            if ci:
                interval = sorted(sign * v for v in ci)
                ax.plot(interval, [i, i], color=clr, lw=2, solid_capstyle="round")
            ax.scatter(
                [delta], [i], s=50, color=clr, edgecolors="white", lw=0.8, zorder=3
            )
            ax.annotate(
                f"{delta:+.2f}",
                (delta, i),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color=clr,
                fontsize=9.5,
                weight="bold",
            )
        ax.set_xlim(*limits)
        ax.set_ylim(4.5, -0.5)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(axis="x", length=0, colors=gray, labelsize=10)
        ax.set_xlabel(
            "Percentage points" if j < 2 else "Flips per 100 pairs",
            color=gray,
            fontsize=10.5,
        )
    fig.text(
        0.04,
        0.073,
        "Right of zero favors v2. Condition groups overlap. Intervals use 10,000 paired session resamples.",
        fontsize=11,
        color=navy,
    )
    fig.text(
        0.04,
        0.029,
        "Both systems ran on the same left-view clips. Humyn’s HART-21 results use a different sample.",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig("TRACKING_RESULTS.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("runs/v2"))
