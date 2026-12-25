"""Export local measurements beside published ranges, without assigning wins."""

from pathlib import Path
import csv
import json


def export(base=Path("runs/v2")):
    published = json.loads(Path("published.json").read_text())
    pooled = json.loads((base / "pooled.json").read_text())
    forward = json.loads(Path("runs/forward_depth/pooled.json").read_text())
    ehle = {
        k: json.loads((base / f"ehle/{k}.json").read_text())["views"]["left"]["groups"]
        for k in ("v1", "v2")
    }
    with Path("HART21_REFERENCE.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source",
                "metric",
                "unit",
                "preferred",
                "published_clips",
                "published_min",
                "published_max",
                "local_windows",
                "local_v1",
                "local_v2",
                "local_v2_forward_depth",
                "comparison_limit",
            ]
        )
        for ds, (count, *ranges) in published["sets"].items():
            stats = pooled["sets"].get(ds)
            for key, limits in zip(published["metric_order"][1:], ranges):
                if limits is None:
                    continue
                low = key.endswith("_mm")
                if ds == "EHLE":
                    field = {
                        "recall": "wearer_recall",
                        "pck2d": "kp_recall@0.1",
                        "box_ap50": "wearer_ap50",
                    }[key]
                    values = [ehle[k]["all"][field] for k in ("v1", "v2")]
                    n = ehle["v2"]["all"]["clips"]
                    note = "Different samples. Official public EHLE evaluator on local sessions."
                    key = field
                elif stats:
                    values = [stats[k][key] for k in ("previous", "fusion")]
                    n = stats["clips"]
                    note = "Different samples and local scoring."
                    if ds == "HOT3D":
                        note += " Fitted MANO vs native labels."
                    if ds == "GigaHands":
                        note += " Related camera calibration. Disputed labels."
                else:
                    n = 0
                    values = [None, None]
                    note = "No approved local dataset access."
                writer.writerow(
                    [
                        ds,
                        key,
                        "mm" if low else "fraction",
                        "lower" if low else "higher",
                        count,
                        *limits,
                        n,
                        *values,
                        forward["sets"][ds]["fusion"][key] if stats else values[1],
                        note,
                    ]
                )
        for group, key, ref in [
            ("crossing", "side_flips_per_100", 0.26),
            ("hand_overlap", "side_flips_per_100", 0.32),
            ("crossing", "side_error", 0.012),
            ("hand_overlap", "side_error", 0.016),
            ("bystander", "side_error", 0.004),
            ("gloves", "side_error", 0.001),
            ("low_quality", "side_error", 0.001),
            ("frame_boundary", "side_error", 0.001),
            ("hand_object", "side_error", 0.003),
            ("no_hands", "side_error", 0.0),
            ("gloves", "wearer_recall", 0.858),
            ("no_hands", "fp_per_image_no_hands_window", 0.012),
        ]:
            data = [ehle[k].get("condition=" + group, {}) for k in ("v1", "v2")]
            units = {
                "side_flips_per_100": "per 100 pairs",
                "fp_per_image_no_hands_window": "per frame",
            }.get(key, "fraction")
            writer.writerow(
                [
                    "EHLE " + group,
                    key,
                    units,
                    "higher" if key == "wearer_recall" else "lower",
                    None,
                    ref,
                    ref,
                    data[1].get("clips", 0),
                    *[r.get(key) for r in data],
                    data[1].get(key),
                    "Different samples or condition absent.",
                ]
            )
        for key, ref in [
            ("recall", 0.94),
            ("box_ap50", 0.93),
            ("pck2d", 0.88),
            ("pck20", 0.34),
        ]:
            d = pooled["sets"]["InterHand2.6M"]
            writer.writerow(
                [
                    "InterHand2.6M alternate",
                    key,
                    "fraction",
                    "higher",
                    None,
                    ref,
                    ref,
                    d["clips"],
                    d["previous"][key],
                    d["fusion"][key],
                    forward["sets"]["InterHand2.6M"]["fusion"][key],
                    "Separate Humyn detector experiment. Different local samples.",
                ]
            )
        d = pooled["local_21"]
        writer.writerow(
            [
                "HOT3D FAH protocol",
                "pa_mpjpe_21",
                "mm",
                "lower",
                98,
                3.979,
                3.979,
                pooled["sets"]["HOT3D"]["clips"],
                d["previous"]["pa21"],
                d["fusion"]["pa21"],
                forward["local_21"]["fusion"]["pa21"],
                "Different samples and reference boxes. Local 21-joint diagnostic.",
            ]
        )


if __name__ == "__main__":
    export()
