"""Regression checks for the checked-in, single-model article."""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "archive"


def read_csv(name):
    with (DOCS / name).open() as f:
        return list(csv.DictReader(f))


class TestComparisons(unittest.TestCase):
    def test_system_table(self):
        rows = read_csv("ehle-systems.csv")
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            list(rows[-2].values()),
            ["Humyn HART-21", "0.4", "0.1", "1.2", "0.26", "0.32"],
        )
        self.assertEqual(
            list(rows[-1].values()),
            ["FenHands", "4.13", "0.00", "3.19", "1.19", "3.20"],
        )

    def test_slices(self):
        rows = read_csv("shape-slices.csv")
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(bool(r["FenHands_mm"]) for r in rows), 11)
        for r in rows:
            if r["HART-21_95_low"]:
                self.assertLessEqual(float(r["HART-21_95_low"]), float(r["HART-21_mm"]))
                self.assertGreaterEqual(
                    float(r["HART-21_95_high"]), float(r["HART-21_mm"])
                )
            self.assertEqual(bool(r["FenHands_mm"]), bool(r["local_sources"]))
            if r["dataset"] in ("EgoStandard", "Ego-Exo4D"):
                self.assertFalse(r["FenHands_mm"])
        # Two complete local groups must reproduce the original pooled scores.
        main = {
            r["source"]: r
            for r in read_csv("fenhands.csv")
            if r["metric"] == "pa_mpjpe_mm"
        }
        for ds in ("HOT3D", "GigaHands"):
            (r,) = [
                r
                for r in rows
                if r["dataset"] == ds
                and (ds != "HOT3D" or r["slice"] == "Aria glasses")
            ]
            self.assertAlmostEqual(float(r["FenHands_mm"]), float(main[ds]["FenHands"]))
            self.assertEqual(r["windows"], main[ds]["local_windows"])

    def test_supplemental_samples(self):
        rows = read_csv("shape-slices.csv")
        extra = json.loads((ROOT / "tools/egodex_slices.json").read_text())
        for v in extra.values():
            (match,) = [r for r in rows if r["local_sources"] == v["source"]]
            self.assertEqual(v["frames"], 41)
            self.assertAlmostEqual(float(match["FenHands_mm"]), v["pa_mpjpe_mm"])
        self.assertEqual(len(read_csv("fenhands.csv")), 56)

    def test_extra_windows(self):
        rows = read_csv("slice-windows.csv")
        self.assertEqual(len(rows), 133)
        self.assertEqual(len({r["window"] for r in rows}), 133)
        self.assertEqual(sum(int(r["frames"]) for r in rows), 4133)
        self.assertTrue(
            all(int(r["matched_hands"]) <= int(r["reference_hands"]) for r in rows)
        )
        heat = read_csv("shape-slices.csv")
        summary = read_csv("supplemental.csv")
        self.assertEqual(len(summary), 4)
        for key, n, frames, label in [
            ("hard", 7, 287, "Hard clips"),
            ("quest", 6, 246, "Quest 3"),
            ("ten", 20, 600, "Studio, 10-minute sample"),
            ("hour", 120, 3600, "Studio, 1-hour sample"),
        ]:
            selected = [r for r in rows if key in r["local_group"].split(" + ")]
            self.assertEqual(n, len(selected))
            self.assertEqual(frames, sum(int(r["frames"]) for r in selected))
            ref = sum(int(r["reference_hands"]) for r in selected)
            hits = sum(int(r["matched_hands"]) for r in selected)
            total = sum(
                float(r["pa_mpjpe_mm"] or 0) * int(r["matched_hands"]) for r in selected
            )
            (row,) = [
                r
                for r in heat
                if r["slice"] == label and r["dataset"] in ("HOT3D", "InterHand2.6M")
            ]
            (out,) = [r for r in summary if int(r["frames"]) == frames]
            self.assertEqual(int(row["matched_hands"]), hits)
            self.assertEqual(int(row["reference_hands"]), ref)
            self.assertAlmostEqual(float(row["FenHands_mm"]), total / hits)
            self.assertAlmostEqual(float(out["pa_mpjpe_mm"]), total / hits)
            self.assertAlmostEqual(float(out["recall"]), hits / ref)

    def test_sampling(self):
        rows = read_csv("slice-windows.csv")
        timed = [r for r in rows if "hour" in r["local_group"]]
        self.assertEqual(
            [int(r["window"][:3]) for r in timed if "ten" in r["local_group"]],
            list(range(20)),
        )
        hard = [r["window"].split("_") for r in rows if r["local_group"] == "hard"]
        self.assertEqual(len(set(p[3] for p in hard)), 7)
        self.assertEqual(
            {p[1] for p in hard},
            {"motion", "blur", "angle", "occlusion", "lowlight", "edge", "control"},
        )
