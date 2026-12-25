"""Regression checks for the checked-in, single-model article."""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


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
        self.assertEqual(sum(bool(r["FenHands_mm"]) for r in rows), 7)
        for r in rows:
            if r["HART-21_95_low"]:
                self.assertLessEqual(float(r["HART-21_95_low"]), float(r["HART-21_mm"]))
                self.assertGreaterEqual(
                    float(r["HART-21_95_high"]), float(r["HART-21_mm"])
                )
            self.assertEqual(bool(r["FenHands_mm"]), bool(r["local_sources"]))
            if r["dataset"] in ("EgoStandard", "Ego-Exo4D", "InterHand2.6M"):
                self.assertFalse(r["FenHands_mm"])
        # Two complete local groups must reproduce the original pooled scores.
        main = {
            r["source"]: r
            for r in read_csv("fenhands.csv")
            if r["metric"] == "pa_mpjpe_mm"
        }
        for ds in ("HOT3D", "GigaHands"):
            (r,) = [r for r in rows if r["dataset"] == ds and r["FenHands_mm"]]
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
