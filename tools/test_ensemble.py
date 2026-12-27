"""Offline checks for the published ensemble assets. No GPU or data access required."""

import csv
import hashlib
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "archive"


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.players = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "data-reference" in a:
            self.links.append(a)
        if tag == "video" and a.get("id") == "ensemble-player":
            self.players.append(a)


class TestEnsemble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (DOCS / "ensemble.csv").open() as f:
            cls.rows = list(csv.DictReader(f))
        cls.gallery = Gallery()
        cls.gallery.feed((DOCS / "ensemble.html").read_text())

    def test_reference_coverage(self):
        expected = [
            "ehle_" + i for i in ("181720d1", "9689c787", "3f980849", "63eb502a")
        ]
        for category, count in (
            ("eh_win", 4),
            ("eh_tie", 2),
            ("eh_fail", 2),
            ("gen", 2),
        ):
            expected.extend(f"{category}_{i+1}" for i in range(count))
        self.assertEqual([r["clip"] for r in self.rows], expected)
        self.assertEqual(
            Counter(r["dataset"] for r in self.rows),
            {"EHLE": 4, "EgoHands": 8, "Gen-HumanEgo": 2},
        )
        for field in ("reference_sha256", "decoded_rgb_sha256", "overlay_sha256"):
            self.assertEqual(len({r[field] for r in self.rows}), 14)
            for r in self.rows:
                self.assertRegex(r[field], r"^[0-9a-f]{64}$")

    def test_windows(self):
        for r in self.rows:
            n = int(r["frames"])
            self.assertEqual(n, int(r["last_frame"]) - int(r["first_frame"]) + 1)
            expected = {
                "EHLE": (101, 20),
                "EgoHands": (150, 30),
                "Gen-HumanEgo": (240, 30),
            }
            self.assertEqual((n, int(r["fps"])), expected[r["dataset"]])
            hands = [int(r[s + "_predictions"]) for s in ("left", "right")]
            detected = n - int(r["frames_without_pose"])
            self.assertTrue(0 <= min(hands) <= max(hands) <= detected <= n)
            self.assertLessEqual(detected, sum(hands))
        self.assertEqual(sum(int(r["frames"]) for r in self.rows), 2084)

    def test_viewer(self):
        (player,) = self.gallery.players
        self.assertEqual(player["src"], self.gallery.links[0]["href"])
        for link, row in zip(self.gallery.links, self.rows, strict=True):
            stem = row["clip"]
            self.assertEqual(link["data-id"], stem)
            self.assertEqual(link["data-reference"], row["reference"])
            self.assertEqual(
                row["reference"],
                "https://fenon-robotics.github.io/ViDiHand-fenon/videos/"
                + stem
                + ".mp4",
            )
            self.assertEqual(link["data-frames"], row["frames"])
            self.assertEqual(link["data-fps"], row["fps"])
            self.assertEqual(link["href"], "assets/ensemble/" + stem + ".mp4")
            overlay = DOCS / link["href"]
            self.assertEqual(
                hashlib.sha256(overlay.read_bytes()).hexdigest(), row["overlay_sha256"]
            )
            self.assertTrue(overlay.with_suffix(".jpg").is_file())
            self.assertTrue(overlay.with_name(stem + "-pair.mp4").is_file())
