"""Check the generated page against the measurements and replay media."""

import unittest
from html.parser import HTMLParser

from tools.study.build import D, read, render


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.videos = []
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "video":
            self.videos.append(a["data-src"])
        for k in ["href", "src", "poster", "data-src"]:
            if k in a and not a[k].startswith("https://"):
                self.links.append(a[k])


class Study(unittest.TestCase):
    def test_site(self):
        html = (D / "index.html").read_text()
        self.assertEqual(render(), html)
        self.assertNotIn("vidihand", html.lower())
        self.assertNotIn("data-mode=", html)
        self.assertEqual(html.count('class="slice"'), 20)
        self.assertEqual(html.count('class="missing"'), 9)
        self.assertEqual(html.count('class="scores"'), 5)
        self.assertEqual(html.count('<tr><th scope="row">FenHands</th>'), 7)
        page = Links()
        page.feed(html)
        self.assertEqual(len(set(page.videos)), 28)
        for href in page.links:
            if href.startswith("#"):
                self.assertIn(href[1:], page.ids)
            else:
                self.assertTrue((D / href.split("#")[0].split("?")[0]).is_file(), href)

    def test_slice_coverage(self):
        rows = read("results/shape-slices.csv")
        tested = [r for r in rows if r["FenHands_mm"]]
        self.assertEqual(len(tested), 11)
        self.assertEqual(
            sum(float(r["FenHands_mm"]) < float(r["HART-21_mm"]) for r in tested), 10
        )
        self.assertEqual(
            {r["dataset"] for r in rows if not r["FenHands_mm"]},
            {"EgoStandard", "Ego-Exo4D"},
        )
        for r in tested:
            self.assertAlmostEqual(
                float(r["difference_mm"]), float(r["FenHands_mm"]) - float(r["HART-21_mm"])
            )
        conditions = read("results/handedness.csv")
        self.assertEqual([r["System"] for r in conditions], ["Humyn HART-21", "FenHands"])
        self.assertEqual(len(conditions[0]), 9)
        systems = read("results/systems.csv")
        self.assertEqual(
            list(systems[-2].values()),
            ["Humyn HART-21", "0.4", "0.1", "1.2", "0.26", "0.32"],
        )
        self.assertEqual(
            list(systems[-1].values()),
            ["FenHands", "1.47", "2.24", "2.29", "2.14", "3.66"],
        )

    def test_target_counts(self):
        scores = read("results/scores.csv")
        self.assertEqual(len({(r["dataset"], r["metric"]) for r in scores}), 27)
        misses = set()
        for r in scores:
            endpoint = "hart_max" if r["direction"] == "higher" else "hart_min"
            self.assertEqual(float(r["target"]), float(r[endpoint]))
            margin = float(r["fenhands"]) - float(r["target"])
            if r["direction"] == "lower":
                margin = -margin
            self.assertAlmostEqual(margin, float(r["margin"]))
            self.assertEqual(str(margin > 0), r["clears_target"])
            if margin <= 0:
                misses.add((r["dataset"], r["metric"]))
        self.assertEqual(
            misses,
            {
                ("EHLE", "wearer_recall"),
                ("EHLE", "wearer_ap50"),
                ("EHLE", "kp_recall@0.1"),
                ("GigaHands", "pa_mpjpe_mm"),
            },
        )
        self.assertIn("23/27", (D / "index.html").read_text())

    def test_chess_replays(self):
        clips = dict(A="eh_win_1", B="eh_win_3", C="eh_win_4")
        frames = {(f["clip"], f["source_frame"]): f for f in read("frames.csv")}
        chess = read("results/chess.csv")
        self.assertEqual(len(chess), 900)
        for r in chess:
            frame = frames[clips[r["replay"]], r["source_frame"]]
            side = "left_output" if r["side"] == "L" else "right_output"
            self.assertEqual(r["output"], frame[side])
            self.assertEqual(r["replay_frame"], frame["video_frame"])
        self.assertEqual(sum(r["wearer_label"] == "1" for r in chess), 26)
        self.assertEqual(
            [
                (r["source_frame"], r["side"], r["match"])
                for r in chess
                if r["wearer_label"] == "1" and r["match"] != "wearer " + r["side"]
            ],
            [("1052", "R", "off"), ("1062", "L", "unmatched")],
        )

    def test_counts(self):
        labels = read("results/overlaps.csv")
        self.assertEqual(len(labels), 69)
        self.assertEqual(sum(int(c["matched"]) for c in labels), 7667)
        self.assertEqual(
            sum(
                sum(
                    int(c[k])
                    for k in ("matched", "missed_with_output", "missed_without_output")
                )
                for c in labels
            ),
            10600,
        )
        self.assertEqual(
            sum(
                int(r["frames"])
                for r in read("replays.csv")
                if r["id"].startswith(("ehle_", "eh_", "gen_"))
            ),
            2084,
        )
        self.assertEqual(len(read("frames.csv")), 3436)
