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
        self.assertEqual(html.count('<tr><th scope="row">FenHands</th>'), 6)
        page = Links()
        page.feed(html)
        self.assertEqual(len(set(page.videos)), 28)
        for href in page.links:
            if href.startswith("#"):
                self.assertIn(href[1:], page.ids)
            else:
                self.assertTrue((D / href.split("#")[0]).is_file(), href)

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
        systems = read("results/systems.csv")
        self.assertEqual(
            list(systems[-2].values()),
            ["Humyn HART-21", "0.4", "0.1", "1.2", "0.26", "0.32"],
        )
        self.assertEqual(
            list(systems[-1].values()),
            ["FenHands", "1.27", "2.38", "1.96", "1.59", "3.59"],
        )

    def test_counts(self):
        labels = read("results/overlaps.csv")
        self.assertEqual(len(labels), 69)
        self.assertEqual(sum(int(c["matched"]) for c in labels), 7453)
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
