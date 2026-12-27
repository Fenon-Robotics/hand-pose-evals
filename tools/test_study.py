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
        page = Links()
        page.feed(html)
        self.assertEqual(len(set(page.videos)), 28)
        for href in page.links:
            if href.startswith("#"):
                self.assertIn(href[1:], page.ids)
            else:
                self.assertTrue((D / href.split("#")[0]).is_file(), href)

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
            sum(int(r["frames"]) for r in read("replays.csv") if r["paired"] == "True"),
            2084,
        )
        self.assertEqual(len(read("frames.csv")), 3436)
