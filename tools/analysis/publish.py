"""Prepare the public subset of an already evaluated, frozen trace export."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "docs/analysis"
CREDITS = """Previews and annotations adapted from
<a href="https://huggingface.co/datasets/ropedia-ai/EHLE">Ropedia EHLE</a>,
<a href="https://huggingface.co/datasets/freddie007/GigaHands">GigaHands by Fu et al.</a>
and <a href="https://github.com/facebookresearch/InterHand2.6M">InterHand2.6M by Moon et al.</a>
under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.
Fenon resized the previews and added overlays. For Xperience-10M, EgoDex and HOT3D, this edition shows model output without source imagery or reference coordinates. For noncommercial research. FenHands uses FAH-H, SAM 3D Body, DINOv3 and a detector based on Ultralytics YOLOv8.
<a href="../weights/WEIGHTS_LICENSE.txt">Weight terms</a>."""


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def export(src, ehle):
    dst = DEST
    (dst / "traces").mkdir(parents=True, exist_ok=True)
    sources = {r["clip_id"]: r["source"] for r in map(json.loads, ehle.open())}
    coverage = list(csv.DictReader((src / "coverage.csv").open()))
    checkpoint = digest(dst.parent / "weights/FenHands-candidate.pt")
    assert len(coverage) == 312 and {v["checkpoint"] for v in coverage} == {checkpoint}
    meta = []
    counts = Counter()
    examples = set()
    for v in coverage:
        cid = v["clip"]
        assert Path(cid).name == cid
        path = src / "traces" / (cid + ".js")
        assert digest(path) == v["trace_sha256"]
        obj = json.loads(path.read_text()[10:-2])
        m = obj["meta"]
        assert m["id"] == cid and len(obj["frames"]) == int(v["reviewed"])
        source = sources[cid.split("_")[-1]] if m["dataset"] == "EHLE" else m["dataset"]
        preview = source in ("ropedia", "InterHand2.6M", "GigaHands")
        m["preview"] = preview
        m["source"] = source
        counts[source] += 1
        meta.append(m)
        for f in obj["frames"]:
            if not preview:
                f["image"] = None
                f["ref"] = []
            elif cid in {
                "753bc114",
                "9826cf11",
                "studio_p049-dog",
                "studio_p056-firstaid",
            }:
                examples.add(f["image"])
        target = dst / "traces" / path.name
        target.write_text(
            "loadTrace("
            + json.dumps(obj, separators=(",", ":"), allow_nan=False)
            + ");"
        )
        v["trace_sha256"] = digest(target)
        v["preview"] = int(preview)
    assert sum(m["preview"] for m in meta) == 229
    assert sum(m["union"] for m in meta) == 8727
    for p in src.glob("*.csv"):
        if p.name != "coverage.csv":
            (dst / p.name).write_text(p.read_text())
    with (dst / "coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=coverage[0], lineterminator="\n")
        w.writeheader()
        w.writerows(coverage)
    shutil.copyfile(src / "activation_values.csv.gz", dst / "activation_values.csv.gz")
    index = (
        (HERE / "inspector.html")
        .read_text()
        .replace("/*INDEX*/", json.dumps(meta))
        .replace("<!--CREDITS-->", CREDITS)
    )
    (dst / "index.html").write_text(index)
    report = (
        (src / "report.html")
        .read_text()
        .replace("PRIVATE MODEL ANALYSIS", "MODEL ANALYSIS")
    )
    import re

    images = set(re.findall('href="(data:image/[^"]+)"', report))
    assert images and images <= examples
    report = report.replace(
        '<div class="links">',
        '<div class="links"><a href="../#analysis">Evaluation</a><a href="report.pdf">Download PDF</a>',
    )
    report = report.replace(
        "</main>",
        f'<footer style="margin:20px 0;padding:18px">{CREDITS}</footer></main>',
    )
    report = report.replace("@media print{", "@media print{main>footer{display:none}")
    report = report.replace(
        "No model or threshold was changed.",
        "All interventions were diagnostic. The evaluated weights and thresholds stayed fixed.",
    )
    (dst / "report.html").write_text(report)
    print(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("ehle_metadata", type=Path)
    options = cli.parse_args()
    export(options.trace, options.ehle_metadata)
