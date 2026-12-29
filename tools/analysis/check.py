"""Verify the public activation export against its manifest and original frame ledger."""

import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "docs"
out = root / "analysis"


def read(name):
    with (out / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def verify():
    weights = {}
    for line in (root / "weights/SHA256SUMS.txt").read_text().splitlines():
        sha, name = line.split()
        assert hashlib.sha256((root / "weights" / name).read_bytes()).hexdigest() == sha
        weights[name] = sha
    frames = {(row["clip"], int(row["frame"])): row for row in read("frames")}
    coverage = list(read("coverage"))
    assert len(frames) == 20898 and len(coverage) == 312
    assert sum(int(v["preview"]) for v in coverage) == 229
    observations = flags = 0
    for row in coverage:
        cid = row["clip"]
        assert row["checkpoint"] == weights["FenHands-candidate.pt"]
        js = (out / "traces" / (cid + ".js")).read_bytes()
        assert hashlib.sha256(js).hexdigest() == row["trace_sha256"]
        trace = json.loads(js[len("loadTrace(") : -2])
        preview = bool(int(row["preview"]))
        assert trace["meta"]["preview"] == preview
        assert len(trace["frames"]) == int(row["reviewed"])
        totals = [0] * len(trace["frames"])
        for s in trace["series"]:
            size = len(s["keys"])
            assert len(s["ranges"]) == len(totals)
            data = base64.b64decode(s["raw"], validate=True)
            count = 0
            for i, (start, n) in enumerate(s["ranges"]):
                assert start == count
                count += n
                if n:
                    totals[i] += size
            assert len(data) == count * size * 48
        for f, n in zip(trace["frames"], totals):
            r = frames.pop((cid, f["id"]))
            assert f["issues"] == r["candidate"] and f["original"] == r["original"]
            assert bool(f["image"]) == preview
            if not preview:
                assert f["ref"] == [] and b"data:image" not in js
            flags += bool(f["issues"] or f["original"])
            assert int(r["recorded_layers"]) == n
            observations += n
    assert not frames and flags == 8727 and observations == 2376984
    with gzip.open(out / "activation_values.csv.gz", "rb") as f:
        assert sum(1 for _ in f) == observations + 1
    scores = list(read("hart27"))
    assert len(scores) == 27
    for model in ("original", "candidate"):
        assert sum(v[model + "_above_target"] == "True" for v in scores) == 23
    print(
        "Verified both weights, 312 traces, 8,727 flagged frames and 2,376,984 activation measurements."
    )


if __name__ == "__main__":
    verify()
