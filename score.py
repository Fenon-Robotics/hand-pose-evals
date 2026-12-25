"""Diagnostic evaluation approximating the HART-21 public description."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from inputs import SETS, validate
from model import refine
from tracks import boxes, project


def procrustes(pred, gt):
    a = pred - pred.mean(1, keepdims=True)
    b = gt - gt.mean(1, keepdims=True)
    u, s, vh = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    d = np.ones_like(s)
    d[:, -1] = np.sign(np.linalg.det(u @ vh))
    scale = (s * d).sum(1) / np.maximum((a * a).sum((1, 2)), 1e-16)
    fit = (a @ ((u * d[:, None, :]) @ vh)) * scale[:, None, None]
    return np.linalg.norm(fit - b, axis=2)


def iou(a, b):
    def area(wh):
        return np.maximum(wh, 0).prod(-1)

    inter = area(np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2]))
    return inter / np.maximum(
        1e-8, area(a[2:] - a[:2]) + area(b[:, 2:] - b[:, :2]) - inter
    )


def detection_rows(px, xy, v, ok, conf):
    # Side-agnostic AP, with tight projected reference and prediction boxes.
    pred, gt = boxes(px, 0), boxes(xy, 0)
    rows = []
    for t in range(len(ok)):
        seen = np.zeros(2, bool)
        for s in np.argsort(-conf[t], kind="stable"):
            if not v[t, s]:
                continue
            overlap = np.where(ok[t] & ~seen, iou(pred[t, s], gt[t]), 0)
            j = overlap.argmax()
            hit = overlap[j] >= 0.5
            if hit:
                seen[j] = True
            rows.append((conf[t, s], int(hit)))
    return rows


def ap(rows, n):
    if not n:
        return None
    if not rows:
        return 0.0
    a = np.array(rows)
    order = np.argsort(-a[:, 0], kind="stable")
    # Group ties for deterministic confidence thresholds.
    score, h = a[order].T
    last = np.r_[score[1:] != score[:-1], True]
    hits = h.cumsum()[last]
    precision = hits / (np.flatnonzero(last) + 1)
    return float(
        np.diff(np.r_[0, hits]) @ np.maximum.accumulate(precision[::-1])[::-1] / n
    )


def measure(p, r, *, match_out=None):
    x, v, k = p["xyz"].astype(float), p["valid"], p["K"]
    g, m = r["gt"].astype(float), r["mask"]
    ids = p["frame_ids"]
    validate(k, p["size"], ids, p["fps"])
    for key in ("K", "frame_ids", "size", "fps"):
        if not np.array_equal(p[key], r[key]):
            raise ValueError("mismatched " + key)
    if (
        x.shape != (len(ids), 2, 21, 3)
        or v.shape != x.shape[:2]
        or v.dtype != bool
        or m.dtype != bool
    ):
        raise ValueError("bad array layout or non-boolean mask")
    if (
        not np.isfinite(x[v]).all()
        or (x[v, ..., 2] <= 0).any()
        or not np.isfinite(g[m]).all()
    ):
        raise ValueError("invalid eligible coordinates")
    if p["score"].shape != v.shape or not np.isfinite(p["score"][v]).all():
        raise ValueError("invalid confidence")
    px = project(x, k)
    if g.shape == x.shape[:-1] + (2,):
        if m.shape != g.shape[:-1]:
            raise ValueError("bad 2D eligibility")
        xy = g
        span = (
            np.where(m[..., None], g, -np.inf).max(2)
            - np.where(m[..., None], g, np.inf).min(2)
        ).max(-1)
        ok = m[..., 0] & (span > 0)
        joints = m & ok[..., None]
        det = []
    else:
        if g.shape != x.shape or m.shape != v.shape or (g[m, ..., 2] <= 0).any():
            raise ValueError("bad 3D reference")
        xy = project(g, k)
        span = np.ptp(xy, axis=2).max(-1)
        if (span[m] <= 0).any():
            raise ValueError("degenerate reference")
        ok = m
        joints = np.broadcast_to(ok[..., None], x.shape[:-1]).copy()
        joints[:, :, :2] = False
        det = detection_rows(px, xy, v, ok, p["score"])
    distance = np.linalg.norm(px - xy, axis=-1)
    match = ok & v & (distance[:, :, 0] <= 0.8 * span)
    if match_out is not None:
        if match_out.shape != match.shape or match_out.dtype != bool:
            raise ValueError("bad matching buffer")
        match_out[:] = match
    hits2 = (distance <= 0.1 * span[..., None]) & joints & match[..., None]
    stats = {
        "frames": len(v),
        "references": int(ok.sum()),
        "matched": int(match.sum()),
        "joints": int(joints.sum()),
        "hits2": int(hits2.sum()),
        "predictions": int(v.sum()),
        "recovered": int(p.get("recovered", np.zeros_like(v)).sum()),
    }
    if g.shape == x.shape:
        a = x[match][:, 2:]
        b = g[match][:, 2:]
        err = 1000 * np.linalg.norm(a - b, axis=-1)
        regular = np.diff(ids.astype(float))
        run = (
            match[2:]
            & match[1:-1]
            & match[:-2]
            & (regular[:-1] == regular[1:])[:, None]
        )
        jitter = 1000 * np.linalg.norm(np.diff(x, 2, axis=0)[run][:, 2:], axis=-1)
        stats.update(
            error=float(err.sum()),
            aligned=float(1000 * procrustes(a, b).sum()),
            hits3=int((err <= 20).sum()),
            accel=float(jitter.sum()),
            accel_n=jitter.size,
        )
    return stats, det


def summary(parts):
    stats = {k: sum(r[k] for r, _ in parts) for k in parts[0][0]}
    total = stats["references"]
    matched = stats["matched"] * 19
    row = {
        k: stats[k]
        for k in ("frames", "references", "predictions", "matched", "recovered")
    }
    row.update(
        recall=stats["matched"] / total if total else None,
        pck2d=stats["hits2"] / stats["joints"] if stats["joints"] else None,
    )
    if "aligned" in stats:
        row.update(
            mpjpe_mm=stats["error"] / matched if matched else None,
            pa_mpjpe_mm=stats["aligned"] / matched if matched else None,
            pck20=stats["hits3"] / (19 * total) if total else None,
            jitter_mm_frame2=(
                stats["accel"] / stats["accel_n"] if stats["accel_n"] else None
            ),
            box_ap50=ap([d for _, rows in parts for d in rows], total),
        )
    return row


def evaluate(root, weights, out, paired=None):
    out.mkdir(exist_ok=False, parents=True)
    seen = {d["sha256"] for d in json.loads(str(weights["manifest"])).values()}
    report = {
        "protocol": "Unpaired diagnostic on supplied clips. EHLE NPZ scores are 2D diagnostics only.",
        "sets": {},
    }
    if paired is not None:
        report["protocol"] = (
            "Same-frame comparison with supplied HART-21 exports using local diagnostic rules. EHLE NPZ scores are 2D diagnostics only."
        )
    for ds in SETS:
        files = sorted(
            f
            for f in (root / "test" / ds).glob("*.npz")
            if not f.name.endswith(".ref.npz")
        )
        if paired is not None:
            supplied = {f.name for f in (paired / ds).glob("*.npz")}
            if supplied != {f.name for f in files}:
                raise ValueError(f"{ds}: HART-21 and candidate clip sets differ")
        if not files:
            report["sets"][ds] = {"status": "missing"}
            continue
        clips = {}
        parts = {"baseline": [], "candidate": []}
        if paired is not None:
            parts["hart21"] = []
        (out / ds).mkdir()
        for f in files:
            with np.load(f) as z, np.load(f.with_suffix(".ref.npz")) as r:
                digest = str(z["video_sha256"])
                if digest in seen or digest != str(r["video_sha256"]):
                    raise ValueError("train/test overlap or unpaired frames")
                pred = refine(z, weights)
                np.savez_compressed(out / ds / f.name, **pred, video_sha256=digest)
                clips[f.stem] = {"video_sha256": digest}
                methods = [("baseline", z), ("candidate", pred)]
                if paired is not None:
                    with np.load(paired / ds / f.name) as hart:
                        if str(hart["video_sha256"]) != digest:
                            raise ValueError(f"unpaired HART-21 video {f.name}")
                        methods.append(("hart21", dict(hart)))
                for method, p in methods:
                    item = measure(p, r)
                    parts[method].append(item)
                    clips[f.stem][method] = summary([item])
        totals = {name: summary(items) for name, items in parts.items()}
        report["sets"][ds] = dict(status="supplied subset", clips=clips, **totals)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--hart21", type=Path, help="paired HART-21 exports by dataset and clip"
    )
    a = parser.parse_args()
    with np.load(a.weights) as model:
        report = evaluate(a.root, model, a.out, a.hart21)
    report["checkpoint_sha256"] = hashlib.sha256(a.weights.read_bytes()).hexdigest()
    (a.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
