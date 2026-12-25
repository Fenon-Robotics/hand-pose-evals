"""Hash-matched pilot with optional paired HART-21 exports. Local diagnostic rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from blend import files, check_pair, mix
from crossfit import ROOTS, WEIGHTS
from fusion import predict
from model import refine
from score import measure, summary


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison(parts, other):
    # Route comparisons may change which hands match. Include misses in PCK20.
    def errors(key):
        return np.array(
            [
                [s["error"], 19 * s["matched"], s["hits3"], 19 * s["references"]]
                for s, _ in parts[key]
            ],
            float,
        )

    old, new = errors(other), errors("fusion")
    indices = np.random.default_rng(5308).integers(len(old), size=(10000, len(old)))
    report = {}
    for name, i, scale in (("mpjpe_mm", 0, 1), ("pck20_pp", 2, 100)):
        if not min(old[:, i + 1].sum(), new[:, i + 1].sum()):
            continue

        def delta(a, b):
            return scale * (b[..., i] / b[..., i + 1] - a[..., i] / a[..., i + 1])

        draws = [m[indices].sum(1) for m in (old, new)]
        ok = (draws[0][:, i + 1] > 0) & (draws[1][:, i + 1] > 0)
        paired = (old[:, i + 1] > 0) & (new[:, i + 1] > 0)
        changes = delta(old[paired], new[paired])
        report[name] = dict(
            delta=delta(old.sum(0), new.sum(0)),
            paired=int(paired.sum()),
            better=int(((changes < 0) if i == 0 else (changes > 0)).sum()),
            ci95=(
                np.percentile(delta(draws[0][ok], draws[1][ok]), [2.5, 97.5]).tolist()
                if ok.all() and len(old) >= 3
                else None
            ),
        )
    return report


def common_errors(outputs, masks, gt):
    """Matched in both methods, by reference hand and frame."""
    result = {}
    for name in ("previous", "fah", "hart21"):
        if name not in outputs:
            continue
        keep = masks["fusion"] & masks[name]
        row = {"hands": int(keep.sum())}
        for key in ("fusion", name):
            d = outputs[key]["xyz"][keep][:, 2:].astype(float) - gt[keep][:, 2:].astype(
                float
            )
            row[key] = float(np.linalg.norm(d, axis=-1).sum() * 1000)
        result[name] = row
    return result


def memberships(names, manifest):
    # One clip may belong to several slices. Keep source-level denominators intact.
    allowed = {str(n.relative_to("test")): n for n in names}
    lookup = {n: [n.parent.name] for n in names}
    if not isinstance(manifest, dict):
        raise ValueError("need a map from slice names to clip lists")
    for key, paths in manifest.items():
        if (
            not key
            or not isinstance(paths, list)
            or not paths
            or len(paths) != len(set(paths))
        ):
            raise ValueError("empty or duplicate slice entries")
        if any(p not in allowed for p in paths):
            raise ValueError(f"unknown clip in {key}")
        if len({allowed[p].parent.name for p in paths}) != 1:
            raise ValueError("each slice must use one source dataset")
        for p in paths:
            lookup[allowed[p]].append("slice/" + key)
    return lookup


def evaluate(
    cache, output=None, hart=None, partial=False, scale=None, slices=None, v2=False
):
    if v2:
        from tracking_v2 import track

        scale = Path("external_scale.npz")
    roots = [cache / root.name for root in ROOTS]
    names = files(roots[0], "test")
    if partial:
        names = [f for f in names if all((root / f).exists() for root in roots)]
    if not names or (
        not partial and any(files(root, "test") != names for root in roots[1:])
    ):
        raise ValueError("incomplete or unpaired prediction cache")
    manifest = json.loads(slices.read_text()) if slices else {}
    by_name = memberships(names, manifest)
    if hart is not None and {f.relative_to(hart) for f in hart.glob("*/*.npz")} != {
        f.relative_to("test") for f in names
    }:
        raise ValueError("HART-21 clip list differs")
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    heads = [dict(np.load(p)) for p in WEIGHTS]
    blend = dict(np.load("blend.npz"))
    fusion = dict(np.load("fusion.npz"))
    trained = set(fusion["training_hashes"])
    if set(blend["training_hashes"]) != trained or any(
        {d["sha256"] for d in json.loads(str(w["manifest"])).values()} != trained
        for w in heads
    ):
        raise ValueError("training manifests differ")
    calibration = dict(np.load(scale)) if scale else None
    if calibration is not None:
        trained.update(calibration["training_hashes"])
    result = dict(
        protocol="Local diagnostic. Per-method matching. Reference misses fail PCK.",
        hashes={
            str(f): digest(f)
            for f in WEIGHTS
            + [Path("blend.npz"), Path("fusion.npz"), Path("fusion.py")]
        },
        sets={},
        clips={},
    )
    if scale:
        result["hashes"][str(scale)] = digest(scale)
    if v2:
        with np.load("rig_refine.npz") as params:
            rig = dict(params)
        trained.update(rig["training_hashes"])
        result[
            "protocol"
        ] += " Previous is the original three-model fusion. Fusion is v2."
        for target in [
            "tracking_v2.py",
            "rig_refine.npz",
            "rig_refine.py",
            "reverse_pass.py",
            "score.py",
            "evaluate_fusion.py",
        ]:
            result["hashes"][target] = digest(Path(target))
    if slices:
        result["slice_members"] = manifest
    groups = {}
    shared = {}
    seen = set()
    for name in names:
        ds = name.parent.name
        ref = dict(np.load((roots[0] / name).with_suffix(".ref.npz")))
        key = str(ref["video_sha256"])
        if key in trained or key in seen:
            raise ValueError("duplicate or training video")
        seen.add(key)
        raw = [dict(np.load(root / name)) for root in roots]
        for p in raw:
            check_pair(ref, p)
        a, b, c = [
            dict(**refine(p, w), video_sha256=p["video_sha256"])
            for p, w in zip(raw, heads)
        ]
        y = predict(a, b, c, fusion, calibration)
        outputs = dict(
            vidi=a, ego=b, fah_raw=raw[2], fah=c, previous=mix(a, b, blend), fusion=y
        )
        if v2:
            reverse = None
            if not y["narrow"]:
                with np.load(cache / "reverse" / name) as rev:
                    check_pair(rev, ref)
                    reverse = dict(
                        **refine(rev, heads[0]), video_sha256=rev["video_sha256"]
                    )
            prev = y
            y = track(
                a,
                b,
                dict(c, head_xy=raw[2]["head_xy"]),
                reverse,
                fusion,
                calibration,
                rig,
            )
            outputs.update(previous=prev, fusion=y)
        if hart is not None:
            with np.load(hart / name.relative_to("test")) as z:
                check_pair(ref, z)
                outputs["hart21"] = dict(z)
        entry = result["clips"][str(name)] = dict(
            video_sha256=key,
            fused=int(y["fused"].sum()),
            narrow=bool(y["narrow"]),
            metric_scale=float(y["metric_scale"]),
        )
        if v2:
            entry["tracking"] = {
                k: int(y[k].sum())
                for k in ("switched", "reverse_switched", "backward_used", "added")
            }
        masks = {}
        for label, pose in outputs.items():
            masks[label] = np.empty(pose["valid"].shape, bool)
            item = measure(pose, ref, match_out=masks[label])
            for group in by_name[name]:
                groups.setdefault(group, {}).setdefault(label, []).append(item)
            entry[label] = summary([item])
        if ref["gt"].shape[-1] == 3:
            common = common_errors(outputs, masks, ref["gt"])
            for group in by_name[name]:
                shared.setdefault(group, []).append(common)
        if output is not None:
            target = output / name.relative_to("test")
            target.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(target, **y)
            if ds == "EHLE":
                baseline = (
                    (output if v2 else output.parent)
                    / "previous"
                    / name.relative_to("test")
                )
                baseline.parent.mkdir(exist_ok=True, parents=True)
                with baseline.open("xb") as dest:
                    np.savez_compressed(dest, **outputs["previous"])
    for ds, parts in groups.items():
        row = {label: summary(items) for label, items in parts.items()}
        row["clips"] = len(parts["fusion"])
        if "error" in parts["fusion"][0][0]:
            for other in ["previous", "fah", "hart21"]:
                if other in parts:
                    detail = comparison(parts, other)
                    matches = [part[other] for part in shared[ds]]
                    n = sum(t["hands"] for t in matches)
                    detail["common_hands"] = n
                    detail["common_mpjpe_mm"] = {
                        key: sum(t[key] for t in matches) / (19 * n) if n else None
                        for key in (other, "fusion")
                    }
                    row["vs_" + other] = detail
        result["sets"][ds] = row
    if output is not None:
        (output / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
    return result


def display(result):
    for ds, methods in result["sets"].items():
        print(ds, methods["clips"], "clips")
        for label, row in methods.items():
            if isinstance(row, dict) and "recall" in row:
                print(
                    label,
                    *[
                        "-" if row.get(k) is None else round(row[k], 4)
                        for k in (
                            "recall",
                            "mpjpe_mm",
                            "pa_mpjpe_mm",
                            "pck20",
                            "pck2d",
                            "box_ap50",
                            "jitter_mm_frame2",
                        )
                    ],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hart21", type=Path)
    parser.add_argument("--scale", type=Path)
    parser.add_argument(
        "--slices", type=Path, help="JSON map of named slices to dataset/clip.npz lists"
    )
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Compare bidirectional tracking against the previous fusion model",
    )
    args = parser.parse_args()
    if args.v2 and args.scale:
        parser.error("v2 already includes its fixed scale prior")
    display(
        evaluate(
            args.cache,
            args.output,
            args.hart21,
            scale=args.scale,
            slices=args.slices,
            v2=args.v2,
        )
    )
