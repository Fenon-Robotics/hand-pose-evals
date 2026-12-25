"""Run the FenHands stages on independent gallery videos, loading each network once.

Run from the repo root via tools/run_ensemble.sh. Use a fresh output folder
after any model or parameter change. Inputs are <clip>.mp4 and <clip>.npz.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blend import check_pair
from fenhands import baseline, enhance, load, route
from model import refine
from nv_hand import decode
from reverse_pass import is_wide, reverse


def save(path, **data):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez_compressed(out, **data)
    tmp.replace(path)


def calibrated(raw, weights):
    return dict(refine(raw, weights), video_sha256=raw["video_sha256"])


def run(stage, root, videos):
    cv2.setNumThreads(1)
    model = None
    jobs = []
    for video in videos:
        name = video.stem
        cache = root / "passes" / name
        cache.mkdir(exist_ok=True, parents=True)
        meta = load(video.with_suffix(".npz"))
        frames, meta, digest = decode(video, meta)
        stamp = dict(**meta, video_sha256=digest)
        out = cache / (stage + ".npz")
        if stage == "fenhands":
            out = root / "outputs" / (name + ".npz")
            out.parent.mkdir(exist_ok=True)
        wide = is_wide(meta, load("fusion.npz")["centers"])
        if stage == "observations" and not wide:
            continue
        back = cache / "reverse.npz"
        if out.exists():
            check_pair(stamp, load(out))
            if stage == "vidi" and wide:
                check_pair(stamp, load(back))
            continue

        print(stage, name, len(frames), flush=True)
        if stage == "vidi":
            from vidihand_v2.inference import load_model
            from extract import predict
            from fallback import augment

            if model is None:
                model = load_model()
            rgb = np.ascontiguousarray(np.asarray(frames)[..., ::-1])
            if hashlib.sha256(rgb).hexdigest() != digest:
                raise ValueError(video)
            raw = predict(model, rgb, meta)
            raw.update(augment(raw, rgb))
            if wide:
                save(back, **reverse(model, rgb, meta), video_sha256=digest)
            save(out, **raw, video_sha256=digest)
            del rgb
        elif stage in ("ego", "fah"):
            if stage == "ego":
                import nv_hand as backend
            else:
                import fah_hand as backend
            if model is None:
                model = backend.build()
            raw = backend.convert(backend.run_clip(model, frames, meta), meta)
            save(out, **raw, video_sha256=digest)
        elif stage == "observations":
            jobs.append((video, cache / "fah.npz", out))
        else:
            a = calibrated(load(cache / "vidi.npz"), load("residual.npz"))
            b = calibrated(load(cache / "ego.npz"), load("nv_residual.npz"))
            c = load(cache / "fah.npz")
            check_pair(stamp, a)
            base = baseline(a, b, c, load(back) if wide else None)
            if route(base) != ("contact" if wide else "standard"):
                raise ValueError(
                    f"{video} needs a different camera route. Use fenhands.sh"
                )
            extra = load(cache / "observations.npz") if wide else None
            result = enhance(base, b, c, extra)
            check_pair(stamp, result)
            save(out, **result)
            print(
                name,
                route(base),
                int(result["valid"].sum()),
                "predicted hands",
                flush=True,
            )
        del frames
    if jobs:
        import observed_boxes

        observed_boxes.run(jobs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage", choices=["vidi", "ego", "fah", "observations", "fenhands"]
    )
    cli.add_argument("root", type=Path)
    cli.add_argument("videos", type=Path, nargs="+")
    args = cli.parse_args()
    run(args.stage, args.root, args.videos)
