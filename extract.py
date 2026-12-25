"""Cache frozen ViDiHand2 predictions separately from labels."""

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

import inputs
from fallback import augment


def predict(model, video, meta):
    from utils.io import model_size, resize

    frames, k = resize(video, meta["K"], model_size(*meta["size"]))
    raw = model.predict(frames, k, meta["fps"], "autoregressive")
    pred = raw["joints3d"][:, :, inputs.ORDER]
    score = raw["presence"]
    if not np.isfinite(score).all():
        raise FloatingPointError("nonfinite presence")
    valid = np.isfinite(pred).all((2, 3)) & (pred[..., 2] > 0).all(2) & (score > 0.05)
    return dict(
        xyz=np.where(valid[..., None, None], pred, 0.0),
        valid=valid,
        score=score,
        **meta,
    )


def main():
    import torch
    from vidihand_v2.inference import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, help="prepared root (defaults to research pilots)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--seconds", type=int)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    jobs = inputs.prepared(a.data) if a.data else inputs.pilot()
    model = None
    start = time.monotonic()
    for split, ds, f, info in jobs:
        dest = a.out / split / ds
        dest.mkdir(exist_ok=True, parents=True)
        cache = dest / (f.stem + ".npz")
        ref = dest / (f.stem + ".ref.npz")
        if cache.exists() and ref.exists():
            # Refuse stale prefixes or changed calibration, labels or video content.
            frames, meta = inputs.sequence(f, info, a.frames)
            key = "xy" if ds == "EHLE" else "xyz"
            with np.load(cache) as z, np.load(ref) as r:
                if (
                    str(z["video_sha256"]) != hashlib.sha256(frames).hexdigest()
                    or any(
                        not np.array_equal(z[name], val) for name, val in meta.items()
                    )
                    or not np.array_equal(
                        r["gt"], info[key][: len(frames)], equal_nan=True
                    )
                    or not np.array_equal(r["mask"], info["mask"][: len(frames)])
                ):
                    raise ValueError(f"{f}: cache differs, choose a new --out")
            del frames
            continue
        if model is None:
            model = load_model()
        t = time.monotonic()
        frames, meta = inputs.sequence(f, info, a.frames)
        pred = predict(model, frames, meta)
        pred.update(augment(pred, frames))
        n = len(frames)
        key = "xy" if ds == "EHLE" else "xyz"
        if len(info[key]) != len(info["mask"]) or len(info[key]) != len(
            info["frame_ids"]
        ):
            raise ValueError(f)
        digest = hashlib.sha256(frames).hexdigest()
        for path, record in [
            (ref, dict(gt=info[key][:n], mask=info["mask"][:n], **meta)),
            (cache, pred),
        ]:
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **record, video_sha256=digest)
            tmp.replace(path)
        del frames
        print(
            split,
            ds,
            f.stem,
            n,
            pred["valid"].sum(),
            round(time.monotonic() - t, 2),
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )
        if a.seconds and time.monotonic() - start > a.seconds:
            return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
