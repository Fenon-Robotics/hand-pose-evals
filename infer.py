"""Run the frozen model on a rectified, calibrated video, without labels."""

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

import inputs
from extract import predict
from fallback import augment
from model import refine
from tracks import boxes, project


def main():
    import torch
    from vidihand_v2.inference import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "camera", type=Path, help="NPZ with K, size, frame_ids, optional fps"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("residual.npz"))
    parser.add_argument(
        "--reverse", type=Path, help="Optional raw reverse pass for a wide lens"
    )
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    cv2.setNumThreads(1)
    backbone = load_model()
    with np.load(a.camera) as cam, np.load(a.weights) as w:
        info = {k: cam[k] for k in ("K", "size", "frame_ids", "fps") if k in cam}
        start = time.monotonic()
        video, meta = inputs.sequence(a.video, info)
        raw = predict(backbone, video, meta)
        raw.update(augment(raw, video))
        p = refine(raw, w)
        xy = project(p["xyz"], p["K"])
        if not np.isfinite(xy).all():
            raise FloatingPointError("invalid projection")
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with a.output.open("xb") as f:
            np.savez_compressed(
                f,
                **p,
                xy=xy,
                box=boxes(xy, 0),
                raw_xyz=raw["xyz"],
                raw_valid=raw["valid"],
                video_sha256=hashlib.sha256(video).hexdigest(),
            )
        if a.reverse:
            from reverse_pass import is_wide, reverse

            with np.load("fusion.npz") as gates:
                if is_wide(meta, gates["centers"]):
                    back = reverse(backbone, video, meta)
                    with a.reverse.open("xb") as stream:
                        np.savez_compressed(
                            stream,
                            **back,
                            video_sha256=hashlib.sha256(video).hexdigest(),
                        )
        elapsed = time.monotonic() - start
        print(
            f"{len(video)} frames, {p['valid'].sum()} hands, {elapsed:.2f}s decode through save, {len(video) / elapsed:.2f} FPS, {torch.cuda.max_memory_allocated() / 1e9:.2f} GB peak allocated"
        )


if __name__ == "__main__":
    main()
