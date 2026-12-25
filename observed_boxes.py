"""Unsmoothed RT-DETR detections. Use original and mirrored views independently."""

from pathlib import Path
import numpy as np
import cv2
from nv_hand import decode


def run(jobs):
    from inference.hand_detector_2d.rtdetr import RTDetrConfig

    model = RTDetrConfig(
        weights="data/egohand/hand_detector.onnx", batch_size=12
    ).build(device="cuda", tracking=True)
    cv2.setNumThreads(1)
    for video, source, dest in jobs:
        with np.load(source) as z:
            if dest.exists():
                with np.load(dest) as saved:
                    if str(saved["video_sha256"]) != str(z["video_sha256"]):
                        raise ValueError(dest)
                continue
            frames, meta, digest = decode(video, z, prefix=True)
            if str(z["video_sha256"]) != digest:
                raise ValueError(video)
        observations = np.zeros((len(frames), 2, 6, 6))
        for flip in range(2):
            for start in range(0, len(frames), 36):
                subset = frames[start : start + 36]
                if flip:
                    subset = [cv2.flip(bgr, 1) for bgr in subset]
                for i, rows in enumerate(model.detect_frames(subset), start):
                    for j, det in enumerate(sorted(rows, key=lambda d: -d.score)[:6]):
                        x, y, u, v = det.xyxy
                        if flip:
                            x, u = meta["size"][0] - 1 - u, meta["size"][0] - 1 - x
                        observations[i, flip, j] = [
                            x,
                            y,
                            u,
                            v,
                            det.score,
                            (det.label_id - 1) ^ flip,
                        ]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            np.savez_compressed(
                f, **meta, video_sha256=digest, observations=observations
            )
        print(dest, len(frames), flush=True)
        del frames
    model.close()


def caches():
    from nv_pilot import video_path

    for group in [
        "challenge",
        "panel",
        "holdout",
        "events",
        "pilot",
        "fresh",
        "motion",
    ]:
        root = Path("runs") if group == "pilot" else Path("runs", group)
        for p in sorted((root / "pilot/test").glob("*/*.npz")):
            ds = p.parent.name
            if ds not in ("EHLE", "HOT3D", "EgoDex") or p.name.endswith(".ref.npz"):
                continue
            vid = (
                video_path("test", ds, p.stem)
                if group == "pilot"
                else Path("data", group, ds, p.stem + ".mp4")
            )
            yield vid, p, Path("runs/observations", group, ds, p.name)


if __name__ == "__main__":
    import sys

    run(caches() if len(sys.argv) == 1 else [tuple(map(Path, sys.argv[1:]))])
