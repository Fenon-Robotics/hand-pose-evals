"""Time reversal with a horizontal reflection or a half-turn. FAH-H camera coordinates."""

from pathlib import Path
import cv2
import numpy as np
from nv_hand import decode


def transform(meta, turn):
    k = meta["K"].copy()
    k[0, 2] = meta["size"][0] - 1 - k[0, 2]
    if turn:
        k[1, 2] = meta["size"][1] - 1 - k[1, 2]
    return dict(meta, K=k)


def restore(pred, meta, turn):
    # A proper rotation preserves handedness. A reflection exchanges it.
    stride = 1 if turn else -1

    def undo(a):
        return a[::-1, ::stride].copy()

    v = undo(pred["valid"])
    xyz = undo(pred["xyz"])
    xyz[..., 0] *= -1
    uv = undo(pred["head_xy"])
    uv[..., 0] = meta["size"][0] - 1 - uv[..., 0]
    if turn:
        xyz[..., 1] *= -1
        uv[..., 1] = meta["size"][1] - 1 - uv[..., 1]
    uv[~v] = 0
    return dict(meta, valid=v, xyz=xyz, head_xy=uv, score=undo(pred["score"]))


def infer(model, frames, meta):
    import fah_hand

    output = {}
    for turn, prefix in [(False, "mirror_"), (True, "turn_")]:
        transformed = transform(meta, turn)
        images = [cv2.flip(frame, -1 if turn else 1) for frame in reversed(frames)]
        p = fah_hand.convert(fah_hand.run_clip(model, images, transformed), transformed)
        q = restore(p, meta, turn)
        for key in ("valid", "xyz", "head_xy", "score"):
            output[prefix + key] = q[key]
    return dict(meta, **output)


def jobs():
    for split in ["train", "extra", "test"]:
        for src in sorted(Path("runs/giga_fit/poses", split).glob("*.npz")):
            yield Path("data/giga_fit/video/External", src.stem + ".mp4"), src, Path(
                "runs/views", split, src.name
            )
    for name, folder in [("pilot", "runs"), ("studio", "runs/studio")]:
        for src in sorted(Path(folder, "fah_pilot/test/GigaHands").glob("*.npz")):
            if src.name.endswith(".ref.npz"):
                continue
            yield Path(
                "data",
                "external" if name == "pilot" else name,
                "GigaHands",
                src.stem + ".mp4",
            ), src, Path("runs/views", name, src.name)


def run(jobs):
    import fah_hand

    model = None
    cv2.setNumThreads(1)
    for video, src, out in jobs:
        with np.load(src) as p:
            if out.exists():
                with np.load(out) as cached:
                    if str(p["video_sha256"]) != str(cached["video_sha256"]):
                        raise ValueError(out)
                continue
            frames, meta, digest = decode(video, p, prefix=True)
            if digest != str(p["video_sha256"]):
                raise ValueError(video)
        if model is None:
            model = fah_hand.build()
        pred = infer(model, frames, meta)
        out.parent.mkdir(exist_ok=True, parents=True)
        temp = out.with_suffix(".partial.npz")
        np.savez_compressed(temp, **pred, video_sha256=digest)
        temp.replace(out)
        print(
            out,
            int(pred["mirror_valid"].sum()),
            int(pred["turn_valid"].sum()),
            flush=True,
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        run(jobs())
    elif len(sys.argv) == 4:
        run([tuple(map(Path, sys.argv[1:]))])
    else:
        raise ValueError("expected video, FAH predictions, and destination")
