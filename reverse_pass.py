"""Reverse-time mirrored ViDiHand2 pass for wide-angle videos."""

import argparse
from pathlib import Path
import numpy as np
import cv2
from extract import predict
from nv_hand import decode
from nv_pilot import video_path
from blend import check_pair, files
from model import camera, basis


def is_wide(p, centers):
    k = p["K"]
    fov = 2 * np.arctan(p["size"][0] / (2 * k[0, 0]))
    return fov >= np.deg2rad(75) or basis(camera(k, p["size"]), centers).max() >= 0.05


def reflect(k, width):
    k = k.copy()
    k[0, 2] = width - 1 - k[0, 2]
    return k


def invert(xyz, valid, score):
    return dict(
        xyz=xyz[::-1, ::-1] * np.array([-1, 1, 1], xyz.dtype),
        valid=valid[::-1, ::-1],
        score=score[::-1, ::-1],
    )


def reverse(model, video, meta):
    mirrored = dict(meta, K=reflect(meta["K"], meta["size"][0]))
    pred = predict(model, np.ascontiguousarray(video[::-1, :, ::-1]), mirrored)
    return dict(**invert(pred["xyz"], pred["valid"], pred["score"]), **meta)


def jobs(groups):
    for group in groups:
        root = Path("runs") if group == "pilot" else Path("runs") / group
        for rel in files(root / "pilot", "test"):
            ds = rel.parent.name
            video = (
                video_path("test", ds, rel.stem)
                if group == "pilot"
                else Path("data") / group / ds / (rel.stem + ".mp4")
            )
            yield video, root / "pilot" / rel, root / "reverse" / rel


def cache(groups):
    from vidihand_v2.inference import load_model

    cv2.setNumThreads(1)
    centers = np.load("fusion.npz")["centers"]
    model = None
    for video, src, dest in jobs(groups):
        with np.load(src) as reference:
            if not is_wide(reference, centers):
                continue
            if dest.exists():
                with np.load(dest) as z:
                    check_pair(reference, z)
                continue
            frames, meta, digest = decode(video, reference, prefix=True)
            if digest != str(reference["video_sha256"]):
                raise ValueError(video)
        if model is None:
            model = load_model()
        rgb = np.asarray(frames)[:, :, :, ::-1]
        del frames
        result = reverse(model, rgb, meta)
        del rgb
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **result, video_sha256=digest)
        tmp.replace(dest)
        print(video, len(meta["frame_ids"]), result["valid"].sum(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("groups", nargs="+")
    cache(cli.parse_args().groups)
