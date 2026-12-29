"""Run the frozen FenHands checkpoint on a short rectified video with known intrinsics."""

import argparse
import hashlib
from pathlib import Path
import cv2
import torch
import numpy as np
import fah_hand
from .model import FenHands
from .tracking import thumbnails

SIDE = 320
CHECKPOINT = (
    (Path(__file__).resolve().parents[1] / "tools/study/checkpoint.sha256")
    .read_text()
    .split()[0]
)


CANDIDATE = "9501285d413b8758bfa86f2c52fb6d0380e8741e65d85405ac4a654814c6307f"


def load(path):
    from .candidate import Candidate

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == CANDIDATE:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["parent"] != CHECKPOINT or state["format"] != 1:
            raise ValueError("Unexpected candidate metadata")
        net = Candidate()
        net.load_state_dict(state["weights"], strict=True)
        net.checkpoint = digest
        return net.eval().requires_grad_(False)
    if digest != CHECKPOINT:
        raise ValueError("This checkpoint does not match the published evaluation")
    net = FenHands()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.checkpoint = digest
    return net.eval().requires_grad_(False)


def encode(model, bgr, cam):
    # Keep competing hands, including those with identical predicted side.
    regions = fah_hand.run_clip(model, bgr, cam)
    n = len(regions)
    out = dict(
        xyz=np.zeros((n, 4, 21, 3), np.float32),
        head_xy=np.zeros((n, 4, 21, 2), np.float32),
        score=np.zeros((n, 4), np.float32),
        valid=np.zeros((n, 4), bool),
        right=np.zeros((n, 4), bool),
    )
    for i, items in enumerate(regions):
        for k, h in enumerate(sorted(items, key=lambda h: -float(h["score"]))[:4]):
            out["xyz"][i, k] = np.asarray(h["joints3d"])
            out["head_xy"][i, k] = np.asarray(h["joints2d"])
            out["right"][i, k] = h["is_right"]
            out["score"][i, k] = h["score"]
            out["valid"][i, k] = (
                np.isfinite(out["xyz"][i, k]).all()
                and (out["xyz"][i, k, :, 2] > 0).all()
            )
    return out


def resize(frame):
    return cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def features(net, rgb):
    x = (
        torch.as_tensor(rgb, device="cuda")
        .permute(0, 3, 1, 2)
        .contiguous(memory_format=torch.channels_last)
        .half()
        / 255
    )
    keep = {}
    for i, m in enumerate(net.layers):
        if i > 18:
            break
        if isinstance(m.f, int):
            z = x if m.f == -1 else keep[m.f]
        else:
            z = [x if k == -1 else keep[k] for k in m.f]
        x = m(z)
        if i in net.save or i in (15, 18):
            keep[i] = x
    return keep[15], keep[18]


@torch.no_grad()
def observe(enc, net, rgb):
    image = np.stack([resize(a) for a in rgb])
    parts = []
    for start in range(0, len(image), 25):
        f, c = features(enc, image[start : start + 25])
        parts.append(net.spatial_output(f, c))
    return dict(
        zip(["prob", "box", "points"], [np.concatenate(g) for g in zip(*parts)])
    )


def infer(encoder, net, frames, k, fps):
    if len(frames) < 5 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("At least five frames and positive fps required")
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    cam = dict(
        size=np.array(frames[0].shape[1::-1]),
        K=k,
        frame_ids=np.arange(len(frames)),
        fps=fps,
    )
    rgb = [cv2.cvtColor(a, cv2.COLOR_BGR2RGB) for a in frames]
    image = thumbnails(rgb)
    d = dict(**cam, **encode(encoder, frames, cam))
    # Reuse the exact detector layers already resident in the pose pipeline.
    net.spatial.cuda().to(memory_format=torch.channels_last)
    spatial = observe(encoder.method.detector.net, net, rgb)
    if net.checkpoint == CANDIDATE:
        return net.run(encoder, np.stack(rgb), dict(d, thumb=image), spatial)
    out = net.predict(d, image, spatial)
    return dict(
        **cam,
        **{
            field: out[field]
            for field in (
                "xyz",
                "score",
                "valid",
                "recovered",
                "indices",
                "boxes",
                "wearer_xy",
                "wearer_box",
                "wearer_valid",
                "wearer_score",
                "from_crop",
                "carried",
            )
        }
    )


if __name__ == "__main__":
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("video")
    opt.add_argument("output", type=Path)
    opt.add_argument(
        "--camera", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"), required=True
    )
    opt.add_argument("--start", type=int, default=0)
    opt.add_argument("--length", type=int, help="limit decoded frames")
    opt.add_argument("--checkpoint", type=Path, required=True)
    args = opt.parse_args()
    if args.output.exists():
        opt.error("Output already exists")
    if args.start < 0 or (args.length is not None and args.length < 5):
        opt.error("Use a nonnegative start and at least five frames")
    net = load(args.checkpoint)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise OSError("Could not open recording")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    bgr = []
    while args.length is None or len(bgr) < args.length:
        ok, img = cap.read()
        if not ok:
            break
        bgr.append(img)
    cap.release()
    fx, fy, cx, cy = args.camera
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    result = infer(fah_hand.build(), net, bgr, k, fps)
    result["frame_ids"] += args.start
    with args.output.open("xb") as f:
        np.savez_compressed(f, checkpoint=net.checkpoint, **result)
    print("Frames", len(bgr), "hands", result["valid"].sum())
