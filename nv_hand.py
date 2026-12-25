"""Offline, monocular RT-DETR + EgoHand-v1 adapter for calibrated video."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import cv2
import inputs

SOMA21 = [i for i in range(25) if i not in (5, 10, 15, 20)]


def build(batch_size=12):
    import torch
    import yaml
    from soma import get_assets_dir
    from inference.hand_detector_2d.configs import rtdetr
    from inference.pipeline.pipeline import EgoHandInferencePipeline
    from inference.pipeline.predictor import EgoHandPredictor

    weights = Path("data/egohand")
    config = yaml.safe_load(Path(rtdetr.__file__).with_suffix(".yaml").read_text())
    config["rtdetr_config"]["weights"] = str(weights / "hand_detector.onnx")
    detector = rtdetr.build(config, "cuda", batch_size, True)
    predictor = EgoHandPredictor.from_checkpoint(
        egohand_ckpt_path=str(weights / "egohand_s060000.ckpt"),
        soma_hand_data_folder=str(get_assets_dir()),
        batch_size=batch_size,
        device="cuda",
        dtype=torch.float16,
        smooth=True,
        use_perspective_cropping=True,
    )
    return EgoHandInferencePipeline(predictor, detector)


def run_clip(pipeline, bgr, meta):
    from inference.camera.types import ImageData

    from inference.camera.camera_models import load_camera_calibration

    h, w = bgr[0].shape[:2]
    k = load_camera_calibration(
        dict(
            model="PINHOLE",
            image_width=w,
            image_height=h,
            camera_matrix=dict(matrix_3x3=meta["K"]),
            distortion_coefficients=[],
        )
    )
    images = {
        f"{i:06d}": ImageData(frame, k, None, None) for i, frame in enumerate(bgr)
    }
    ids = meta["frame_ids"]
    times = dict(zip(images, ((ids - ids[0]) / meta["fps"]).tolist(), strict=True))
    with TemporaryDirectory() as tmp:
        out = pipeline.run(
            image_data_per_image=images,
            write_soma_npzs=False,
            output_folder=tmp,
            frame_times=times,
        )
    return out["inference_results_per_hand"]


def convert(records, meta):
    """Add camera translation once and omit four extra SOMA palm landmarks."""
    xyz = np.zeros((len(meta["frame_ids"]), 2, 21, 3), np.float32)
    valid = np.zeros(xyz.shape[:2], bool)
    score = np.zeros(valid.shape, np.float32)
    for side, name in enumerate(("left", "right")):
        for frame, record in records[name].items():
            i = int(frame)
            if not 0 <= i < len(xyz):
                raise ValueError("prediction outside clip")
            local = np.asarray(record["pred_keypoints_3d"])
            t = np.asarray(record["transl"])
            if local.shape != (25, 3) or t.shape != (3,):
                raise ValueError("unexpected EgoHand joint or translation layout")
            points = local[SOMA21] + t
            if not np.isfinite(points).all() or (points[:, 2] <= 0).any():
                continue
            xyz[i, side] = points
            valid[i, side] = True
            # Rank tracks by mean crop keypoint presence. No score threshold.
            presence = np.asarray(record["pred_kp2d_crop_presence"], dtype=float)
            if not np.isfinite(presence).all() or not presence.size:
                raise ValueError("invalid crop presence")
            score[i, side] = presence.mean()
    return dict(xyz=xyz, valid=valid, score=score, **meta)


def decode(path, camera, prefix=False):
    import hashlib

    meta = {key: camera[key] for key in ("K", "size", "frame_ids", "fps")}
    inputs.validate(meta["K"], meta["size"], meta["frame_ids"], meta["fps"])
    digest = hashlib.sha256()
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for i in range(len(meta["frame_ids"])):
            ok, bgr = cap.read()
            if not ok or bgr.shape[1::-1] != tuple(meta["size"]):
                raise ValueError(f"{path}: bad frame {i}")
            digest.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            frames.append(bgr)
        if not prefix and cap.read()[0]:
            raise ValueError(f"{path}: more frames than camera entries")
    finally:
        cap.release()
    return frames, meta, digest.hexdigest()


def infer(video, camera, output, weights=None):
    from model import refine
    from tracks import boxes, project

    if output.exists():
        raise FileExistsError(output)
    with np.load(camera) as cam:
        frames, meta, digest = decode(video, cam)
    raw = convert(run_clip(build(), frames, meta), meta)
    if weights is None:
        pose = dict(raw, recovered=np.zeros_like(raw["valid"]))
    else:
        with np.load(weights) as params:
            pose = refine(raw, params)
    xy = project(pose["xyz"], meta["K"])
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            **pose,
            xy=xy,
            box=boxes(xy, 0),
            raw_xyz=raw["xyz"],
            raw_valid=raw["valid"],
            video_sha256=digest,
        )
    print(f"{len(frames)} frames, {pose['valid'].sum()} hands saved to {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--weights", type=Path, help="Optional EgoHand-specific residual checkpoint"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    infer(args.video, args.camera, args.output, args.weights)
