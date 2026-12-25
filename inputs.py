"""Calibrated monocular sequences, always in wrist + thumb-to-little order."""

import json
from pathlib import Path

import cv2
import numpy as np

SETS = (
    "HOT3D",
    "EgoStandard",
    "EgoDex",
    "Ego-Exo4D",
    "EHLE",
    "InterHand2.6M",
    "GigaHands",
)
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def validate(k, size, ids, fps):
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
    ):
        raise ValueError("need constant rectified pinhole calibration")
    if len(size) != 2 or min(size) <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid resolution or FPS")
    if (
        ids.ndim != 1
        or len(ids) < 2
        or ids.dtype.kind not in "iu"
        or (ids[1:] <= ids[:-1]).any()
    ):
        raise ValueError("need increasing integer source IDs")


def sequence(video, info, limit=None):
    k, size, ids = info["K"], tuple(info["size"]), info["frame_ids"]
    cap = cv2.VideoCapture(str(video))
    fps = float(info.get("fps", cap.get(cv2.CAP_PROP_FPS)))
    validate(k, size, ids, fps)
    n = min(len(ids), limit or len(ids))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(ids):
        raise ValueError(f"{video}: frame count mismatch")
    frames = []
    for i in range(n):
        ok, frame = cap.read()
        if not ok or frame.shape[1::-1] != size:
            raise ValueError(f"{video}: bad frame {i}")
        frames.append(frame[:, :, ::-1])
    if n == len(ids) and cap.read()[0]:
        raise ValueError("extra video frames")
    cap.release()
    return np.stack(frames), {"K": k, "size": size, "frame_ids": ids[:n], "fps": fps}


def pilot():
    import egodex
    from utils.io import load_camera
    from utils.mano import ManoModel

    base = Path("data/hot")
    split = json.loads(Path("data/hot_split.json").read_text())
    mano = ManoModel(device="cpu")
    for group in ["train", "test"]:
        root = Path("data/ego_train" if group == "train" else "vidi/egodex_trial/data")
        jobs = []
        for f in sorted(root.glob("*.mp4")):
            g, k = egodex.load(f.with_suffix(".hdf5"))
            jobs.append(
                (
                    "EgoDex",
                    f,
                    {
                        "K": k,
                        "size": (1920, 1080),
                        "frame_ids": np.arange(len(g)),
                        "fps": 30.0,
                        "xyz": g[:, :, ORDER],
                        "mask": egodex.in_view(g, k, 1920, 1080),
                    },
                )
            )
        for f in sorted((base / "mp4/rgb_480p").glob("*.mp4")):
            if f.stem not in split[group]:
                continue
            cam = load_camera(base / "cameras_json" / (f.stem + ".json"))
            k, ids = cam["K"][0], cam["source_frame_ids"]
            with np.load(base / "mano" / (f.stem + ".npz")) as z:
                if not np.array_equal(z["source_frame_ids"], ids) or not np.allclose(
                    cam["K"], k
                ):
                    raise ValueError(f)
                g = mano.mano2joint(
                    {
                        x: z[x]
                        for x in (
                            "global_orient",
                            "hand_pose",
                            "betas",
                            "cam_trans",
                            "valid",
                        )
                    }
                )[:, :, ORDER].astype(float)
                mask = z["valid"].astype(bool) & egodex.in_view(g, k, *cam["size"])
                jobs.append(
                    (
                        "HOT3D",
                        f,
                        {
                            "K": k,
                            "size": cam["size"],
                            "frame_ids": ids,
                            "fps": cam["fps"],
                            "xyz": g,
                            "mask": mask,
                        },
                    )
                )
        # Interleave cameras to make early training checks representative.
        for ds, f, info in sorted(jobs, key=lambda x: x[1].stem.lower()):
            yield group, ds, f, info


def prepared(root):
    for ds in SETS:
        for video in sorted((root / ds).glob("*.mp4")):
            with np.load(video.with_suffix(".npz"), allow_pickle=False) as z:
                yield "test", ds, video, dict(z)
