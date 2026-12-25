"""Build supplemental HOT3D clips with native hand landmarks from BOP's labeled split."""

import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from hand_tracking_toolkit import camera, math_utils
from hand_tracking_toolkit.hand_models import umetrack_hand_model as ume

OUTPUT = Path("data/extra_slices/hot/HOT3D")
CLIPS = {
    "quest": [0, 257, 514, 771, 1028, 1285],
    "aria": [1849, 2152, 2300, 2455, 2758, 3061, 3364],
}
# The 20 native landmarks have no thumb base. The scorer excludes slots 0 and 1
# from all joint errors. Repeat the wrist in slot 1 solely for input layout.
ORDER = [5, 5, 6, 7, 0, 8, 9, 10, 1, 11, 12, 13, 2, 14, 15, 16, 3, 17, 18, 19, 4]
K = np.array([[260.0, 0.0, 239.5], [0.0, 260.0, 239.5], [0.0, 0.0, 1.0]])


def fetch(device, clip):
    path = Path("data") / device / f"clip-{clip:06d}.tar"
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        split = "train_quest3" if device == "quest" else "train_aria"
        url = f"https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/{split}/{path.name}"
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def reference(hand, side, model, cam):
    p = hand["umetrack_pose"]
    t = p["T_world_from_wrist"]
    world = math_utils.quat_trans_to_matrix(
        *t["quaternion_wxyz"], *t["translation_xyz"]
    )
    pose = ume.UmeTrackHandPose(
        torch.tensor(side), torch.tensor(p["joint_angles"]), torch.from_numpy(world)
    )
    pts = ume.forward_kinematics(pose, model, requires_mesh=False)[0].numpy()
    xyz = cam.world_to_eye(pts)
    # HOT3D stores both headsets rotated. Apply the same clockwise rotation
    # to camera-space landmarks as to the image rays.
    return xyz[:, [1, 0, 2]] * [-1, 1, 1]


CONDITIONS = ("motion", "blur", "lowlight", "occlusion", "edge", "angle", "control")


def rank_windows(xyz, mask, visibility, images):
    """Six label/image-only difficulty proxies for all 41-frame windows."""
    wrists = xyz[:, :, 5]
    velocity = np.linalg.norm(np.diff(wrists, axis=0), axis=-1)
    motion = np.where(mask[:-1] & mask[1:], velocity, 0.0).max(1)
    projected = xyz @ K.T
    uv = projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)
    border = np.minimum(uv, 479 - uv).min((2, 3))
    normals = np.cross(xyz[:, :, 8] - wrists, xyz[:, :, 17] - wrists)
    denom = np.linalg.norm(normals, axis=-1) * np.linalg.norm(wrists, axis=-1)
    oblique = 1 - abs((normals * wrists).sum(-1)) / np.maximum(denom, 1e-9)
    signals = np.stack(
        [
            np.r_[0, motion],
            [-cv2.Laplacian(im, cv2.CV_32F).var() for im in images],
            [-im.mean() for im in images],
            np.where(mask, 1 - visibility, 0).max(1),
            np.where(mask, np.clip(1 - border / 80, 0, 2), 0).max(1),
            np.where(mask, oblique, 0).max(1),
        ],
        axis=1,
    )
    return np.lib.stride_tricks.sliding_window_view(signals, 41, axis=0).mean(2)


def choose(candidates):
    # Assign one participant to each challenge type, plus one easier control.
    # Each score ranks all candidate windows before model inference.
    from scipy.stats import rankdata
    from scipy.optimize import linear_sum_assignment

    scores = np.stack(candidates)
    ranks = rankdata(scores.reshape(-1, 6), axis=0).reshape(scores.shape) / (
        len(scores) * scores.shape[1]
    )
    ranks = np.concatenate([ranks, 1 - ranks.mean(axis=2, keepdims=True)], axis=2)
    rows, cols = linear_sum_assignment(ranks.max(axis=1), maximize=True)
    return [(CONDITIONS[j], int(ranks[i, :, j].argmax())) for i, j in zip(rows, cols)]


def prepare(device, clip, choice=None):
    stream = "1201-1" if device == "quest" else "214-1"
    path = fetch(device, clip)
    with tarfile.open(path) as archive:

        def read(i, field):
            return archive.extractfile(f"{i:06d}.{field}").read()

        model = ume.from_json(
            json.load(archive.extractfile("__hand_shapes.json__"))["umetrack"]
        )
        n = 150
        xyz = np.zeros((n, 2, 20, 3))
        mask = np.zeros((n, 2), bool)
        visibility = np.ones((n, 2))
        clock = []
        cams = []
        for i in range(n):
            info = json.loads(read(i, "info.json"))
            clock.append(info["image_timestamps_ns"][stream])
            frame = json.loads(read(i, "cameras.json"))[stream]
            cam = camera.from_json(frame)
            cams.append(cam)
            if i == 0:
                v, u = np.mgrid[:480, :480]
                rays = np.stack(
                    [(v - 239.5) / 260.0, (239.5 - u) / 260.0, np.ones_like(u)], axis=-1
                )

            hands = json.loads(read(i, "hands.json"))
            for side, name in enumerate(("left", "right")):
                if not hands.get(name) or "umetrack_pose" not in hands[name]:
                    continue
                points = reference(hands[name], side, model, cam)
                visibility[i, side] = hands[name]["visibilities_modeled"].get(stream, 0)
                xyz[i, side] = points
                uv = points @ K.T
                uv = uv[:, :2] / uv[:, 2:]
                mask[i, side] = (points[:, 2] > 0).all() and (
                    (uv >= 0) & (uv < 480)
                ).all(-1).sum() >= 10
        if device == "aria" and choice is None:
            images = [
                cv2.imdecode(
                    np.frombuffer(read(i, "image_" + stream + ".jpg"), np.uint8),
                    cv2.IMREAD_REDUCED_GRAYSCALE_4,
                )
                for i in range(n)
            ]
            return rank_windows(xyz, mask, visibility, images)
        condition, start = choice if choice is not None else ("center", (n - 41) // 2)
        ids = np.arange(start, start + 41)
        assert np.all(np.diff(clock) > 0)
        name = f"{device}_{condition}_{clip:06d}_{info['sequence_id']}_{start}"
        writer = cv2.VideoWriter(
            str(OUTPUT / (name + ".mp4")),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (480, 480),
        )
        assert writer.isOpened()
        for i in ids:
            image = cv2.imdecode(
                np.frombuffer(read(i, "image_" + stream + ".jpg"), np.uint8), 1
            )
            assert image.shape[:2] == (cam.height, cam.width)
            mapping = cams[i].eye_to_window(rays).astype(np.float32)
            writer.write(cv2.remap(image, mapping, None, cv2.INTER_LINEAR))
        writer.release()
        np.savez(
            OUTPUT / (name + ".npz"),
            K=K,
            xyz=xyz[ids][:, :, ORDER],
            mask=mask[ids],
            frame_ids=ids,
            size=[480, 480],
            fps=30.0,
        )
        print(name, mask[ids].sum(), np.median(np.diff(clock)) / 1e6, flush=True)


def candidate(clip):
    return prepare("aria", clip)


def render(args):
    return prepare(*args)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        choices = choose(list(pool.map(candidate, CLIPS["aria"])))
        print(choices, flush=True)
        jobs = [("aria", clip, c) for clip, c in zip(CLIPS["aria"], choices)]
        jobs.extend(("quest", clip, None) for clip in CLIPS["quest"])
        list(pool.map(render, jobs))
