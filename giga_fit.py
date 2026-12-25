"""Additional external-camera calibration and unseen subject check."""

import csv, gzip, hashlib, json, tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import requests
import numpy as np
from scipy.spatial.transform import Rotation
from fetch import get
from tracks import project

ROOT = Path("data/giga_fit")
URL = "https://huggingface.co/datasets/freddie007/GigaHands/resolve/0908ac4be5688d8c5c881807348e872c3e67cba9/"
VIEW = "brics-odroid-014_cam1"


def choose():
    get(ROOT / "index.gz", URL + "multiview_rgb_vids/tar_index.csv.gz")
    with gzip.open(ROOT / "index.gz", "rt") as f:
        choices = {}
        for r in csv.DictReader(f):
            if (
                r["camera"] == VIEW
                and r["file"].endswith(".mp4")
                and int(r["sequence"]) == 0
            ):
                number = int(r["session"].split("-")[0][1:])
                if number not in (36, 41, 44, 52):
                    choices.setdefault(number, r)
    # 12 calibration subjects and six new test subjects, no demo identities.
    return [
        ("train" if i < 12 else "test", choices[s])
        for i, s in enumerate(sorted(choices)[:18])
    ]


def prepare(job):
    split, r = job
    name = r["session"]
    frames = ROOT / (name + ".mp4")
    archive = ROOT / (name + ".tar.gz")
    get(archive, URL + "hand_poses/" + archive.name)
    if not frames.exists():
        start, n = int(r["offset"]), int(r["size"])
        with requests.get(
            URL + r["tar"],
            headers={"Range": f"bytes={start}-{start+n-1}"},
            timeout=90,
            stream=True,
        ) as response:
            if response.status_code != 206 or len(response.content) != n:
                raise ValueError(f"{name}: bad video range")
            frames.write_bytes(response.content)
    with tarfile.open(archive) as tar:

        def read(file):
            return tar.extractfile(name + "/" + file).read().decode()

        a = next(l.split() for l in read("optim_params.txt").splitlines() if VIEW in l)
        fx, fy, cx, cy = map(float, a[3:7])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        distortion = np.asarray(a[7:11], float)
        rot = Rotation.from_quat(np.roll(np.asarray(a[12:16], float), -1)).as_matrix()
        xyz = []
        valid = []
        for side in ("left", "right"):
            labels = np.array(
                list(
                    map(
                        json.loads,
                        read("keypoints_3d/000/" + side + ".jsonl").splitlines(),
                    )
                )
            )
            good = json.loads(read(f"keypoints_3d/000/chosen_frames_{side}.json"))
            xyz.append(labels[:, :, :3] @ rot.T + np.asarray(a[16:], float))
            valid.append(
                np.isin(np.arange(len(labels)), good) & (labels[:, :, 3] > 0).all(-1)
            )
    cap = cv2.VideoCapture(str(frames))
    n = min(len(xyz[0]), len(xyz[1]), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ids = np.arange(n)[max(0, n // 2 - 10) : n // 2 + 10]
    target = ROOT / "video" / "External"
    target.mkdir(parents=True, exist_ok=True)
    path = target / (name + ".mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ids[0]))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720)
    )
    if not writer.isOpened():
        raise IOError(name)
    for i in ids:
        ok, img = cap.read()
        if not ok or img.shape[:2] != (720, 1280):
            raise ValueError(name)
        writer.write(cv2.undistort(img, k, distortion))
    writer.release()
    cap.release()
    cap = cv2.VideoCapture(str(path))
    digest = hashlib.sha256()
    for i in ids:
        digest.update(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB))
    cap.release()
    x = np.stack([arr[ids] for arr in xyz], axis=1)
    mask = np.stack([arr[ids] for arr in valid], axis=1)
    pixels = project(x, k)
    mask &= (x[..., 2] > 0).all(2) & (
        ((pixels >= 0) & (pixels < [1280, 720])).all(-1).sum(-1) >= 11
    )
    folder = Path("runs/giga_fit/input") / split / "External"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / (name + ".ref.npz"),
        K=k,
        frame_ids=ids,
        size=(1280, 720),
        fps=30.0,
        gt=x,
        mask=mask,
        video_sha256=digest.hexdigest(),
    )
    print(split, name, len(ids), mask.sum(), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare, choose()))
