"""Reproduce small external-camera diagnostics from the public releases."""

import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from fetch import get
from tracks import project


def save(dataset, name, frames, k, xyz, ok, ids):
    n, h, w = frames.shape[:3]
    xy = project(xyz, k)
    visible = ((xy >= 0) & (xy < [w, h])).all(-1).sum(-1) >= 11
    mask = visible & ok & (xyz[..., 2] > 0).all(-1)
    out = Path("data/external") / dataset
    out.mkdir(exist_ok=True, parents=True)
    path = out / (name + ".mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    if not writer.isOpened():
        raise ValueError(path)
    for image in frames:
        writer.write(image)
    writer.release()
    np.savez(
        path.with_suffix(".npz"),
        xyz=xyz,
        mask=mask,
        frame_ids=ids,
        K=k,
        size=[w, h],
        fps=30.0,
    )
    print(name, n, mask.sum(), flush=True)


def inter():
    root = Path("data/inter")
    root.mkdir(exist_ok=True, parents=True)
    files = ["1F_KZ7ilSyhPhXVptMObGD6bPVmuY1jgI", "1kuwuDgIs9PcJfCOcZgrYtef0ay2qBc2e"]
    for name in files:
        get(
            root / name,
            "https://drive.usercontent.google.com/download?id="
            + name
            + "&export=download&confirm=t",
        )
    cameras, labels = [json.loads((root / name).read_text()) for name in files]
    prefix = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/InterHand2.6M/InterHand2.6M.images.30.fps.v1.0/InterHand2.6M.images.30.fps.v1.0.tar.part"
    import requests

    for part in ["aa", "ao", "bh"]:
        path = root / part
        if not path.exists():
            res = requests.get(
                prefix + part, headers={"Range": "bytes=0-33554431"}, timeout=60
            )
            if res.status_code != 206:
                raise ValueError("HTTP range required")
            path.write_bytes(res.content)
        data = path.read_bytes()
        groups = defaultdict(dict)
        # Find complete, checksum-validated tar members in a partial range.
        for m in re.finditer(
            rb"InterHand2.6M_30fps_batch1/images/test/Capture(\d+)/(\w+)/cam(\d+)/image(\d+).jpg",
            data,
        ):
            pos = m.start()
            member = tarfile.TarInfo.frombuf(data[pos : pos + 512], "utf-8", "strict")
            if pos + 512 + member.size > len(data):
                continue
            capture, seq, cam, frame = [x.decode() for x in m.groups()]
            groups[capture, seq, cam][int(frame)] = data[
                pos + 512 : pos + 512 + member.size
            ]
        key = max(groups, key=lambda key: len(groups[key]))
        capture, seq, cam = key
        rows = groups[key]
        runs = np.split(sorted(rows), np.flatnonzero(np.diff(sorted(rows)) > 1) + 1)
        ids = max(runs, key=len)[:81]
        frames = np.stack(
            [cv2.imdecode(np.frombuffer(rows[i], np.uint8), 1) for i in ids]
        )
        c = cameras[capture]
        fx, fy = c["focal"][cam]
        cx, cy = c["princpt"][cam]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        g = [labels[capture][str(i)] for i in ids]
        assert all(r["seq"] == seq for r in g)
        order = [20] + [4 * f + i for f in range(5) for i in (3, 2, 1, 0)]
        world = np.array([r["world_coord"] for r in g]).reshape(len(ids), 2, 21, 3)[
            :, ::-1
        ][:, :, order]
        xyz = (
            (world - np.array(c["campos"][cam])) @ np.array(c["camrot"][cam]).T / 1000.0
        )
        ok = np.array([r["joint_valid"] for r in g]).reshape(len(ids), 2, 21)[:, ::-1][
            :, :, order
        ]
        save("InterHand2.6M", seq + "_" + cam, frames, k, xyz, ok.all(-1), ids)


def giga():
    archive = Path("data/giga.tar.gz")
    get(
        archive,
        "https://huggingface.co/datasets/freddie007/GigaHands/resolve/main/demo/gigahands_demo_all.tar.gz",
    )
    root = Path("data/gigademo")
    view = "brics-odroid-014_cam1"
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or (root / member.name).exists():
                continue
            if (
                "keypoints_3d/" in member.name
                or member.name.endswith("optim_params.txt")
                or (
                    view in member.name
                    and ("rgb_vid/" in member.name or "keypoints_2d/" in member.name)
                )
            ):
                tar.extract(member, root, filter="data")
    audit = {}
    for p in sorted((root / "hand_pose").iterdir()):
        a = next(
            l.split()
            for l in (p / "optim_params.txt").read_text().splitlines()
            if view in l
        )
        fx, fy, cx, cy = map(float, a[3:7])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        d = np.array(a[7:11], float)
        rot = Rotation.from_quat(np.roll(np.array(a[12:16], float), -1)).as_matrix()
        vid = next(p.glob("rgb_vid/" + view + "/*.mp4"))
        cap = cv2.VideoCapture(str(vid))
        frames = np.stack([cv2.undistort(cap.read()[1], k, d) for _ in range(81)])
        cap.release()
        xyz, valid = [], []
        audit[p.name] = {}
        for side in ["left", "right"]:
            f = next(p.glob("keypoints_3d/*/" + side + ".jsonl"))
            x = np.array(list(map(json.loads, f.read_text().splitlines())))[:81]
            chosen = json.loads(
                (f.parent / ("chosen_frames_" + side + ".json")).read_text()
            )
            j = x[:, :, :3] @ rot.T + np.array(a[16:], float)
            xyz.append(j)
            valid.append(np.isin(np.arange(81), chosen) & (x[:, :, 3] > 0).all(-1))
            labels = next(p.glob("keypoints_2d/" + side + "/*/" + view + "*.jsonl"))
            y = np.array(list(map(json.loads, labels.read_text().splitlines())))[
                :81
            ].reshape(-1, 21, 3)
            dist = cv2.projectPoints(j.reshape(-1, 3), np.zeros(3), np.zeros(3), k, d)[
                0
            ].reshape(81, 21, 2)
            err = np.linalg.norm(dist - y[:, :, :2], axis=-1)
            audit[p.name][side] = float(
                np.median(err[(y[:, :, 2] > 0) & (x[:, :, 3] > 0)])
            )
        save(
            "GigaHands",
            p.name + "_" + view,
            frames,
            k,
            np.stack(xyz, 1),
            np.stack(valid, 1),
            np.arange(81),
        )
    Path("runs/giga_reprojection_px.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    inter()
    giga()
