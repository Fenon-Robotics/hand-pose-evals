"""Two nested InterHand2.6M test samples at 1 Hz, using distinct 30-second camera views."""

import concurrent.futures
import hashlib
import re
import tarfile
import json
from pathlib import Path
from collections import defaultdict

import cv2
import requests
import numpy as np

BASE = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/InterHand2.6M/InterHand2.6M.images.30.fps.v1.0/InterHand2.6M.images.30.fps.v1.0.tar.part"
PARTS = "ab ac af ah al az bc be bj bn ad am".split()
CACHE = Path("data/inter")
DEST = Path("runs/extra_slices/inter")
PATTERN = re.compile(
    rb"InterHand2.6M_30fps_batch1/images/test/Capture(\d+)/(\w+)/cam(\d+)/image(\d+).jpg"
)
STEP = 32 * 1024 * 1024


def chunk(part, i):
    path = CACHE / f"{part}.{i}"
    if not path.exists():
        start = STEP * i
        for attempt in range(4):
            try:
                r = requests.get(
                    BASE + part,
                    headers={"Range": f"bytes={start}-{start+STEP-1}"},
                    timeout=20,
                )
                if (
                    r.status_code != 206
                    or len(r.content) != STEP
                    or not r.headers["Content-Range"].startswith(f"bytes {start}-")
                ):
                    raise ValueError((r.status_code, len(r.content)))
                tmp = path.with_suffix(f".{i}.part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                break
            except Exception:
                if attempt == 3:
                    raise
    return path.read_bytes()


def scan(part):
    groups = defaultdict(dict)
    tail = b""
    for i in range(45):
        data = tail + chunk(part, i)
        for m in PATTERN.finditer(data):
            pos = m.start()
            if pos + 512 > len(data):
                continue
            member = tarfile.TarInfo.frombuf(data[pos : pos + 512], "utf8", "strict")
            end = pos + 512 + member.size
            if end > len(data):
                continue
            cap, seq, cam, frame = [v.decode() for v in m.groups()]
            groups[cap, seq, cam][int(frame)] = (
                i * STEP - len(tail) + pos + 512,
                member.size,
            )
        tail = data[-1024 * 1024 :]
        complete = []
        for key, frames in groups.items():
            # Every frame in the source interval must exist before decimation.
            if len(frames) < 900:
                continue
            start = min(frames)
            if all(k in frames for k in range(start, start + 900)):
                complete.append((key, start, frames))
        if len(complete) >= 10:
            print(part, i + 1, len(complete), list(complete[0][0]), flush=True)
            return complete[:10]
    raise ValueError((part, "insufficient complete views", len(complete)))


def read_bytes(part, offset, size):
    data = b""
    while size:
        i, start = divmod(offset, STEP)
        with (CACHE / f"{part}.{i}").open("rb") as f:
            f.seek(start)
            fragment = f.read(size)
        if not fragment:
            raise IOError(part)
        data += fragment
        offset += len(fragment)
        size -= len(fragment)
    return data


def annotation(name, digest):
    path = CACHE / name
    if not path.exists():
        response = requests.get(
            "https://drive.usercontent.google.com/download",
            params={"id": name, "export": "download", "confirm": "t"},
            timeout=90,
        )
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError("Unexpected annotation download")
        path.write_bytes(response.content)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Changed annotation file: {path}")
    return json.loads(content)


def prepare(selections):
    cameras = annotation(
        "1F_KZ7ilSyhPhXVptMObGD6bPVmuY1jgI",
        "831dc3c6bbc867bea384a12a5bf5f7bba85ce326ca5b611e8a84269739ff6a53",
    )
    labels = annotation(
        "1kuwuDgIs9PcJfCOcZgrYtef0ay2qBc2e",
        "f48f6631814fa625ab2b5742c000355a01a320bc43cd3fc2b23b74dd749b4d21",
    )
    dest = DEST / "videos" / "InterHand2.6M"
    dest.mkdir(exist_ok=True, parents=True)
    order = [20] + [4 * f + i for f in range(5) for i in (3, 2, 1, 0)]
    seen = set()
    for idx, ((cap, seq, cam), first, frames) in enumerate(
        v for group in zip(*selections, strict=True) for v in group
    ):
        part = PARTS[idx % len(PARTS)]
        c = cameras[cap]
        fx, fy = c["focal"][cam]
        cx, cy = c["princpt"][cam]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        ids = np.arange(first + 15, first + 900, 30)
        name = f"{idx:03d}_{cap}_{seq}_{cam}_{first}"
        for frame in range(first, first + 900):
            assert (cap, cam, frame) not in seen
            seen.add((cap, cam, frame))
        items = [labels[cap][str(i)] for i in ids]
        assert all(item["seq"] == seq for item in items)
        world = np.asarray([item["world_coord"] for item in items]).reshape(
            -1, 2, 21, 3
        )[:, ::-1][:, :, order]
        xyz = ((world - c["campos"][cam]) @ np.array(c["camrot"][cam]).T) / 1000.0
        valid = np.array([item["joint_valid"] for item in items]).reshape(-1, 2, 21)[
            :, ::-1
        ][:, :, order]
        images = [
            cv2.imdecode(np.frombuffer(read_bytes(part, *frames[i]), np.uint8), 1)
            for i in ids
        ]
        h, w = images[0].shape[:2]
        pixels = xyz @ k.T
        xy = pixels[..., :2] / pixels[..., 2:]
        mask = (
            valid.all(-1)
            & (xyz[..., 2] > 0).all(-1)
            & (((xy >= 0) & (xy < [w, h])).all(-1).sum(-1) >= 11)
        )
        writer = cv2.VideoWriter(
            str(dest / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 1, (w, h)
        )
        assert writer.isOpened()
        for im in images:
            assert im.shape == (h, w, 3)
            writer.write(im)
        writer.release()
        np.savez(
            dest / (name + ".npz"),
            xyz=xyz,
            mask=mask,
            K=k,
            size=[w, h],
            frame_ids=np.arange(len(ids)),
            fps=1.0,
            source_frame_ids=ids,
        )
        print(name, len(ids), mask.sum(), flush=True)
    assert len(seen) == 108000


if __name__ == "__main__":
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        selections = list(pool.map(scan, PARTS))
    prepare(selections)
