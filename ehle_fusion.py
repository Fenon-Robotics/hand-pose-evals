"""Use full clips and the official EHLE evaluator on a small challenge sample."""

import json
import random
from pathlib import Path
import numpy as np
from ehle.data import load_metadata, load_clip
from ehle.evaluate import evaluate
from fetch import get
from tracks import boxes, project

ROOT = Path("data/ehle")
FOLDER = Path("data/challenge/EHLE")
OUT = Path("runs/challenge")


def sample(panel=False):
    rng = random.Random(402)
    meta = load_metadata(ROOT)
    labels = ["crossing", "hand_overlap", "bystander", "fast_motion"]
    selected = []
    for condition in labels:
        ids = sorted(
            cid
            for cid, m in meta.items()
            if m["sampled_condition"] == condition
            and m["keypoints_final"]
            and m["source"] == "xperience10m"
        )
        selected.append(rng.choice(ids))
    if not panel:
        return selected
    sessions = {meta[cid]["session"] for cid in selected}
    cohort = []
    for condition, count in zip(labels, (3, 3, 1, 1)):
        ids = sorted(
            cid
            for cid, m in meta.items()
            if condition in m["conditions"]
            and m["sampled_condition"] == condition
            and m["keypoints_final"]
            and m["source"] == "xperience10m"
        )
        for _ in range(count):
            cid = rng.choice([c for c in ids if meta[c]["session"] not in sessions])
            sessions.add(meta[cid]["session"])
            cohort.append(cid)
    return cohort


def prepare(panel=False, *, ids=None, folder=None):
    destination = folder or FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    for cid in sample(panel) if ids is None else ids:
        meta = load_metadata(ROOT)[cid]
        folder = ROOT / "clips" / cid
        for f in ("calib.json", "left.mp4"):
            get(
                folder / f,
                f"https://huggingface.co/datasets/ropedia-ai/EHLE/resolve/main/clips/{cid}/{f}",
            )
        cam = json.loads((folder / "calib.json").read_text())
        left = cam["left"]
        k = np.array(
            [[left["fx"], 0, left["cx"]], [0, left["fy"], left["cy"]], [0, 0, 1]]
        )
        if not cam["rectified"] or cam["camera_model"] != "pinhole":
            raise ValueError(cid)
        video = destination / (cid + ".mp4")
        if not video.exists():
            video.symlink_to((folder / "left.mp4").resolve())
        n = cam["n_frames"]
        xy = np.zeros((n, 2, 21, 2))
        mask = np.zeros((n, 2, 21), bool)
        clip = load_clip(ROOT, meta)
        space = clip.scoring
        for frame, items in zip(clip.reviewed_frames, clip.refs["left"]):
            for item in items:
                if item.role == "W" and item.kp2d is not None:
                    s = int(item.side == "R")
                    xy[frame, s] = (np.asarray(item.kp2d) - [0, space.band]) / [
                        space.sx,
                        space.sy,
                    ] + [space.x0, space.y0]
                    mask[frame, s] = True
        np.savez_compressed(
            destination / (cid + ".npz"),
            xy=xy,
            mask=mask,
            K=k,
            size=cam["image_size"],
            fps=cam["fps"],
            frame_ids=np.arange(n),
        )
        print(meta["sampled_condition"], cid, n, flush=True)


def score(method, panel=False):
    ids = sample(panel)
    dest = OUT / ("official_" + method)
    dest.mkdir(parents=True, exist_ok=True)
    system = json.loads(Path("runs/vidihand2/system.json").read_text())
    system["name"] = method
    system["score_threshold"] = 0.05
    (dest / "system.json").write_text(json.dumps(system))
    for cid in ids:
        with np.load(OUT / method / "EHLE" / (cid + ".npz")) as z:
            xy = project(z["xyz"], z["K"])
            bb = boxes(xy)
            frames = []
            for i, frame in enumerate(z["frame_ids"]):
                hands = [
                    dict(
                        score=float(z["score"][i, s]),
                        side=side,
                        track_id=side[0].upper(),
                        kp2d=xy[i, s].tolist(),
                        box=bb[i, s].tolist(),
                    )
                    for s, side in enumerate(("left", "right"))
                    if z["valid"][i, s]
                ]
                frames.append(dict(frame=int(frame), hands=hands))
        (dest / (cid + ".json")).write_text(json.dumps(dict(clip_id=cid, left=frames)))
    result = evaluate(str(ROOT), str(dest), clip_ids=ids, workers=2, n_boot=0)
    (OUT / (method + "_ehle.json")).write_text(json.dumps(result, indent=2))
    row = result["views"]["left"]["groups"]["all"]
    print(
        method,
        {
            k: row[k]
            for k in [
                "clips",
                "frames",
                "wearer_recall",
                "precision",
                "side_error",
                "kp_recall@0.1",
            ]
        },
    )


if __name__ == "__main__":
    import sys

    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["prepare", "score"], nargs="?", default="score")
    cli.add_argument("--panel", action="store_true")
    args = cli.parse_args()
    if args.panel:
        FOLDER = Path("data/panel/EHLE")
        OUT = Path("runs/panel")
    if args.step == "prepare":
        prepare(args.panel)
    else:
        for method in ("previous", "fusion"):
            score(method, args.panel)
