"""Extract the clean camera frames corresponding to Fenon's 14 published clips."""

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np


def pinhole(k):
    return [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]


def window(source, dest, start, count, fps, size):
    cap = cv2.VideoCapture(str(source))
    if not (0 <= start <= cap.get(7) - count and cap.set(1, start)):
        raise ValueError(f"Invalid interval for {source}")
    w, h = size
    # Lossless BGR so the ensemble sees exactly the decoded camera samples.
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "fast",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (h, w):
                raise ValueError(source)
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(dest)
    cap.release()


def gen(root):
    # Original seed-0 selection from the sorted 46-clip EgoHandBench release.
    names = [
        "709f72051f954a398fa86cc0d0e3aada_camera3",
        "53215ab72e6f43ecb332cb798a3dfb0e_camera3_qc_cut_001",
    ]
    for i, name in enumerate(names, 1):
        src = root / "reference" / name
        frames = json.loads(src.with_suffix(".json").read_text())["frames"]
        start = len(frames) // 2 - 120
        selected = frames[start : start + 240]
        k = selected[0]["intrinsics"]
        if any(r["intrinsics"] != k for r in selected):
            raise ValueError("Changing intrinsics")
        ids = np.array([r["source_frame_id"] for r in selected])
        if not np.all(np.diff(ids) == 1):
            raise ValueError("Nonconsecutive frames")
        dest = root / "inputs" / f"gen_{i}"
        window(
            src.with_suffix(".mp4"),
            dest.with_suffix(".mp4"),
            start,
            240,
            30,
            (576, 480),
        )
        np.savez(
            dest.with_suffix(".npz"),
            K=pinhole(k),
            size=[576, 480],
            fps=30.0,
            frame_ids=ids,
        )


def ehle(root, folder):
    for path in sorted((root / "videos").glob("ehle_*.mp4")):
        ident = path.stem[5:]
        src = folder / ident
        info = json.loads((src / "calib.json").read_text())
        if (
            not info["rectified"]
            or info["clip_id"] != ident
            or info["camera_model"] != "pinhole"
        ):
            raise ValueError(ident)
        dest = root / "inputs" / path.name
        shutil.copyfile(src / "left.mp4", dest)
        np.savez(
            dest.with_suffix(".npz"),
            K=pinhole(info["left"]),
            size=info["image_size"],
            fps=info["fps"],
            frame_ids=np.arange(info["n_frames"]),
        )


def egohands(root, archive):
    rows = json.loads((root / "egohands_clips.json").read_text())
    f = 640 / np.tan(np.radians(27))  # Same assumed horizontal FOV as the trial
    with zipfile.ZipFile(archive) as z:
        names = {
            Path(n).stem.upper(): n for n in z.namelist() if n.lower().endswith(".mp4")
        }
        for row in rows:
            name = row["video"]
            src = root / "reference" / (name + ".mp4")
            with z.open(names[name]) as part, src.open("wb") as out:
                shutil.copyfileobj(part, out)
            start = min(row["frame"] - 75, int(cv2.VideoCapture(str(src)).get(7)) - 150)
            dest = root / "inputs" / row["file"]
            window(src, dest, start, 150, 30, (1280, 720))
            np.savez(
                dest.with_suffix(".npz"),
                K=[[f, 0, 640], [0, f, 360], [0, 0, 1.0]],
                size=[1280, 720],
                fps=30.0,
                frame_ids=np.arange(start, start + 150),
            )
            print(name, start, flush=True)


def check_reference(video, reference):
    """Compare every frame to the published left panel, ignoring the title band."""
    a, b = cv2.VideoCapture(str(video)), cv2.VideoCapture(str(reference))
    w, h = int(b.get(3)), int(b.get(4))
    gen_clip = video.stem.startswith("gen_")
    if not gen_clip:
        w = (w - 8) // 2
    if a.get(7) != b.get(7) or a.get(5) != b.get(5) * (1 if gen_clip else 2):
        raise ValueError(f"Different timeline for {video}")
    errors = []
    for _ in range(int(b.get(7))):
        raw = cv2.resize(a.read()[1], (w, h), interpolation=cv2.INTER_AREA)
        original = b.read()[1][:, :w]
        # Face mosaics and overlays change pixels. Reject gross mismatches.
        errors.append(cv2.absdiff(raw[32:], original[32:]).mean())
    a.release()
    b.release()
    if not errors or np.median(errors) > 15 or max(errors) > 30:
        raise ValueError(f"Check reference {video} {np.percentile(errors,[50,100])}")
    return np.round(np.percentile(errors, [50, 100]), 3).tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--ego-zip", type=Path)
    cli.add_argument("--ehle", type=Path)
    cli.add_argument("--gen", action="store_true")
    args = cli.parse_args()
    (args.root / "inputs").mkdir(exist_ok=True)
    if args.ego_zip:
        egohands(args.root, args.ego_zip)
    if args.ehle:
        ehle(args.root, args.ehle)
    if args.gen:
        gen(args.root)
    for p in sorted((args.root / "inputs").glob("*.mp4")):
        print(p.stem, check_reference(p, args.root / "videos" / p.name))
