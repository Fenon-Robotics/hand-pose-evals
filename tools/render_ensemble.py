"""Burn the FenHands XY outputs into matched source clips and paired comparisons."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from prepare_ensemble import check_reference

# Match the reference article order. Its win/tie/fail words are file IDs only.
IDS = [
    "ehle_181720d1",
    "ehle_9689c787",
    "ehle_3f980849",
    "ehle_63eb502a",
    "eh_win_1",
    "eh_win_2",
    "eh_win_3",
    "eh_win_4",
    "eh_tie_1",
    "eh_tie_2",
    "eh_fail_1",
    "eh_fail_2",
    "gen_1",
    "gen_2",
]
GEN = [
    "709f72051f954a398fa86cc0d0e3aada_camera3",
    "53215ab72e6f43ecb332cb798a3dfb0e_camera3_qc_cut_001",
]
CREDITS = {
    "EHLE": "Ropedia, EHLE, CC BY-NC 4.0",
    "EgoHands": "Bambach, Lee, Crandall & Yu, EgoHands, ICCV 2015",
    "Gen-HumanEgo": "GenRobot, Gen-HumanEgo, CC BY-SA 4.0",
}
COLORS = [(255, 187, 34), (14, 116, 255)]
REF = "https://fenon-robotics.github.io/ViDiHand-fenon/videos/"


def identity(root, name):
    if name.startswith("ehle_"):
        return "EHLE", name[5:]
    if name.startswith("gen_"):
        return "Gen-HumanEgo", GEN[int(name[-1]) - 1]
    rows = json.loads((root / "egohands_clips.json").read_text())
    return "EgoHands", next(r["video"] for r in rows if r["file"] == name + ".mp4")


def private_frame(frame, name, i):
    # Display-only masks in 640 x 360 coordinates. Inference uses original pixels.
    rects = {
        "eh_fail_1": [(145, 0, 390, 137)],
        "eh_fail_2": [(0, 0, 640, 53)] if i < 111 else [(135, 0, 425, 248)],
        "eh_tie_1": [(0, 0, 640, 28)],
        "eh_tie_2": [(220, 0, 475, 106)],
        "eh_win_1": [(175, 0, 440, 136)],
        "eh_win_2": [(0, 0, 640, 47)],
        "eh_win_3": [(150, 0, 465, 91)],
        "eh_win_4": [(0, 0, 640, 35)],
    }
    for a, b, c, d in rects.get(name, []):
        area = frame[2 * b : 2 * d, 2 * a : 2 * c]
        tiny = cv2.resize(
            area,
            (max(2, (c - a) // 20), max(2, (d - b) // 20)),
            interpolation=cv2.INTER_AREA,
        )
        area[:] = cv2.resize(tiny, area.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return frame


def overlay(frame, xy, valid):
    # Subpixel AA and a narrow dark outline keep joints visible on a bright table.
    factor = 2 if frame.shape[1] >= 1000 else 1
    for side in range(2):
        if not valid[side]:
            continue
        points = np.rint(np.clip(xy[side], -10000, 10000) * 16).astype(np.int32)
        fingers = [points[[0, *range(j, j + 4)]] for j in range(1, 21, 4)]
        for color, thickness, radius in [((29, 25, 21), 4, 4), (COLORS[side], 2, 3)]:
            cv2.polylines(
                frame, fingers, False, color, thickness * factor, cv2.LINE_AA, 4
            )
            for p in points:
                cv2.circle(frame, p, 16 * radius * factor, color, -1, cv2.LINE_AA, 4)
        for j in (0, 4, 8, 12, 16, 20):
            cv2.circle(
                frame, points[j], 20 * factor, (255, 255, 255), -1, cv2.LINE_AA, 4
            )
    return frame


def encode(dest, shape, fps, credit):
    h, w = shape[:2]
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
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-g",
        str(int(fps)),
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=" + credit + " | Fenon, FenHands pose overlay | " + REF,
        str(dest),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def paired(reference, painted, gen):
    w = reference.shape[1] if gen else (reference.shape[1] - 8) // 2
    h = reference.shape[0]
    panel = np.zeros((h + 32, 2 * w + 8, 3), np.uint8)
    panel[:] = [26, 27, 25]
    panel[32:, :w] = reference[:, :w]
    panel[32:, w + 8 :] = cv2.resize(painted, (w, h), interpolation=cv2.INTER_AREA)
    if not gen:  # already labelled in the original version
        panel[32:63, :w] = [26, 27, 25]
        panel = np.ascontiguousarray(panel[30:])
        panel[:33] = [26, 27, 25]
    for x, text in ((12, "ViDiHand2  /  Reference"), (w + 20, "FenHands  /  Ensemble")):
        cv2.putText(
            panel,
            text,
            (x, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return panel


def check_output(path, n, fps, size):
    cap = cv2.VideoCapture(str(path))
    if (
        cap.get(5) != fps
        or cap.get(7) != n
        or [int(cap.get(3)), int(cap.get(4))] != size
    ):
        raise ValueError(f"Encoded timeline mismatch {path}")
    if not all(cap.grab() for _ in range(n)) or cap.grab():
        raise ValueError(f"Decode error {path}")
    cap.release()


def render(root, dest, name):
    video = root / "inputs" / (name + ".mp4")
    reference = root / "videos" / video.name
    dataset, source = identity(root, name)
    gen = dataset == "Gen-HumanEgo"
    check_reference(video, reference)
    with np.load(root / "outputs" / (name + ".npz")) as result:
        xy, valid = result["xy"], result["valid"]
        fps, ids = float(result["fps"]), result["frame_ids"]
        route = "standard" if result["narrow"] else "contact"
        with np.load(video.with_suffix(".npz")) as camera:
            for k in ("size", "frame_ids", "K", "fps"):
                np.testing.assert_array_equal(camera[k], result[k])
        expected = str(result["video_sha256"])
        n = len(ids)
        if not (
            np.all(np.diff(ids) == 1)
            and xy.shape == (n, 2, 21, 2)
            and np.isfinite(xy).all()
            and valid.shape == (n, 2)
            and valid.dtype == bool
        ):
            raise ValueError(name)
        # Confirm projections for each valid hand directly from its camera-space pose.
        uvw = result["xyz"][valid] @ result["K"].T
        np.testing.assert_allclose(
            xy[valid], uvw[..., :2] / uvw[..., 2:], rtol=1e-5, atol=1e-3
        )
    a, b = cv2.VideoCapture(str(video)), cv2.VideoCapture(str(reference))
    digest = hashlib.sha256()
    files = [dest / video.name, dest / (name + "-pair.mp4")]
    encoders = []
    poster = max(range(n), key=lambda i: (valid[i].sum(), -abs(i - n / 2)))
    try:
        for i in range(n):
            frame, ref = a.read()[1], b.read()[1]
            digest.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            painted = overlay(private_frame(frame, name, i), xy[i], valid[i])
            both = paired(ref, painted, gen)
            if i == 0:
                for path, im in zip(files, [painted, both]):
                    encoders.append(encode(path, im.shape, fps, CREDITS[dataset]))
            for enc, im in zip(encoders, [painted, both]):
                enc.stdin.write(im.tobytes())
            if i == poster:
                if not cv2.imwrite(
                    str(dest / (name + ".jpg")), painted, [cv2.IMWRITE_JPEG_QUALITY, 90]
                ):
                    raise IOError(name)
        if a.read()[0] or b.read()[0] or digest.hexdigest() != expected:
            raise ValueError("Mismatched prediction/video " + name)
    finally:
        for enc in encoders:
            enc.stdin.close()
        for enc in encoders:
            enc.wait()
        a.release()
        b.release()
    if any(enc.returncode for enc in encoders):
        raise RuntimeError(name)
    for path, im in zip(files, [painted, both]):
        check_output(path, n, fps, list(im.shape[1::-1]))
    return dict(
        clip=name,
        dataset=dataset,
        source=source,
        first_frame=int(ids[0]),
        last_frame=int(ids[-1]),
        frames=n,
        fps=int(fps),
        route=route,
        left_predictions=int(valid[:, 0].sum()),
        right_predictions=int(valid[:, 1].sum()),
        frames_without_pose=int((~valid.any(1)).sum()),
        decoded_rgb_sha256=expected,
        reference=REF + video.name,
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        overlay_sha256=hashlib.sha256(files[0].read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--docs", type=Path, default=Path("archive"))
    cli.add_argument("--only", nargs="+", choices=IDS)
    a = cli.parse_args()
    dest = a.docs / "assets" / "ensemble"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for name in a.only or IDS:
        row = render(a.root, dest, name)
        print(name, row["frames"], row["frames_without_pose"], flush=True)
        rows.append(row)
    if not a.only:
        if len(set(r["decoded_rgb_sha256"] for r in rows)) != len(IDS):
            raise ValueError("Duplicate clip")
        with (a.docs / "ensemble.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
