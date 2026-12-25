"""Render a camera-plane replay using only the v3 model's 2D hand predictions."""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def render(source, dest, start=40):
    with np.load(source) as result:
        xy = result["xy"].copy()
        valid = result["valid"].copy()
        fps = float(result["fps"])
        ids = result["frame_ids"]
    if not np.all(np.diff(ids) == 1):
        raise ValueError("Replay requires consecutive source frames")
    width, height = 880, 520
    colors = [(255, 201, 121), (48, 119, 255)]  # BGR: ice blue and orange
    sample = xy[valid].reshape(-1, 2)
    low, high = np.percentile(sample, [0, 100], axis=0)
    scale = min(
        (width - 96) / max(1, high[0] - low[0]),
        (height - 70) / max(1, high[1] - low[1]),
    )
    pos = np.rint((xy - (high + low) / 2) * scale + [width / 2, height / 2]).astype(int)
    template = np.zeros((height, width, 3), np.uint8)
    template[:] = (32, 34, 32)
    for a in range(0, width, 44):
        cv2.line(template, (a, 0), (a, height), (42, 45, 42))
    for b in range(0, height, 44):
        cv2.line(template, (0, b), (width, b), (42, 45, 42))
    for a in range(0, width, 88):
        for b in range(0, height, 88):
            cv2.drawMarker(template, (a, b), (61, 65, 61), cv2.MARKER_CROSS, 5, 1)
    dest.mkdir(exist_ok=True, parents=True)
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest / "crossing.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as enc:
        for frame in range(len(xy)):
            im = template.copy()
            for side, color in enumerate(colors):
                if not valid[frame, side]:
                    continue
                joints = pos[frame, side]
                # A short wrist trail makes relative motion visible in still frames.
                for n in range(max(1, frame - 16), frame + 1):
                    if valid[n - 1 : n + 1, side].all():
                        fade = (17 - (frame - n)) / 34
                        tint = tuple(int(33 + (c - 33) * fade) for c in color)
                        cv2.line(
                            im,
                            pos[n - 1, side, 0],
                            pos[n, side, 0],
                            tint,
                            2,
                            cv2.LINE_AA,
                        )
                palm = joints[[0, 5, 9, 13, 17]]
                layer = im.copy()
                cv2.fillConvexPoly(layer, cv2.convexHull(palm), color, cv2.LINE_AA)
                im = cv2.addWeighted(layer, 0.16, im, 0.84, 0)
                cv2.polylines(im, [palm], True, color, 2, cv2.LINE_AA)
                for j in range(1, 21):
                    cv2.line(
                        im,
                        joints[0 if (j - 1) % 4 == 0 else j - 1],
                        joints[j],
                        color,
                        3,
                        cv2.LINE_AA,
                    )
                for j, pt in enumerate(joints):
                    cv2.circle(im, pt, 5 if j % 4 == 0 else 3, color, -1, cv2.LINE_AA)
                    if j % 4 == 0:
                        cv2.circle(im, pt, 2, (34, 36, 34), -1, cv2.LINE_AA)
            if frame == start:
                cv2.imwrite(
                    str(dest / "crossing.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92]
                )
            enc.stdin.write(im.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    render(args.source, args.dest)
