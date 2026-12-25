"""Two extra EgoDex probes, kept out of the original pooled measurements.

Run in the configured environment from the project root. Select the first
lexicographic test video per task and its central 41 frames before inference.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import egodex
import inputs
from score import measure, summary

ROOT = Path("runs/egodex_slices")
TASKS = ("fold_stack_unstack_unfold_cloths", "play_piano")
URL = "https://ml-site.cdn-apple.com/datasets/egodex/test.zip"


def prepare(archive, task):
    path = ROOT / task
    path.mkdir(exist_ok=True, parents=True)
    name = min(
        v[:-4]
        for v in archive.namelist()
        if v.endswith(".mp4") and v.split("/")[-2] == task
    )
    for ext in [".hdf5", ".mp4"]:
        target = path / ("original" + ext)
        if not target.exists():
            target.write_bytes(archive.read(name + ext))
    g, k = egodex.load(path / "original.hdf5")
    cap = cv2.VideoCapture(str(path / "original.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert abs(fps - 30) < 0.1 and len(g) == int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, (len(g) - 41) // 2)
    ids = np.arange(start, start + min(41, len(g)))
    video = cv2.VideoWriter(
        str(path / "window.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080)
    )
    assert video.isOpened()
    for i in range(ids[-1] + 1):
        ok, im = cap.read()
        assert ok and im.shape[:2] == (1080, 1920)
        if i >= start:
            video.write(im)
    cap.release()
    video.release()
    camera = dict(size=[1920, 1080], frame_ids=ids, fps=30.0, K=k)
    np.savez(path / "camera.npz", **camera)
    np.savez(
        path / "reference.npz",
        **camera,
        gt=g[ids][:, :, inputs.ORDER],
        mask=egodex.in_view(g, k, 1920, 1080)[ids]
    )
    return name


def run():
    cv2.setNumThreads(1)
    with RemoteZip(URL, timeout=90) as archive:
        names = {task: prepare(archive, task) for task in TASKS}
    print(names, flush=True)
    results = {}
    for task, name in names.items():
        path = ROOT / task
        pred = path / "prediction.npz"
        if not pred.exists():
            subprocess.run(
                ["./fenhands.sh", path / "window.mp4", path / "camera.npz", pred],
                check=True,
            )
        with np.load(pred) as p, np.load(path / "reference.npz") as r:
            result = summary([measure(dict(p), dict(r))])
            results[task] = dict(
                source=name,
                start=int(p["frame_ids"][0]),
                frames=result["frames"],
                matches=result["matched"],
                references=result["references"],
                pa_mpjpe_mm=result["pa_mpjpe_mm"],
            )
            print(results[task], flush=True)
    Path("tools/egodex_slices.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
