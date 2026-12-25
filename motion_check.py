"""Fixed extra stress windows. Only the sampler sees reference motion."""

from pathlib import Path
import json, random
import cv2
from remotezip import RemoteZip
import numpy as np
from fetch import get
import fresh, inputs

BASE = Path("data/motion")
URL = "https://huggingface.co/datasets/WANG-XIXI/EgoHandBench/resolve/main/datasets/hot3d/"


def fetch():
    pool = json.loads(Path("data/hot_split.json").read_text())["test"]
    old = {
        p.name.removesuffix(".ref.npz")
        for root in [Path("runs/pilot"), Path("runs/fresh/pilot")]
        for p in root.glob("*/*/*.ref.npz")
    }
    tasks = {s.split("__")[0] for s in old}
    candidates = {}
    for stem in sorted(set(pool) - old):
        candidates[stem.split("_seg_")[0]] = stem
    rng = random.Random(9564)
    for stem in rng.sample(list(candidates.values()), 3):
        for sub, ext in [
            ("cameras_json", "json"),
            ("mano", "npz"),
            ("mp4/rgb_480p", "mp4"),
        ]:
            rel = f"{sub}/{stem}.{ext}"
            get(BASE / "source" / rel, URL + rel)
        print(stem, flush=True)
    with RemoteZip(
        "https://ml-site.cdn-apple.com/datasets/egodex/test.zip", timeout=100
    ) as data:
        choices = {}
        for name in sorted(data.namelist()):
            if name.endswith(".mp4") and name.split("/")[-2] not in tasks:
                choices.setdefault(name.split("/")[-2], []).append(name[:-4])
        for key in rng.sample(sorted(choices), 4):
            src = rng.choice(choices[key])
            stem = "__".join(src.split("/")[-2:])
            for ext in (".hdf5", ".mp4"):
                target = BASE / "source" / (stem + ext)
                if not target.exists():
                    target.write_bytes(data.read(src + ext))
            print(stem, flush=True)


def prepare():
    import egodex

    fresh.ROOT = BASE
    fresh.prepare_hot()
    dest = BASE / "EgoDex"
    dest.mkdir(exist_ok=True, parents=True)
    for file in sorted((BASE / "source").glob("*.hdf5")):
        g, k = egodex.load(file)
        mask = egodex.in_view(g, k, 1920, 1080)
        delta = np.linalg.norm(np.diff(g[:, :, 0], axis=0), axis=-1)
        speed = np.where(mask[:-1] & mask[1:], np.clip(delta, 0, 0.10), 0).sum(1)
        n = min(41, len(g))
        begin = int(np.argmax(np.convolve(speed, np.ones(n - 1), mode="valid")))
        ids = np.arange(begin, begin + n)
        cap = cv2.VideoCapture(str(file.with_suffix(".mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
        path = dest / (file.stem + ".mp4")
        out = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080)
        )
        if not out.isOpened():
            raise IOError(path)
        for i in ids:
            ok, im = cap.read()
            if not ok or im.shape[:2] != (1080, 1920):
                raise IOError(file)
            out.write(im)
        cap.release()
        out.release()
        np.savez_compressed(
            path.with_suffix(".npz"),
            K=k,
            size=[1920, 1080],
            fps=30.0,
            frame_ids=ids,
            xyz=g[ids][:, :, inputs.ORDER],
            mask=mask[ids],
        )
        print(file.stem, begin, n, flush=True)


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        fetch()
