"""Independent challenge for the frozen fusion on new public test recordings."""

from pathlib import Path
from remotezip import RemoteZip
import json
import random
import numpy as np
from fetch import get
import inputs

ROOT = Path("data/fresh")


def fetch():
    import egodex

    target = ROOT / "EgoDex"
    target.mkdir(exist_ok=True, parents=True)
    old = {p.stem.split("__")[0] for p in Path("runs/pilot").glob("*/*/*.ref.npz")}
    rng = random.Random(927)
    with RemoteZip(
        "https://ml-site.cdn-apple.com/datasets/egodex/test.zip", timeout=80
    ) as archive:
        tasks = {}
        for name in sorted(archive.namelist()):
            if name.endswith(".mp4") and name.split("/")[-2] not in old:
                tasks.setdefault(name.split("/")[-2], []).append(name[:-4])
        for task in rng.sample(sorted(tasks), 6):
            source = rng.choice(tasks[task])
            stem = "__".join(source.split("/")[-2:])
            for ext in (".hdf5", ".mp4"):
                f = target / (stem + ext)
                if not f.exists():
                    f.write_bytes(archive.read(source + ext))
            g, k = egodex.load(target / (stem + ".hdf5"))
            np.savez_compressed(
                target / (stem + ".npz"),
                K=k,
                frame_ids=np.arange(len(g)),
                size=(1920, 1080),
                fps=30.0,
                xyz=g[:, :, inputs.ORDER],
                mask=egodex.in_view(g, k, 1920, 1080),
            )
            print(stem, len(g), flush=True)
    pool = json.loads(Path("data/hot_split.json").read_text())["test"]
    old = {
        p.name.split("_seg_")[0] for p in Path("runs/pilot").glob("*/HOT3D/*.ref.npz")
    }
    candidates = sorted({name.split("_seg_")[0] for name in pool} - old)
    for recording in rng.sample(candidates, min(4, len(candidates))):
        stem = next(name for name in pool if name.startswith(recording + "_seg_"))
        for directory, ext in [
            ("cameras_json", "json"),
            ("mano", "npz"),
            ("mp4/rgb_480p", "mp4"),
        ]:
            name = f"{directory}/{stem}.{ext}"
            get(
                ROOT / "source" / name,
                "https://huggingface.co/datasets/WANG-XIXI/EgoHandBench/resolve/main/datasets/hot3d/"
                + name,
            )
        print(stem, flush=True)


def prepare_hot():
    import egodex
    from utils.io import load_camera
    from utils.mano import ManoModel

    model = ManoModel(device="cpu")
    target = ROOT / "HOT3D"
    target.mkdir(exist_ok=True, parents=True)
    for video in sorted((ROOT / "source/mp4/rgb_480p").glob("*.mp4")):
        stem = video.stem
        cam = load_camera(ROOT / "source/cameras_json" / (stem + ".json"))
        with np.load(ROOT / "source/mano" / (stem + ".npz")) as z:
            k = cam["K"][0]
            if not np.allclose(cam["K"], k) or not np.array_equal(
                cam["source_frame_ids"], z["source_frame_ids"]
            ):
                raise ValueError(stem)
            g = model.mano2joint(
                {
                    q: z[q]
                    for q in (
                        "global_orient",
                        "hand_pose",
                        "betas",
                        "cam_trans",
                        "valid",
                    )
                }
            )[:, :, inputs.ORDER].astype(float)
            mask = z["valid"].astype(bool) & egodex.in_view(g, k, *cam["size"])
        np.savez_compressed(
            target / (stem + ".npz"),
            K=k,
            size=cam["size"],
            frame_ids=cam["source_frame_ids"],
            fps=cam["fps"],
            xyz=g,
            mask=mask,
        )
        dest = target / video.name
        if not dest.exists():
            dest.symlink_to(video.resolve())
        print(stem, len(g), flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["hot"]:
        prepare_hot()
    else:
        fetch()
