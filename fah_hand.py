"""FAH-H video adapter. The right-hand MANO model stays on the host."""

import numpy as np


def build():
    import fah
    from bench import convert_mano

    # Decode legacy MANO arrays on demand without writing a converted pickle.
    def as_array(self, dtype=None, copy=None):
        result = np.asarray(convert_mano.to_numpy(self), dtype=dtype)
        return result.copy() if copy else result

    convert_mano._ChumpyStub.__array__ = as_array
    convert_mano._install_chumpy_stub()
    import sys

    def legacy_class(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return convert_mano._ChumpyStub

    for name, module in list(sys.modules.items()):
        if name == "chumpy" or name.startswith("chumpy."):
            module.__getattr__ = legacy_class
    from bench import common
    import smplx, pickle
    from smplx.utils import Struct
    from pathlib import Path

    class RightTemplate(common.ManoLayer):
        # FAH uses only the right template and mirrors the fitted geometry.
        def __init__(self, model_dir):
            path = Path(model_dir) / "MANO_RIGHT.pkl"
            with path.open("rb") as f:
                data = pickle.load(f, encoding="latin1")
            obj = Struct(**{k: convert_mano.to_numpy(v) for k, v in data.items()})
            right = smplx.MANO(str(path), data_struct=obj, use_pca=False, is_rhand=True)
            self.layers = {True: right}
            self.faces = {True: right.faces.astype(np.int64)}

    common.ManoLayer = RightTemplate
    return fah.load(
        "fah-h", mode="video", device="cuda", dtype="float16", cuda_graph=False
    )


def run_clip(model, frames, meta):
    ids = meta["frame_ids"]
    model.method.fps = float(meta["fps"]) / float(np.median(np.diff(ids)))
    model.reset()
    results = []
    for image in frames:
        hands = model(image, meta["K"])
        results.append(
            [
                {k: hand[k] for k in ("joints3d", "joints2d", "is_right", "score")}
                for hand in hands
            ]
        )
    return results


def convert(results, meta):
    n = len(meta["frame_ids"])
    if len(results) != n:
        raise ValueError("incomplete FAH timeline")
    xyz = np.zeros((n, 2, 21, 3), np.float32)
    image = np.zeros((n, 2, 21, 2), np.float32)
    score = np.zeros((n, 2), np.float32)
    valid = np.zeros((n, 2), bool)
    for i, hands in enumerate(results):
        for h in hands:
            side = int(bool(h["is_right"]))
            conf = float(h["score"])
            points = np.asarray(h["joints3d"])
            xy = np.asarray(h["joints2d"])
            if points.shape != (21, 3) or xy.shape != (21, 2):
                raise ValueError("FAH keypoint layout")
            if not (
                np.isfinite(points).all()
                and np.isfinite(xy).all()
                and np.isfinite(conf)
            ):
                raise FloatingPointError("nonfinite FAH outputs")
            if (points[:, 2] <= 0).any() or (valid[i, side] and score[i, side] >= conf):
                continue
            xyz[i, side] = points
            image[i, side] = xy
            score[i, side] = conf
            valid[i, side] = True
    return dict(**meta, xyz=xyz, head_xy=image, score=score, valid=valid)


if __name__ == "__main__":
    import argparse, sys, cv2
    from pathlib import Path
    from nv_pilot import pilot
    from nv_hand import decode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"])
    parser.add_argument("--source", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/fah_pilot"))
    parser.add_argument("--seconds", type=int, default=245)
    parser.add_argument("clip", nargs="*", type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    if a.split:
        if a.clip:
            parser.error("supply a split or a video, camera and output")
        raise SystemExit(
            pilot(
                a.source,
                a.out,
                a.split,
                a.seconds,
                videos=a.videos,
                backend=sys.modules[__name__],
            )
        )
    if len(a.clip) != 3:
        parser.error("need video.mp4 camera.npz output.npz")
    video, info, out = a.clip
    if out.exists():
        raise FileExistsError(out)
    with np.load(info) as cam:
        frames, meta, digest = decode(video, cam)
    result = convert(run_clip(build(), frames, meta), meta)
    with out.open("xb") as stream:
        np.savez_compressed(stream, **result, video_sha256=digest)
