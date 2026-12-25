"""Reverse pass on the calibration fold inputs only, for depth validation."""

from pathlib import Path
import numpy as np
import cv2
from blend import check_pair, files
from nv_hand import decode
from nv_pilot import video_path
from reverse_pass import reverse
from vidihand_v2.inference import load_model

if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path("runs/pilot")
    model = None
    for rel in sorted(files(root, "train"), key=lambda f: f.parent.name != "HOT3D"):
        dest = Path("runs/reverse") / rel
        with np.load(root / rel) as ref:
            if dest.exists():
                with np.load(dest) as p:
                    check_pair(ref, p)
                continue
            video = video_path("train", rel.parent.name, rel.stem)
            frames, meta, digest = decode(video, ref, prefix=True)
            if digest != str(ref["video_sha256"]):
                raise ValueError(video)
        if model is None:
            model = load_model()
        rgb = np.asarray(frames)[:, :, :, ::-1]
        del frames
        pred = reverse(model, rgb, meta)
        del rgb
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **pred, video_sha256=digest)
        tmp.replace(dest)
        print(rel, len(meta["frame_ids"]), flush=True)
