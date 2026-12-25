"""Check an independent label-free inference against the cached pilot output."""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    directory = Path("runs/comparison")
    scores = json.loads((directory / "summary.json").read_text())
    if (
        scores["checkpoint_sha256"]
        != hashlib.sha256(Path("residual.npz").read_bytes()).hexdigest()
    ):
        raise ValueError("stale scores")
    inter = "InterHand2.6M"
    name = "ROM01_No_Interaction_2_Hand_400263"
    with (
        np.load("runs/example.npz") as live,
        np.load(directory / inter / (name + ".npz")) as cache,
    ):
        for field in [
            "frame_ids",
            "K",
            "fps",
            "size",
            "video_sha256",
            "valid",
            "recovered",
        ]:
            np.testing.assert_array_equal(live[field], cache[field])
        np.testing.assert_allclose(live["xyz"], cache["xyz"], rtol=0.0, atol=0.001)
        print(
            "Max difference between CLI and batch output in mm",
            float(np.max(np.abs(live["xyz"] - cache["xyz"]))) * 1000,
        )
    for name, entry in scores["sets"].items():
        if "clips" not in entry:
            continue
        if entry["baseline"]["references"] != entry["candidate"]["references"]:
            raise ValueError(name)
        clips = list(entry["clips"].values())
        delta = [
            c["candidate"]["mpjpe_mm"] - c["baseline"]["mpjpe_mm"]
            for c in clips
            if all(c[k]["matched"] for k in ["baseline", "candidate"])
        ]
        print(
            name,
            len(clips),
            "clips,",
            len(delta),
            "with matches in both,",
            sum(d < 0 for d in delta),
            "lower MPJPE",
        )
    for variant in ("baseline", "candidate"):
        group = json.loads(Path(f"runs/{variant}_ehle.json").read_text())["views"][
            "left"
        ]["groups"]["all"]
        if group["clips"] != 3600 or group["frames_missing"] or group["clips_missing"]:
            raise ValueError("Incomplete EHLE coverage")
    print("Coverage checks passed")


if __name__ == "__main__":
    main()
