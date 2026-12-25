"""A single policy for all views. The route depends only on calibration."""

import argparse
from pathlib import Path
import numpy as np
from blend import check_pair
from tracking_v2 import from_predictions
from model import refine
from fusion import predict
from depth_guard import guarded
from contact_tracking import track
from studio_pose import predict as refine_external


def load(path):
    with np.load(path) as z:
        return dict(z)


def baseline(a, b, c, d):
    calibrated = dict(
        refine(c, load("fah_residual.npz")), video_sha256=c["video_sha256"]
    )
    v1 = predict(a, b, calibrated, load("fusion.npz"), load("external_scale.npz"))
    v2 = from_predictions(a, b, c, d)
    weights = load("depth_guard.npz")
    weights["gain"][:] = 0.0
    return guarded(v1, v2, weights)


def route(p):
    if not p["narrow"]:
        return "contact"
    return "views" if float(p["metric_scale"]) != 1 else "standard"


def enhance(p, b, c, more):
    check_pair(p, b)
    check_pair(p, c)
    mode = route(p)
    if mode == "views":
        result = refine_external(p, c, more, load("studio_pose.npz"))
    elif mode == "contact":
        result = track(p, more, [b, c])
    else:
        result = dict(p)
    for field in ("xyz", "xy", "box", "surface_box", "score"):
        if not np.isfinite(result[field]).all():
            raise ValueError(field)
    if (
        np.any(result["xyz"][~result["valid"]])
        or (result["xyz"][result["valid"], :, 2] <= 0).any()
    ):
        raise ValueError("invalid hand coordinates")
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()

    def read(name):
        return load(a.folder / (name + ".npz"))

    if a.output is None:
        p = baseline(
            read("vidi"),
            read("ego"),
            read("fah"),
            read("reverse") if (a.folder / "reverse.npz").exists() else None,
        )
        np.savez_compressed(a.folder / "base.npz", **p)
        print(route(p))
    else:
        p = read("base")
        result = enhance(
            p,
            read("ego"),
            read("fah"),
            read("extra") if route(p) != "standard" else None,
        )
        with a.output.open("xb") as f:
            np.savez_compressed(f, **result)
        print(
            route(p),
            len(p["valid"]),
            "frames",
            result["valid"].sum(),
            "hand predictions",
        )


if __name__ == "__main__":
    main()
