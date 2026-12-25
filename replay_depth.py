"""Reproduce both depth variants. Compare archived predictions without replacing them."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from guarded_eval import evaluate
from verify_fusion import close_dict
from nv_verify import verify


def replay(dest, forward):
    src = Path("runs/v2")
    if not dest.exists():
        evaluate(src, dest, forward)
        return
    with TemporaryDirectory() as tmp:
        test = Path(tmp) / "rerun"
        evaluate(src, test, forward)
        close_dict(
            json.loads((test / "summary.json").read_text()),
            json.loads((dest / "summary.json").read_text()),
        )
        paths = list(test.glob("*/*/*.npz"))
        if len(paths) != 70:
            raise ValueError("wrong number of depth predictions")
        for path in paths:
            with np.load(path) as fresh, np.load(
                dest / path.relative_to(test)
            ) as saved:
                for k in ("valid", "box", "xyz", "xy", "score", "depth_multiplier"):
                    np.testing.assert_array_equal(fresh[k], saved[k])
        print("Verified", dest, len(paths))


if __name__ == "__main__":
    for name in ("guarded", "forward_depth"):
        dest = Path("runs") / name
        replay(dest, name == "forward_depth")
        example = Path("runs") / (name + "_example.npz")
        if example.exists():
            with np.load(
                dest / "pilot/EgoDex/assemble_disassemble_furniture_bench_lamp__20.npz"
            ) as expected:
                verify(name, expected, example)
