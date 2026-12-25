"""Compare independent GPU CLI predictions against cached test windows."""

from pathlib import Path
import numpy as np
from blend import check_pair, mix


def verify(label, expected, path):
    with np.load(path) as actual:
        check_pair(expected, actual)
        for key in ("valid", "recovered", "fused"):
            if key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        error = 1000 * np.max(np.abs(actual["xyz"] - expected["xyz"]))
        np.testing.assert_allclose(actual["xyz"], expected["xyz"], rtol=0, atol=0.001)
        print(
            label,
            "max coordinate difference (mm)",
            error,
            "valid hands",
            actual["valid"].sum(),
            "fused",
            actual.get("fused", np.array(0)).sum(),
        )


if __name__ == "__main__":
    path = "InterHand2.6M/ROM01_No_Interaction_2_Hand_400263.npz"
    with np.load(Path("runs/nv_comparison") / path) as expected:
        verify("EgoHand", expected, "runs/nv_example.npz")
    path = "EgoDex/assemble_disassemble_furniture_bench_lamp__20.npz"
    with np.load(Path("runs/nv_comparison") / path) as b, np.load(
        Path("runs/comparison") / path
    ) as a, np.load("blend.npz") as params:
        verify("combined", mix(a, b, params), "runs/combo_example.npz")
