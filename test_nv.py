import unittest
from unittest.mock import patch
import hashlib

import numpy as np

from blend import mix
from model import camera, calibrated_fit
from nv_hand import convert, decode


class NVIDIAAdapter(unittest.TestCase):
    def setUp(self):
        self.meta = dict(
            frame_ids=np.array([7, 9]),
            fps=30.0,
            K=np.diag([600.0, 600.0, 1.0]),
            size=(8, 6),
        )
        self.pose = dict(
            pred_keypoints_3d=np.arange(75).reshape(25, 3) * 0.001,
            transl=np.array([0.02, -0.08, 0.43]),
            pred_kp2d_crop_presence=np.array([0.4, 0.8]),
        )
        self.records = {"left": {}, "right": {"000001": self.pose}}

    def test_empty_training_clip(self):
        rng = np.random.default_rng(4)
        record = (
            np.ones(2),
            rng.random((3, 23)),
            rng.random((3, 64)),
            rng.random((3, 3)),
            rng.random((3, 63)),
        )
        empty = (np.zeros(2), *(x[:0] for x in record[1:]))
        with self.assertRaises(ValueError):
            calibrated_fit([empty, empty])
        expected = calibrated_fit([record, record])
        actual = calibrated_fit([record, empty, record])
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_soma(self):
        p = convert(self.records, self.meta)
        np.testing.assert_array_equal(p["valid"], [[False, False], [False, True]])
        np.testing.assert_array_equal(p["xyz"][~p["valid"]], 0)
        idx = [
            0,
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            9,
            11,
            12,
            13,
            14,
            16,
            17,
            18,
            19,
            21,
            22,
            23,
            24,
        ]
        np.testing.assert_allclose(
            p["xyz"][1, 1], self.pose["pred_keypoints_3d"][idx] + self.pose["transl"]
        )
        self.assertAlmostEqual(p["score"][1, 1], 0.6)

    def test_invalid(self):
        self.pose["transl"][2] = -2
        self.assertFalse(convert(self.records, self.meta)["valid"].any())
        self.pose["transl"][2] = np.nan
        self.assertFalse(convert(self.records, self.meta)["valid"].any())
        self.pose["pred_keypoints_3d"] = np.zeros((21, 3))
        with self.assertRaises(ValueError):
            convert(self.records, self.meta)

    @patch("nv_hand.cv2.VideoCapture")
    def test_decode(self, capture):
        frame = np.arange(144, dtype=np.uint8).reshape(6, 8, 3)
        capture.return_value.read.return_value = (True, frame)
        with self.assertRaises(ValueError):
            decode("mock", self.meta)
        video, meta, digest = decode("mock", dict(self.meta, gt="unused"), prefix=True)
        self.assertEqual(
            digest, hashlib.sha256(frame[:, :, ::-1].tobytes() * 2).hexdigest()
        )
        self.assertNotIn("gt", meta)
        np.testing.assert_array_equal(video[0], frame)

    def test_pairing_and_agreement(self):
        a = convert(self.records, self.meta)
        a.update(video_sha256="first", recovered=np.zeros((2, 2), bool))
        b = dict(a, xyz=a["xyz"].copy())
        params = dict(
            centers=np.array([camera(a["K"], a["size"])]), gains=np.array([[0.5, 0.0]])
        )
        b["xyz"][1, 1, :, 2] += 0.01
        p = mix(a, b, params)
        self.assertTrue(p["fused"][1, 1])
        np.testing.assert_allclose(
            p["xyz"][1, 1, :, 2], a["xyz"][1, 1, :, 2] + 0.005, atol=1e-7
        )
        for field, value in (
            ("video_sha256", "second"),
            ("fps", 24.0),
            ("frame_ids", [7, 8]),
        ):
            with self.assertRaises(ValueError):
                mix(a, dict(b, **{field: value}), params)
        for field in ("recovered", "valid"):
            mask = a[field].copy()
            mask[1, 1] = not mask[1, 1]
            if field == "recovered":
                out = mix(dict(a, recovered=mask), b, params)
            else:
                out = mix(a, dict(b, valid=mask), params)
            self.assertFalse(out["fused"].any())
        b["xyz"][1, 1, :, 0] += 0.45
        np.testing.assert_array_equal(mix(a, b, params)["xyz"], a["xyz"])
