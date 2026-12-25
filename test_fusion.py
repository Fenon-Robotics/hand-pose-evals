import unittest
import numpy as np
import fah_hand
from fusion import regularize, predict, support, combine, external, camera_scale
from model import camera
from train_fusion import simplex, clip_loss
from tracks import project


class FusionTest(unittest.TestCase):
    def setUp(self):
        ids = np.arange(7, dtype=int)
        xyz = np.zeros((7, 2, 21, 3))
        xyz[..., 0] = np.arange(21) * 0.005
        xyz[:, 1, :, 0] -= 0.2
        xyz[..., 2] = 0.6
        self.x = xyz
        self.v = np.ones((7, 2), bool)
        self.k = np.array([[400, 0, 480], [0, 400, 300], [0, 0, 1.0]])
        self.p = dict(
            xyz=xyz,
            score=np.ones_like(self.v, float),
            valid=self.v,
            frame_ids=ids,
            recovered=np.zeros_like(self.v),
            K=self.k,
            size=(960, 600),
            fps=30.0,
            video_sha256="a",
        )
        self.weights = dict(
            gains=np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]]),
            centers=camera(self.k, self.p["size"])[None],
        )

    def test_fah_mapping(self):
        p = dict(
            is_right=True,
            score=0.4,
            joints3d=self.x[0, 1],
            joints2d=project(self.x[0, 1], self.k),
        )
        results = [
            [p, dict(p, score=0.8, joints3d=self.x[0, 1] * 1.1)] for _ in range(7)
        ]
        q = fah_hand.convert(results, dict(frame_ids=self.p["frame_ids"]))
        np.testing.assert_allclose(q["xyz"][:, 1], self.x[:, 1] * 1.1)
        self.assertFalse(q["valid"][:, 0].any())
        self.assertTrue(q["valid"][:, 1].all())
        with self.assertRaises(FloatingPointError):
            fah_hand.convert([[dict(p, score=np.nan)]], dict(frame_ids=[1]))

    def test_ray_and_depth_separation(self):
        c = dict(self.p, xyz=self.x * 1.1)
        out = predict(self.p, self.p, c, self.weights)
        np.testing.assert_allclose(out["xyz"][..., 2], 0.66)
        before = self.x[:, :, 2:].mean(2)
        after = out["xyz"][:, :, 2:].mean(2)
        np.testing.assert_allclose(project(before, self.k), project(after, self.k))
        np.testing.assert_allclose(
            out["xyz"] - after[:, :, None], self.x - before[:, :, None], atol=1e-12
        )
        self.assertTrue(out["fused"].all())

    def test_mismatch_and_disagreement(self):
        p = self.p
        with self.assertRaises(ValueError):
            predict(p, p, dict(p, video_sha256="b"), self.weights)
        with self.assertRaises(ValueError):
            predict(p, dict(p, K=self.k * 2), p, self.weights)
        other = dict(p, xyz=self.x[:, ::-1])
        self.assertFalse(support(p, other).any())
        np.testing.assert_allclose(
            predict(p, other, other, self.weights)["xyz"], self.x, atol=1e-12
        )

    def test_missing_and_recovery(self):
        p = self.p
        c = dict(p, valid=self.v.copy(), xyz=self.x.copy())
        c["valid"][3, 0] = False
        c["xyz"][3, 0] = 0
        q = predict(p, p, c, self.weights)
        np.testing.assert_allclose(q["xyz"], self.x, atol=1e-12)
        x, valid, score, filled = external(p, p, c)
        self.assertTrue(filled[3, 0])
        self.assertTrue(valid.all())
        self.assertFalse(c["valid"][3, 0])
        self.assertLess(score[3, 0], p["score"][3, 0])
        x, valid, _, filled = external(p, dict(p, score=np.zeros_like(p["score"])), c)
        self.assertFalse(filled.any())
        self.assertFalse(valid[3, 0])

    def test_filter(self):
        ids = np.array([500, 502, 503, 504, 505, 506, 508])
        x = self.x + (ids - 500)[:, None, None, None] * 0.003
        np.testing.assert_allclose(regularize(x, self.v, ids, 30), x, atol=1e-12)
        y = x.copy()
        y[3, :, :, 1] += 0.003
        self.assertLess(
            np.linalg.norm(regularize(y, self.v, ids, 30) - x), np.linalg.norm(y - x)
        )
        mask = self.v.copy()
        mask[3] = False
        y[3:] += 1
        np.testing.assert_allclose(regularize(y, mask, ids, 30), y, atol=1e-12)

    def test_fit_on_known_depth(self):
        ref = dict(self.p, gt=self.x * 1.1, mask=self.v)
        grid = simplex()
        loss = clip_loss([self.p, self.p, dict(self.p, xyz=ref["gt"])], ref, grid)
        np.testing.assert_array_equal(grid[loss[0].argmin()], [0, 0, 1])
        self.assertAlmostEqual(loss[0].min(), 0)
        self.assertTrue((grid >= 0).all())
        np.testing.assert_allclose(grid.sum(1), 1)

    def test_camera_scale(self):
        cal = dict(
            center=camera(self.k, (960, 600)), radius=np.ones(2) * 0.05, factor=1.2
        )
        self.assertEqual(camera_scale(self.k, (960, 600), cal), 1.2)
        self.assertEqual(camera_scale(self.k, (480, 300), cal), 1)
        k = self.k.copy()
        k[:2] *= 3
        p = dict(self.p, K=k)
        out = predict(p, p, p, self.weights, dict(cal, center=camera(k, p["size"])))
        self.assertTrue(out["narrow"])
        np.testing.assert_allclose(out["xyz"], self.x * 1.2, atol=1e-12)
        np.testing.assert_allclose(out["xy"], project(self.x, k))

    def test_identical_hand_comparison(self):
        from evaluate_fusion import common_errors
        from score import measure

        truth = dict(self.p, gt=self.x, mask=self.v)
        old = dict(self.p, valid=self.v.copy())
        old["valid"][0, 0] = False
        new = dict(self.p, xyz=self.x.copy())
        new["xyz"][1, 0, :, 0] += 0.3  # Same side, wrong wrist
        new["xyz"][2:, :, :, 0] += 0.01
        poses = dict(previous=old, fusion=new)
        masks = {}
        for label, pose in poses.items():
            masks[label] = np.empty_like(self.v)
            stats, _ = measure(pose, truth, match_out=masks[label])
            self.assertEqual(stats["matched"], 13)
        row = common_errors(poses, masks, self.x)["previous"]
        self.assertEqual(row["hands"], 12)
        self.assertAlmostEqual(row["previous"], 0)
        self.assertAlmostEqual(row["fusion"], 10 * 19 * 10)
        masks["fusion"][:] = False
        self.assertEqual(common_errors(poses, masks, self.x)["previous"]["hands"], 0)

    def test_post_event_latency(self):
        from ehle_recovery import latency

        rows = [(i, "L", i != 4, "R" if i == 3 else "L", "L") for i in range(8)]
        ids = [2 * i for i in range(8)]
        self.assertEqual(latency(rows, (0, 2), ids, 40)["delay_ms"], 100)
        self.assertIsNone(latency(rows[:-1], (0, 2), ids, 40)["delay_ms"])
        self.assertIsNone(latency(rows, (0, 5), ids, 40))

    def test_slice_manifest(self):
        from pathlib import Path
        from evaluate_fusion import memberships

        names = [Path("test/EgoDex/a.npz"), Path("test/EHLE/b.npz")]
        case = "EgoDex/a.npz"
        groups = memberships(names, {"one": [case], "two": [case]})
        self.assertEqual(groups[names[0]], ["EgoDex", "slice/one", "slice/two"])
        self.assertEqual(groups[names[1]], ["EHLE"])
        for paths in ([], [case, case], ["EgoDex/missing.npz"], [case, "EHLE/b.npz"]):
            with self.assertRaises(ValueError):
                memberships(names, {"bad": paths})
