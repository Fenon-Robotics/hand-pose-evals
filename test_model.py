import tempfile
import unittest
from pathlib import Path

import numpy as np

import inputs
from model import basis, camera, examples, fit, refine
from score import ap, measure, procrustes, summary
from tracks import project, recover


class PoseTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[800, 0, 500], [0, 800, 300], [0, 0, 1.0]])
        self.ids = np.arange(10)
        rng = np.random.default_rng(83)
        self.x = np.tile(
            rng.uniform(-0.06, 0.06, (1, 2, 21, 3)) + [0, 0, 0.6], (10, 1, 1, 1)
        )
        self.v = np.ones((10, 2), bool)
        meta = {
            "K": self.k,
            "size": [1000, 600],
            "fps": 30.0,
            "frame_ids": self.ids,
            "video_sha256": "example",
        }
        self.pred = dict(
            xyz=self.x.copy(), valid=self.v.copy(), score=np.ones((10, 2)), **meta
        )
        self.ref = dict(gt=self.x, mask=self.v, **meta)

    def result(self):
        return summary([measure(self.pred, self.ref)])

    def test_metric(self):
        self.pred["xyz"][:, :, :, 2] += 0.025
        self.pred["xyz"][:, :, 1, 1] += 1
        r = self.result()
        self.assertAlmostEqual(r["mpjpe_mm"], 25.0)
        self.assertAlmostEqual(r["pa_mpjpe_mm"], 0.0)
        self.assertEqual(r["pck20"], 0)
        self.assertAlmostEqual(r["jitter_mm_frame2"], 0.0)

    def test_misses(self):
        self.pred["valid"][:5] = False
        for key in ("recall", "pck20", "pck2d"):
            self.assertEqual(self.result()[key], 0.5)
        self.pred["valid"][:] = False
        self.assertIsNone(self.result()["mpjpe_mm"])
        self.assertEqual(self.result()["pck20"], 0)

    def test_2d(self):
        self.ref.update(gt=project(self.x, self.k), mask=np.ones((10, 2, 21), bool))
        self.assertEqual(self.result()["pck2d"], 1.0)
        self.assertNotIn("mpjpe_mm", self.result())

    def test_wrong_side(self):
        self.ref["gt"][:, 0, :, 0] -= 0.3
        self.pred["xyz"] = self.x[:, ::-1].copy()
        self.assertEqual(self.result()["recall"], 0.0)

    def test_ap(self):
        self.assertEqual(self.result()["box_ap50"], 1.0)
        self.assertEqual(ap([(0.9, 0), (0.5, 1)], 1), 0.5)
        self.assertEqual(ap([(0.9, 1), (0.5, 0)], 1), 1.0)

    def test_reflection(self):
        z = self.x[:, 0]
        self.assertGreater(procrustes(z * [-1, 1, 1], z).mean(), 0.001)
        self.assertLess(procrustes(z * 2 + 1, z).mean(), 1e-8)

    def test_gap(self):
        self.v[3:5, 0] = False
        self.v[0, 1] = False
        x = self.x.copy()
        x[~self.v] = 0
        y, v, score, f = recover(x, self.v, self.v, self.ids, 30, self.k)
        self.assertTrue(v[3:5, 0].all())
        self.assertFalse(v[0, 1])
        self.assertEqual(f.sum(), 2)
        np.testing.assert_allclose(y[v], self.x[v])
        self.assertLess(score[3, 0], score[2, 0])
        x[5:, 0, :, 0] += 0.5
        self.assertFalse(recover(x, self.v, self.v, self.ids, 30, self.k)[1][3, 0])
        self.assertFalse(recover(self.x, self.v, self.v, self.ids, 5, self.k)[1][3, 0])

    def test_jump(self):
        x = self.x.copy()
        x[5:7, 1, :, 0] += 0.5
        y, _v, _, f = recover(x, self.v, self.v, self.ids, 30, self.k)
        self.assertEqual(f.sum(), 2)
        np.testing.assert_allclose(self.x, y)

    def test_fit(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "clip.npz"
            self.pred["xyz"][..., 2] += 0.07
            np.savez(f, **self.pred)
            np.savez(f.with_suffix(".ref.npz"), **self.ref)
            w = fit([examples(f)])
            q = refine(self.pred, w)
            self.assertLess(summary([measure(q, self.ref)])["mpjpe_mm"], 20.0)
            self.assertLess(basis(camera(self.k, [200, 200]), w["centers"])[0], 1e-8)

    def test_metric_translation(self):
        from fallback import place

        x = self.x[0, 0]
        translation = x.mean(0)
        pred, err = place(x - translation, project(x, self.k), self.k)
        np.testing.assert_allclose(pred, x, atol=1e-9)
        self.assertLess(err, 1e-8)

    def test_pairs(self):
        import json

        from score import evaluate

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            d = path / "test/HOT3D"
            d.mkdir(parents=True)
            np.savez(d / "x.npz", **self.pred)
            np.savez(d / "x.ref.npz", **self.ref)
            w = fit([examples(d / "x.npz")])
            w["manifest"] = json.dumps({})
            e = path / "pair/HOT3D"
            e.mkdir(parents=True)
            with self.assertRaises(ValueError):
                evaluate(path, w, path / "missing", e.parent)
            np.savez(e / "x.npz", **dict(self.pred, video_sha256="wrong"))
            with self.assertRaises(ValueError):
                evaluate(path, w, path / "mismatch", e.parent)
            np.savez(e / "x.npz", **self.pred)
            report = evaluate(path, w, path / "ok", e.parent)
            self.assertEqual(report["sets"]["HOT3D"]["hart21"]["recall"], 1)
            w["manifest"] = json.dumps({"train": {"sha256": "example"}})
            with self.assertRaises(ValueError):
                evaluate(path, w, path / "leak", e.parent)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            inputs.validate(self.k, [100, 100], self.ids[::-1], 30)
        self.pred["frame_ids"] = self.ids + 1
        with self.assertRaises(ValueError):
            self.result()
        self.pred["frame_ids"] = self.ids
        self.pred["xyz"][0] = np.nan
        with self.assertRaises(ValueError):
            self.result()


if __name__ == "__main__":
    unittest.main()
