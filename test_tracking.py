import unittest
import numpy as np
from tracking_v2 import track, consensus, surface_bounds, swap_mask, associate
from reverse_pass import invert, reflect
from rig_refine import apply, features, fit
from tracks import project


class BidirectionalTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[400.0, 0, 362.3], [0, 405.0, 280.7], [0, 0, 1.0]])
        x = np.zeros((9, 2, 21, 3))
        x[..., 2] = 0.6
        x[..., 0] = np.arange(21) * 0.003
        x[:, 1, :, 0] += 0.23
        x[..., 1] = np.arange(21) * 0.007
        x[:, :, 9, 1] = 0.087
        v = np.ones((9, 2), bool)
        self.p = dict(
            xyz=x,
            valid=v,
            K=self.k,
            score=np.ones(v.shape),
            recovered=~v,
            frame_ids=np.arange(9),
            fps=30.0,
            video_sha256="a",
            size=(960, 600),
            head_xy=project(x, self.k),
        )

    def test_reflection_off_axis(self):
        p = self.p
        mirrored = invert(p["xyz"], p["valid"], p["score"])
        xy = project(mirrored["xyz"], reflect(self.k, 960))
        self.assertTrue(np.allclose(xy[..., 0], 959 - p["head_xy"][::-1, ::-1, :, 0]))
        back = invert(**mirrored)
        for k in back:
            np.testing.assert_array_equal(p[k], back[k])

    def test_repair_two_frame_switch(self):
        p = self.p
        x = p["xyz"].copy()
        x[3:5] = x[3:5, ::-1]
        switched = dict(p, xyz=x)
        fixed, mask = associate(switched, p)
        np.testing.assert_array_equal(np.flatnonzero(mask), [3, 4])
        np.testing.assert_allclose(fixed["xyz"], p["xyz"])
        np.testing.assert_array_equal(switched["xyz"], x)

    def test_genuine_crossing(self):
        p = self.p
        x = p["xyz"].copy()
        x[:, 0, :, 0] += np.linspace(0, 0.23, 9)[:, None]
        x[:, 1, :, 0] -= np.linspace(0, 0.23, 9)[:, None]
        x[:, 1, :, 2] += 0.065
        q = dict(p, xyz=x)
        self.assertFalse(swap_mask(q, q).any())

    def test_boundaries_break_paths(self):
        p = self.p
        x = p["xyz"].copy()
        x[3:6] = x[3:6, ::-1]
        p2 = dict(p, xyz=x, frame_ids=np.array([0, 1, 2, 22, 23, 24, 55, 56, 57]))
        self.assertFalse(swap_mask(p2, p).any())

    def test_recovery_requires_support(self):
        p = self.p
        v = p["valid"].copy()
        v[4, 1] = False
        partial = dict(p, valid=v, xyz=np.where(v[..., None, None], p["xyz"], 0))
        fixed, diag = consensus(partial, p, p, p)
        self.assertTrue(diag["added"][4, 1])
        self.assertTrue(fixed["valid"].all())
        rejected, _ = consensus(partial, partial, partial, p)
        self.assertFalse(rejected["valid"][4, 1])
        with self.assertRaises(ValueError):
            consensus(p, p, p, dict(p, video_sha256="b"))

    def test_no_hands(self):
        p = self.p
        v = ~p["valid"]
        q = dict(p, valid=v, xyz=np.zeros_like(p["xyz"]), score=np.zeros(v.shape))
        y = track(q, q, q, q, np.load("fusion.npz"), None, None)
        for k in ("valid", "xyz", "xy", "score", "surface_box", "added"):
            self.assertFalse(y[k].any())

    def test_physical_bounds(self):
        p = self.p
        xy = p["head_xy"]
        bb = surface_bounds(p["xyz"], self.k, p["valid"])
        self.assertTrue((xy >= bb[:, :, None, :2]).all())
        self.assertTrue((xy <= bb[:, :, None, 2:]).all())
        np.testing.assert_allclose(
            bb, surface_bounds(p["xyz"] * 1.01, self.k, p["valid"]), atol=1e-7
        )

    def test_depth_guard_preserves_projection(self):
        from depth_guard import adjusted, guarded
        from model import camera

        p = dict(self.p, narrow=False)
        q = dict(p, xyz=p["xyz"] * 1.05)
        out = adjusted(p, q, 0.0)
        np.testing.assert_allclose(out["xyz"], p["xyz"])
        np.testing.assert_allclose(
            project(out["xyz"], self.k), project(q["xyz"], self.k)
        )
        params = dict(centers=camera(self.k, p["size"])[None], gain=np.array([0.5]))
        np.testing.assert_allclose(guarded(p, q, params)["xyz"], p["xyz"] * 1.025)
        np.testing.assert_array_equal(
            guarded(p, dict(q, narrow=True), params)["xyz"], q["xyz"]
        )
        missing = dict(p, valid=~p["valid"])
        np.testing.assert_array_equal(adjusted(missing, q, 0.0)["xyz"], q["xyz"])

    def test_rig_equivariance(self):
        p = self.p
        x = p["xyz"].reshape(-1, 21, 3)
        vec, cam = features(x, self.k, p["size"])
        cameras = np.broadcast_to(cam, (len(x), 4))
        truth = x.copy()
        truth[:, 9] = 0.7 * x[:, 9] + 0.3 * x[:, 10]
        weights = fit([(x, truth * 1.3, vec, cameras, np.ones(len(x)) / len(x))])
        weights["gain"] = np.array([0, 0, 1])
        y = apply(x, vec, cameras, weights, 1.3)
        flip = np.array([-1.0, 1.0, 1.0])
        np.testing.assert_allclose(
            apply(x * flip, vec, cameras, weights, 1.3), y * flip
        )
        weights["gain"][:] = 0
        np.testing.assert_allclose(apply(x, vec, cameras, weights, 1.3), x * 1.3)


if __name__ == "__main__":
    unittest.main()
