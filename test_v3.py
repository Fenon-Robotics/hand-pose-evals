import unittest
import numpy as np
from contact_tracking import track, visible_surface, solve, anchors
from view_ensemble import transform, restore
from tracking_v2 import surface_bounds
from studio_pose import stabilize, adjust_shape
from tracks import project


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[420.0, 0, 325.0], [0.0, 415.0, 289.0], [0.0, 0.0, 1.0]])
        x = np.zeros((11, 2, 21, 3))
        x[..., 2] = 0.55
        x[:, 1, :, 0] += 0.21
        x[:, :, :, 1] = np.arange(21) * 0.005
        x[:, :, 9, 1] = 0.085
        x[:, :, :, 0] += np.arange(21) * 0.0025
        v = np.ones((11, 2), bool)
        self.p = dict(
            xyz=x,
            valid=v,
            K=self.k,
            score=v.astype(float),
            recovered=~v,
            frame_ids=np.arange(11),
            fps=30.0,
            video_sha256="demo",
            size=np.array([720, 580]),
            head_xy=project(x, self.k),
        )
        self.p["surface_box"] = surface_bounds(x, self.k, v)
        rows = np.zeros((11, 2, 6, 6))
        rows[:, :, :2, :4] = self.p["surface_box"][:, None]
        rows[:, :, :2, 4] = 0.92
        rows[:, :, :2, 5] = np.arange(2)
        self.d = dict(self.p, observations=rows)

    def partial(self, a, b):
        v = self.p["valid"].copy()
        v[a:b, 0] = False
        x = np.where(v[..., None, None], self.p["xyz"], 0.0)
        return dict(
            self.p,
            valid=v,
            xyz=x,
            score=v.astype(float),
            surface_box=surface_bounds(x, self.k, v),
        )

    def test_real_crossing(self):
        x = self.p["xyz"].copy()
        x[:, 0, :, 0] += np.linspace(0, 0.21, len(x))[:, None]
        x[:, 1, :, 0] -= np.linspace(0, 0.21, len(x))[:, None]
        x[:, 1, :, 2] += 0.09
        p = dict(self.p, xyz=x, surface_box=surface_bounds(x, self.k, self.p["valid"]))
        _, vis = visible_surface(p)
        self.assertLess(vis[5, 1], vis[5, 0])
        self.assertFalse(solve(p, p["surface_box"], p["score"], [p]).any())

    def test_single_hand_switch(self):
        p = self.partial(0, 11)
        bad = dict(p)
        for k in ("xyz", "valid", "score", "surface_box"):
            bad[k] = p[k].copy()
            bad[k][3:6] = bad[k][3:6, ::-1]
        y = track(bad, self.d, [p])
        np.testing.assert_array_equal(np.flatnonzero(y["reassociated"]), [3, 4, 5])
        np.testing.assert_array_equal(y["xyz"], p["xyz"])

    def test_bounded_gap(self):
        p = self.partial(3, 6)
        y = track(p, self.d, [self.p])
        self.assertEqual(y["bridged"].sum(), 3)
        self.assertTrue(y["valid"].all())
        self.assertFalse(p["valid"][3, 0])
        np.testing.assert_allclose(y["xyz"], self.p["xyz"])
        np.testing.assert_allclose(project(y["xyz"], self.k), y["xy"])

    def test_unobserved_gap(self):
        d = dict(self.d, observations=self.d["observations"] * 0.0)
        p = self.partial(3, 6)
        self.assertFalse(track(p, d, [])["bridged"].any())
        self.assertFalse(track(self.partial(0, 3), self.d, [])["bridged"].any())

    def test_discontinuous_clock(self):
        p = self.partial(3, 5)
        ids = p["frame_ids"].copy()
        ids[4:] += 30
        self.assertFalse(
            track(dict(p, frame_ids=ids), dict(self.d, frame_ids=ids), [])[
                "bridged"
            ].any()
        )

    def test_wrong_cache(self):
        with self.assertRaises(ValueError):
            track(self.p, dict(self.d, video_sha256="x"), [])

    def test_view_involutions(self):
        for turn in (False, True):
            meta = {k: self.p[k] for k in ["K", "size", "frame_ids", "fps"]}
            rev = transform(meta, turn)
            z = restore(self.p, rev, turn)
            np.testing.assert_allclose(
                project(z["xyz"], rev["K"]), z["head_xy"], atol=1e-6
            )
            recovered = restore(z, meta, turn)
            for k in ("valid", "xyz", "score", "head_xy"):
                np.testing.assert_allclose(recovered[k], self.p[k])

    def test_linear_motion(self):
        x = self.p["xyz"].copy()
        x[..., 0] += np.arange(11)[:, None, None] * 0.012
        v = self.p["valid"].copy()
        v[5, 1] = False
        x[5, 1] = 0
        y = stabilize(x, v, self.p["frame_ids"], 30)
        np.testing.assert_allclose(x, y, atol=1.0e-7)
        np.testing.assert_allclose(x, adjust_shape(x, np.eye(21), 0.0), atol=1.0e-7)

    def test_mirror_consensus(self):
        ob, conf = anchors(self.d)
        np.testing.assert_allclose(ob, self.p["surface_box"])
        np.testing.assert_allclose(conf, 0.92)


if __name__ == "__main__":
    unittest.main()
