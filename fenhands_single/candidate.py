"""Inference graph of the checkpoint traced in the layer analysis."""

import cv2
import torch
import numpy as np
from .model import FenHands, overlap, refine
from .geometry import boxes, project
from .corrections import Stability, Temporal, Digits, Motion
from .assignment import RegionDecoder, predict, calibrated
from .regions import finish, encode

CAM = ("size", "fps", "K", "frame_ids")
SCENE = ("xyz", "score", "valid", "recovered", "indices", "boxes")


def binding(p):
    # Never promise a 3-D wearer track where only a 2-D localization exists.
    scene = boxes(project(p["xyz"], p["K"]), 0.13)
    matches = overlap(scene, p["wearer_box"])
    return dict(
        p,
        wearer_3d_valid=p["valid"] & p["wearer_valid"] & (matches >= 0.3),
        binding_iou=matches,
    )


class Candidate(FenHands):
    def __init__(self):
        super().__init__()
        self.regions = RegionDecoder()
        self.stability = Stability(True)
        self.articulation = Temporal()
        self.digits = Digits()
        self.joints = Motion()
        self.register_buffer("motion_gain", torch.zeros(()))
        self.register_buffer("operating", torch.zeros(6, dtype=torch.float64))
        self.register_buffer("confidence", torch.zeros(2, dtype=torch.float64))

    def geometry(self, p):
        lens = self.centers[1].numpy()
        return refine(self.anatomy.adjust(p, lens), lens, self.temporal.tolist())

    def run(self, encoder, rgb, d, spatial):
        d.update(encode(encoder.method.detector.net, rgb, 576))
        return self.infer(d, rgb, spatial, encoder.method.est)

    @torch.no_grad()
    def refine_camera(self, p):
        p = self.stability.adjust(p)
        p = self.articulation(p)
        p = self.digits.adjust(p)
        p["score"] = calibrated(p["score"], *self.confidence.tolist())
        p["boxes"] = boxes(project(p["xyz"], p["K"]))
        return p

    @torch.no_grad()
    def scene(self, d, thumb):
        p = self.geometry(self.estimate(d, self.features(d, thumb)))
        a = self.refine_camera(p)
        return {
            k: a[k]
            for k in (
                *SCENE,
                "depth_delta_mm",
                "correction_confidence",
                "temporal_mm",
                "finger_delta_mm",
            )
        }

    @torch.no_grad()
    def assign(self, d, dense):
        p = predict(self.regions, d, dense, self.operating.tolist())
        rect = p["wearer_box"] * np.tile(d["size"], 2)
        p["wearer_valid"] &= (rect[..., 2:] - rect[..., :2]).min(-1) > 3
        p["wearer_box"] = rect
        p["wearer_score"] = np.where(p["wearer_valid"], p["wearer_score"], 0.0)
        p["region_count"] = (d["prob"].max(-1) > 0).sum(-1)
        p["raw_regions"] = np.concatenate(
            [d["box"], dense["box"].clip(0, 1)], 1
        ) * np.tile(d["size"], 2)
        p["region_active"] = np.concatenate(
            [d["prob"].max(-1) > 0, dense["prob"] > 0], 1
        )
        p["region_rms"] = self.regions.det[0].square().mean(-1).sqrt().numpy()
        return p

    @torch.no_grad()
    def read_pose(self, est, d, rgb, p):
        # One crop readout per assigned observation, reusing this model's FAH pose trunk.
        bgr = [cv2.cvtColor(a, cv2.COLOR_RGB2BGR) for a in rgb]
        restore = (est.gpu_crop, est.fast_batch)
        try:
            out = finish(est, d, bgr, p, feedback=0.0)
        finally:
            est.gpu_crop, est.fast_batch = restore
        xy = out["wearer_xy"]
        v = out["wearer_valid"]
        if len(v) > 2 and float(d["fps"]) / np.median(np.diff(d["frame_ids"])) >= 8:
            xy = (
                xy
                + float(self.motion_gain)
                * self.joints(torch.as_tensor(xy), torch.as_tensor(v)).numpy()
            )
        initial = out["initial_box"]
        loc = boxes(xy, 0.13)
        agree = v & (overlap(initial, loc) >= 0.30)
        rect = np.where(agree[..., None], 0.5 * (initial + loc), initial)
        return dict(
            p, wearer_xy=xy, wearer_box=rect, initial_box=initial, crop_agreement=agree
        )

    @torch.no_grad()
    def infer(self, d, rgb, dense, est):
        cam = {k: d[k] for k in CAM}
        scene = self.scene(d, d["thumb"])
        track = self.read_pose(est, d, rgb, self.assign(d, dense))
        return binding(dict(**cam, **scene, **track))
