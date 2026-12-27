"""Refine shape, fingers and confidence on the selected tracks."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .tracking import Tracks
from .geometry import (
    optical,
    descriptors,
    shape_basis,
    apply_shape,
    update,
    frame,
    boxes,
    project,
)


class FullFrame(Tracks):
    def __init__(self):
        super().__init__()
        self.register_buffer("delta", torch.zeros((4, 64, 63), dtype=torch.float64))
        self.register_buffer("ranking", torch.zeros((4, 17), dtype=torch.float64))

    def estimate(self, d, features):
        p = self.tracks(d, features)
        dist = np.linalg.norm(optical(d) - self.centers.numpy(), axis=1)
        weight = np.exp(-0.5 * (np.maximum(dist - 0.065, 0.0) / 0.035) ** 2)
        weight[weight < 1e-6] = 0
        return update(
            apply_shape(p, np.einsum("n,nij->ij", weight, self.delta.numpy())),
            weight @ self.ranking.numpy(),
        )


def prepare(p):
    shape, basis, size = shape_basis(p)
    desc = descriptors(p)
    # Context uses only the immediately neighboring frames on the same track.
    val = p["valid"][..., None]
    if p["fps"] >= 8:
        sums = np.zeros_like(desc)
        count = np.zeros_like(val, dtype=int)
        for k in range(-3, 4):
            sl = slice(max(0, k), len(val) + min(0, k))
            src = slice(max(0, -k), len(val) - max(0, k))
            sums[sl] += desc[src] * val[src]
            count[sl] += val[src]
        context = sums / count.clip(1)
    else:
        context = desc
    features = np.concatenate([shape, desc, context], -1)
    return tuple(
        torch.tensor(x, dtype=torch.float32) for x in (features, basis, size, p["xyz"])
    )


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg = nn.Linear(98, 66)
        self.conf = nn.Linear(98, 1)
        nn.init.zeros_(self.reg.weight)
        nn.init.zeros_(self.reg.bias)
        nn.init.zeros_(self.conf.weight)
        nn.init.zeros_(self.conf.bias)

    def forward(self, z, b, size, x):
        pred = self.reg(z)
        local = pred[..., :63].reshape(x.shape)
        shift = (local - local[..., 2:, :].mean(-2, keepdim=True)) @ b.transpose(-1, -2)
        shift = shift.tanh() * 0.008
        translation = pred[..., 63:].tanh() * 0.014
        return shift, translation.unsqueeze(-2), self.conf(z).squeeze(-1)


class Model(FullFrame):
    def __init__(self):
        super().__init__()
        self.offset = Residual()
        self.register_buffer("adjust", torch.zeros(3))

    def adapt(self, p, w):
        with torch.no_grad():
            shift, trans, q = self.offset(*prepare(p))
        g1, g2, g3 = self.adjust.numpy() * w
        x = p["xyz"] + g1 * shift.numpy() + g2 * trans.numpy()
        ok = p["valid"] & (x[..., 2] > 0.01).all(-1)
        conf = p["score"]
        if g3:
            h = conf.clip(0.0001, 0.9999)
            logit = np.log(h / (1 - h)) + g3 * q.numpy().clip(-4.0, 4.0)
            conf = np.where(p["valid"], 0.051 + 0.949 / (1 + np.exp(-logit)), 0.0)
        return dict(p, xyz=np.where(ok[..., None, None], x, p["xyz"]), score=conf)

    def estimate(self, d, features):
        p = super().estimate(d, features)
        distance = np.linalg.norm(optical(d) - self.centers[1].numpy())
        w = np.exp(-0.5 * (max(distance - 0.065, 0.0) / 0.035) ** 2)
        return self.adapt(p, w) if w > 1e-6 else p


def inputs(p):
    x = p["xyz"]
    r = frame(x, p["right"])
    fingers = (x[:, :, 1:] - x[:, :, :1]) @ r
    fingers = fingers.reshape(*x.shape[:2], 5, 4, 3)
    bones = np.diff(fingers, axis=-2)
    norms = np.linalg.norm(bones, axis=-1, keepdims=True)
    direction = bones / norms.clip(0.001)
    pos = (fingers * 10).reshape(*x.shape[:2], 5, 12)
    align = (direction[..., 1:, :] * direction[..., :-1, :]).sum(-1)
    dtype = np.broadcast_to(np.eye(5), (*x.shape[:2], 5, 5))
    rays = (direction * 1.5).reshape(*x.shape[:2], 5, 9)
    features = np.concatenate(
        [pos, rays, (norms[..., 0] - 0.03) * 80, align, dtype], axis=-1
    )
    z = prepare(p)[0]
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(r, dtype=torch.float32),
        z,
    )


class Fingers(Model):
    def __init__(self):
        super().__init__()
        self.fingers = nn.Sequential(nn.Linear(31, 24), nn.SiLU(), nn.Linear(24, 9))
        self.quality = nn.Linear(98, 1, bias=False)
        for module in [self.fingers[-1], self.quality]:
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        self.register_buffer("gains_distal", torch.zeros(2))

    def residual(self, f, r):
        d = self.fingers(f).reshape(*f.shape[:-1], 3, 3).tanh()
        offsets = d * d.new_tensor([0.003, 0.005, 0.011])[:, None]
        offsets = F.pad(offsets, (0, 0, 1, 0)).flatten(-3, -2)
        return F.pad(offsets @ r.transpose(-1, -2), (0, 0, 1, 0))

    @torch.no_grad()
    def correct(self, p, w):
        a, b = self.gains_distal.numpy() * w
        f, r, z = inputs(p)
        if a:
            x = p["xyz"] + a * self.residual(f, r).numpy()
            use = p["valid"] & (x[..., 2] > 0.01).all(-1)
            p = dict(p, xyz=np.where(use[..., None, None], x, p["xyz"]))
        if b:
            conf = p["score"].clip(0.00001, 0.99999)
            u = np.log(conf / (1 - conf)) + b * self.quality(z).squeeze(
                -1
            ).numpy().clip(-5, 5)
            p = dict(
                p, score=np.where(p["valid"], 0.051 + 0.949 / (1 + np.exp(-u)), 0.0)
            )
        return p

    def estimate(self, d, features):
        p = super().estimate(d, features)
        distance = np.linalg.norm(optical(d) - self.centers[1].numpy())
        w = np.exp(-0.5 * (max(distance - 0.065, 0.0) / 0.035) ** 2)
        return self.correct(p, w) if w > 1e-6 and self.gains_distal.any() else p


def features(p):
    uv = project(p["xyz"], p["K"])
    xy = boxes(uv, 0)
    size = (xy[..., 2:] - xy[..., :2]).clip(1.0)
    center = (xy[..., 2:] + xy[..., :2]) * 0.5
    wrist = (uv[..., 0, :] - center) / size
    axis = (uv[..., 9, :] - uv[..., 0, :]) / size
    border = np.minimum(xy[..., :2], p["size"] - xy[..., 2:]) / size
    return (
        xy,
        size,
        np.concatenate(
            [
                np.ones_like(wrist),
                wrist,
                axis,
                border.clip(-0.5, 0.5),
                np.log(size / size[..., ::-1]),
            ],
            -1,
        ),
    )


def predict_boxes(p, coef):
    uv = project(p["xyz"], p["K"])
    a, size, x = features(p)
    default = boxes(uv)
    delta = (x @ coef).clip(-0.23, 0.23)
    return default + delta * np.tile(size, 2)


class Pose(Fingers):
    def __init__(self):
        super().__init__()
        self.register_buffer("extent", torch.zeros((10, 4), dtype=torch.float64))

    def estimate(self, d, features):
        p = super().estimate(d, features)
        p["boxes"] = predict_boxes(p, self.extent.numpy())
        return p
