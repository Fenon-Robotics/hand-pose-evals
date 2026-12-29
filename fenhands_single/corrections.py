"""Frozen camera, finger and motion corrections for the traced checkpoint."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import project
from .model import palm


def features(p):
    x = torch.tensor(np.nan_to_num(p["xyz"]), dtype=torch.float)
    right = torch.tensor(p["right"])
    z = x[..., 0, 2] * 1000
    v = torch.tensor(p["valid"])
    good = torch.zeros_like(v)
    ids = np.asarray(p["frame_ids"])
    if len(x) > 2 and float(p["fps"]) > 0:
        dt = np.diff(ids)
        reg = torch.tensor((dt[1:] == dt[:-1]) & (dt[1:] <= float(p["fps"]) / 8))[
            :, None
        ]
        good[1:-1] = (
            reg
            & v[:-2]
            & v[1:-1]
            & v[2:]
            & (right[1:-1] == right[:-2])
            & (right[1:-1] == right[2:])
        )
    a = z.roll(-1, 0) - z
    b = z.roll(1, 0) - z
    uv = torch.tensor(project(x.numpy(), p["K"]), dtype=torch.float)
    span = (uv.amax(-2) - uv.amin(-2)).amax(-1).clamp_min(2.0)

    def speed(step):
        return (uv.roll(step, 0) - uv).norm(dim=-1).median(-1).values / span

    good &= (speed(-1) < 0.75) & (speed(1) < 0.75) & (a.abs() < 250) & (b.abs() < 250)
    impulse = (a + b) * 0.5 * good
    norm, axis, size = palm(x, right)
    quality = torch.tensor(p["score"], dtype=torch.float)
    rel = (size.roll(-1, 0) + size.roll(1, 0) - 2 * size) * 500
    reproj = (uv - torch.tensor(p["head_xy"], dtype=torch.float)).norm(dim=-1).mean(
        -1
    ) / span
    df = (
        torch.stack(
            [
                impulse.abs() / 20,
                (a - b).abs() / 40,
                a.abs() / 40,
                b.abs() / 40,
                rel * impulse.sign() / 5,
                rel.abs() / 5,
                speed(-1) * 4,
                speed(1) * 4,
                reproj * 10,
                quality,
                torch.tensor(p["recovered"]).float(),
                (quality.roll(1, 0) + quality.roll(-1, 0) - 2 * quality),
            ],
            -1,
        )
        .nan_to_num()
        .clamp(-5, 5)
    )
    bone = (
        norm[..., 1:, :]
        - norm[
            ..., [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19], :
        ]
    )
    direction = F.normalize(x[..., 0, :], dim=-1)
    orient = (direction.unsqueeze(-2) @ axis).squeeze(-2)
    shape = (
        torch.cat([norm.flatten(-2), 3 * bone.flatten(-2), orient], -1)
        .nan_to_num()
        .clamp(-6, 6)
    )
    return x, df, impulse, shape, axis, size


class Stability(nn.Module):
    def __init__(self, guard=False):
        super().__init__()
        self.guard = guard
        self.trust = nn.Sequential(
            nn.Linear(12, 24),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(24, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
        )
        self.register_buffer("gain", torch.ones(()))

    def forward(self, df, innov):
        # Signed innovation represented relative to local trajectory. Flat and smooth motion are fixed points.
        prob = self.trust(df).squeeze(-1).sigmoid()
        change = innov.clamp(-16, 16) * 0.5 * torch.clamp((prob - 0.5) * 2.0, 0, 1)
        if self.guard:
            # Require both a sign reversal and strong evidence that this adjustment improves depth.
            reversal = (df[..., 0] > df[..., 1]) & (df[..., 0] > 0.5)
            change = change * torch.where(
                reversal, ((prob - 0.8) / 0.2).clamp(0, 1), 0.0
            )
        return prob, self.gain * change

    @torch.no_grad()
    def adjust(self, p):

        x, df, i, *_ = features(p)
        risk, d = self(df, i)
        ratio = d.double() * 0.001 / x[..., 0, 2].double().clamp_min(0.05)
        return dict(
            p,
            xyz=p["xyz"] * (1 + ratio.numpy()[..., None, None]),
            depth_delta_mm=d.numpy(),
            correction_confidence=risk.numpy(),
        )


def taps(p):
    x, f, imp, z, axis, size = features(p)
    j = z[..., :63].reshape_as(x)
    # Compare in a palm frame so that global rotation does not blur fingers.
    a = (j.roll(1, 0) - j) * size[..., None, None] * 1000
    b = (j.roll(-1, 0) - j) * size[..., None, None] * 1000
    v = torch.tensor(p["valid"])
    r = torch.tensor(p["right"])
    dt = torch.tensor(np.diff(p["frame_ids"]))
    ok = torch.zeros_like(v)
    ok[1:-1] = (
        v[1:-1]
        & v[:-2]
        & v[2:]
        & (r[1:-1] == r[:-2])
        & (r[1:-1] == r[2:])
        & ((dt[:-1] == dt[1:]) & (dt[1:] <= float(p["fps"]) / 8))[:, None]
    )
    residual = 0.5 * (a + b)
    length = lambda u: u.norm(dim=-1)
    ok = (
        ok
        & (length(a).median(-1).values < 15)
        & (length(b).median(-1).values < 15)
        & (f[..., 6] < 2.2)
        & (f[..., 7] < 2.2)
    )
    anchor = length(residual)
    velocity = length(b - a)
    context = torch.stack(
        [
            anchor * 0.2,
            velocity * 0.10,
            length(a) * 0.15,
            length(b) * 0.15,
            anchor.mean(-1, keepdim=True).expand_as(anchor) * 0.2,
            velocity.mean(-1, keepdim=True).expand_as(anchor) * 0.1,
            f[..., 8, None].expand_as(anchor),
            f[..., 9, None].expand_as(anchor),
            f[..., 10, None].expand_as(anchor),
            length(residual - residual.mean(-2, keepdim=True)) * 0.2,
        ],
        -1,
    )
    return (
        context.clamp(0, 5),
        (residual @ axis.transpose(-2, -1)) * ok[..., None, None],
    )


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.register_buffer("gain", torch.ones(()))

    def shift(self, context, basis):
        w = self.gate(context).sigmoid()
        update = basis * w * (4.0 / basis.norm(dim=-1, keepdim=True).clamp_min(4.0))
        update = update - update[..., 2:, :].mean(-2, keepdim=True)
        update[..., :2, :] = 0
        return self.gain * update

    @torch.no_grad()
    def forward(self, p):
        q = self.shift(*taps(p)).numpy()
        y = p["xyz"] + q * 0.001
        return dict(
            p,
            xyz=np.where((y[..., 2] > 0.01).all(-1)[..., None, None], y, p["xyz"]),
            temporal_mm=q,
        )


class Digits(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(27, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.depth = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.depth[-1].weight)
        nn.init.zeros_(self.depth[-1].bias)
        self.register_buffer("gain", torch.ones(()))

    def forward(self, local, rays):
        h = self.local(local)
        features = torch.cat([h, h.mean(-2, keepdim=True).expand_as(h)], -1)
        raw = self.depth(features).tanh()
        delta = raw - raw[..., 2:, :].mean(-2, keepdim=True)
        mask = (torch.arange(21) >= 2).float()[:, None]
        return self.gain * 3.0 * delta * mask * rays

    @torch.no_grad()
    def adjust(self, p):
        x = torch.as_tensor(p["xyz"]).float()
        q = self(*geometry(x, torch.tensor(p["right"]))).numpy()
        y = p["xyz"] + 0.001 * q
        return dict(
            p,
            xyz=np.where(
                (p["valid"] & (y[..., 2] > 0.01).all(-1))[..., None, None], y, p["xyz"]
            ),
            finger_delta_mm=q,
        )


def geometry(x, right):
    # Camera-centered local tangent frame is invariant to image roll.
    z, basis, size = palm(x, right)
    rays = x / x[..., 2:].clamp_min(0.02)
    direction = F.normalize(rays, dim=-1)
    parents = [0] + [k for i in range(5) for k in (0, 4 * i + 1, 4 * i + 2, 4 * i + 3)]
    children = [0] + [
        k for i in range(5) for k in (4 * i + 2, 4 * i + 3, 4 * i + 4, 4 * i + 4)
    ]
    bones = z - z[..., parents, :]
    unit = F.normalize(bones, dim=-1)
    nextbone = unit[..., children, :]
    orient = direction @ basis
    joint = torch.arange(21)
    finger = F.one_hot(((joint - 1) // 4 + 1), 6)
    digit = F.one_hot((joint - 1) % 4, 4)
    eid = torch.cat([finger, digit], -1).float().expand(*x.shape[:-1], 10)
    include = torch.cat(
        [
            z,
            unit,
            nextbone,
            orient,
            4 * bones,
            (unit * orient).sum(-1, keepdim=True),
            (unit * nextbone).sum(-1, keepdim=True),
            eid,
        ],
        -1,
    )
    return include.clip(-5, 5), rays


def span(x):
    return (x.amax(-2) - x.amin(-2)).amax(-1).clamp_min(1e-5)


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x, valid):
        # Each update is a fraction of the deviation from constant velocity.
        # A static or constant-velocity track is a fixed point for every set of weights.
        scale = span(x)[..., None, None]

        def neighbor(step):
            ids = torch.arange(len(x)) + step
            ix = ids.clamp(0, len(x) - 1)
            ok = valid[ix] & ((ix == ids)[:, None])
            delta = (x[ix] - x) / scale
            ok = ok & (delta.norm(dim=-1).median(-1).values < 0.62)
            return delta * ok[..., None, None], ok

        left, a = neighbor(-1)
        right, b = neighbor(1)
        far_left, c = neighbor(-2)
        far_right, d = neighbor(2)
        impulse = 0.5 * (left + right)
        norm = lambda z: z.norm(dim=-1)
        velocity = norm(left - right)
        x1 = norm(impulse)
        consistent = norm(impulse - impulse.median(-2, keepdim=True).values)
        inputs = [
            x1,
            velocity,
            norm(left),
            norm(right),
            consistent,
            norm(left * 2 - far_left),
            norm(right * 2 - far_right),
            c[..., None].expand_as(x1),
            d[..., None].expand_as(x1),
        ]
        weights = self.gate(torch.stack(inputs, -1).float()).sigmoid()
        scale_gate = (0.16 / x1.clamp_min(0.16))[..., None]
        return weights * scale_gate * impulse * scale * (valid & a & b)[..., None, None]
