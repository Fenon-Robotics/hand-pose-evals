"""Joint camera-space and wearer-hand prediction for the published checkpoint."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import optical, boxes, project
from .pose import Pose


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def palm(x, right):
    u = unit(x[..., 5, :] - x[..., 17, :])
    a = unit(x[..., 9, :] - x[..., 0, :])
    normal = unit(torch.cross(u, a, dim=-1))
    axes = torch.stack(
        [
            u,
            torch.cross(normal, u, dim=-1),
            normal * (1 - 2 * right[..., None].float()),
        ],
        -1,
    )
    size = (
        (x[..., [5, 9, 13, 17], :] - x[..., :1, :])
        .norm(dim=-1)
        .mean(-1)
        .clamp(0.04, 0.15)
    )
    c = x[..., 2:, :].mean(-2, keepdim=True)
    return (x - c) @ axes / size[..., None, None], axes, size


def align(x, y):
    a = x - x[..., 2:, :].mean(-2, keepdim=True)
    b = y - y[..., 2:, :].mean(-2, keepdim=True)
    u, s, v = torch.linalg.svd(a[..., 2:, :].transpose(-1, -2) @ b[..., 2:, :])
    sign = torch.ones_like(s)
    sign[..., 2] = torch.linalg.det(u @ v).sign()
    scale = (s * sign).sum(-1) / a[..., 2:, :].square().sum((-1, -2)).clamp_min(1.0e-8)
    return a @ ((u * sign[..., None, :]) @ v) * scale[..., None, None]


class Anatomy(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(63, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 63),
        )
        self.register_buffer("gain", torch.tensor(0.0))

    def forward(self, x):
        y = self.delta((x * 2).flatten(-2)).view_as(x)
        return y - y[..., 2:, :].mean(-2, keepdim=True)

    @torch.no_grad()
    def adjust(self, p, lens):
        dist = np.linalg.norm(optical(p) - lens)
        w = np.exp(-0.5 * (max(dist - 0.065, 0.0) / 0.035) ** 2)
        if w < 1.0e-6 or not self.gain.item():
            return p
        x = torch.tensor(p["xyz"], dtype=torch.float32)
        norm, basis, size = palm(x, torch.tensor(p["right"]))
        shift = (self(norm) * 0.1) @ basis.transpose(-1, -2) * size[..., None, None]
        shift[..., :2, :] = 0
        y = p["xyz"] + w * float(self.gain) * shift.numpy().clip(-0.015, 0.015)
        return dict(
            p,
            xyz=np.where(
                (p["valid"] & (y[..., 2] > 0.01).all(-1))[..., None, None], y, p["xyz"]
            ),
        )


@torch.no_grad()
def refine(p, lens, policy):
    radius, sigma, strength = policy
    dist = np.linalg.norm(optical(p) - lens)
    w = np.exp(-0.5 * (max(dist - 0.065, 0.0) / 0.035) ** 2)
    if not radius or p["fps"] < 8 or w < 1e-6:
        return p
    x = torch.tensor(p["xyz"], dtype=torch.float64)
    side = p["right"]
    v = p["valid"]
    origin = x[..., 2:, :].mean(-2, keepdim=True)
    base = x - origin
    count = torch.ones_like(origin[..., :1])
    shift = torch.zeros_like(base)
    for step in range(-int(radius), int(radius) + 1):
        if not step:
            continue
        src = np.arange(len(x))
        dst = src + step
        ok = (dst >= 0) & (dst < len(src))
        src = src[ok]
        dst = dst[ok]
        allowed = (
            v[src]
            & v[dst]
            & (side[src] == side[dst])
            & (np.abs(p["frame_ids"][src] - p["frame_ids"][dst]) <= abs(step) * 2)[
                :, None
            ]
        )
        a, b = np.nonzero(allowed)
        i, j = src[a], dst[a]
        if not len(i):
            continue
        delta = align(x[j, b], x[i, b]) - base[i, b]
        err = delta[:, 2:].norm(dim=-1).mean(-1)
        proximity = (origin[i, b] - origin[j, b]).norm(dim=-1).flatten()
        weight = torch.exp(
            -0.5
            * (
                (err / sigma) ** 2
                + (abs(step) / (radius + 0.25)) ** 2
                + (proximity / 0.12) ** 2
            )
        )
        count[i, b] += weight[:, None, None]
        shift[i, b] += weight[:, None, None] * delta
    shift[..., :2, :] = 0
    y = p["xyz"] + w * strength * (shift / count).numpy().clip(-0.012, 0.012)
    return dict(
        p, xyz=np.where((v & (y[..., 2] > 0.01).all(-1))[..., None, None], y, p["xyz"])
    )


def block(m, n, k=3):
    return nn.Sequential(
        nn.Conv2d(m, n, k, padding=k // 2, bias=False), nn.BatchNorm2d(n), nn.SiLU()
    )


class Wearer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pretrained = nn.Conv2d(192, 192, 3, padding=1)
        self.fine = block(192, 64, 1)
        self.coarse = block(384, 32, 1)
        self.stem = nn.Sequential(block(98, 80), block(80, 64), block(64, 64))
        self.center = nn.Conv2d(64, 3, 1)
        self.center.bias.data.fill_(-3.5)
        self.reg = nn.Sequential(block(64, 64), nn.Conv2d(64, 46, 1))
        v, u = torch.meshgrid(torch.arange(40), torch.arange(40), indexing="ij")
        self.register_buffer("uv", torch.stack([u, v]).float() + 0.5)

    def forward(self, x, y):
        a = self.fine(F.silu(self.pretrained(x)))
        b = F.interpolate(self.coarse(y), scale_factor=2)
        h = self.stem(
            torch.cat(
                [a, b, (self.uv[None].expand(len(x), -1, -1, -1) / 20 - 1).to(a.dtype)],
                1,
            )
        )
        return self.center(h).float(), self.reg(h).float()

    def decode(self, logits, reg):
        n = len(logits)
        prob, ix = logits[:, :2].flatten(2).max(-1)
        params = reg.flatten(2).transpose(1, 2)[torch.arange(n)[:, None], ix]
        wh = params[..., 2:4].clamp(-2, 2).exp() * 0.17
        center = (self.uv.flatten(1).T[ix] + params[..., 0:2]) / 40
        return (
            prob.sigmoid(),
            torch.cat([center - wh / 2, center + wh / 2], -1),
            center[:, :, None]
            + params[..., 4:].reshape(n, 2, 21, 2) * wh.amax(-1)[:, :, None, None],
        )


def overlap(a, b):
    area = lambda x: (x[..., 2:] - x[..., :2]).clip(0).prod(-1)
    v = np.maximum(a[..., :2], b[..., :2])
    u = np.minimum(a[..., 2:], b[..., 2:])
    both = (u - v).clip(0).prod(-1)
    return both / (area(a) + area(b) - both).clip(1e-7)


def support(s):
    prob = s["prob"].astype(float)
    b = s["box"]
    if len(prob) < 3:
        return prob
    adj = overlap(b[1:], b[:-1])
    # Adjacent evidence only supports the same hand in a nearby region.
    z = prob.copy()
    z[1:-1] += (
        0.45 * (1 - prob[1:-1]) * np.minimum(prob[2:] * adj[1:], prob[:-2] * adj[:-1])
    )
    return z


def describe(d, p, s):
    prob = support(s) if d["fps"] >= 8 else s["prob"].astype(float)
    box = s["box"] * np.tile(d["size"], 2)
    joints = s["points"] * d["size"]
    # Directly associate every full-frame hand center to the crop tensors before side suppression.
    pose = project(d["xyz"].astype(float), d["K"])
    proposals = boxes(pose)
    similarity = overlap(box[:, :, None], proposals[:, None]) * d["valid"][:, None]
    side = d["right"][:, None, :] == np.arange(2)[None, :, None]
    utility = similarity * (0.85 + 0.15 * d["score"][:, None]) * (0.73 + 0.27 * side)
    selected = utility.argmax(-1)
    t = np.arange(len(prob))[:, None]
    k = np.arange(2)[None, :]
    merit = utility[t, k, selected]
    # Do not give the same regional features to both hand tracks.
    duplicate = selected[:, 0] == selected[:, 1]
    merit[duplicate, merit[duplicate].argmin(-1)] = 0
    uv = pose[t, selected]
    base = project(p["xyz"], d["K"])
    match_old = overlap(box, p["boxes"]) * p["valid"]
    use_old = (match_old >= merit - 0.03) & p["valid"]
    best = np.where(use_old[..., None, None], base, uv)
    reliability = np.where(use_old, match_old, merit)
    return dict(
        prob=prob,
        box=box,
        xy=joints,
        aligned=best,
        match=reliability,
        selector=selected,
        old=base,
        accepted=p["valid"],
        conf=p["score"],
        original=p["boxes"],
        shared=match_old,
        regional=boxes(best),
    )


def decode(desc, policy):
    threshold, retain, gate, size_rule = policy
    d = desc
    q = d["prob"]
    local = q >= threshold
    # A gap can use a confident tracked crop. Never infer 3D from a 2D-only observation.
    carry = (~local) & d["accepted"] & (d["conf"] >= retain)
    valid = local | carry
    score = np.where(
        local, q * (0.82 + 0.18 * d["match"]), np.where(carry, d["conf"] * 0.38, 0)
    )
    use = local & (d["match"] >= gate)
    points = np.where(use[..., None, None], d["aligned"], d["xy"])
    points = np.where(carry[..., None, None], d["old"], points)
    b = d["box"].copy()
    if size_rule == 1:
        b = np.where(use[..., None], d["regional"], b)
    elif size_rule == 2:
        b = np.where((d["shared"] > 0.5)[..., None], d["original"], b)
    b = np.where(carry[..., None], d["original"], b)
    return dict(
        wearer_box=b,
        wearer_valid=valid,
        wearer_score=score,
        wearer_xy=points,
        from_crop=use | carry,
        carried=carry,
    )


class FenHands(Pose):
    def __init__(self):
        super().__init__()
        self.anatomy = Anatomy()
        self.spatial = Wearer()
        self.register_buffer("temporal", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("rule", torch.zeros(4, dtype=torch.float64))

    @torch.no_grad()
    def predict(self, d, rgb, spatial):
        p = super().estimate(d, self.features(d, rgb))
        p = self.anatomy.adjust(p, self.centers[1].numpy())
        p = refine(p, self.centers[1].numpy(), self.temporal.tolist())
        wearer = decode(describe(d, p, spatial), self.rule.numpy())
        return dict(p, **wearer)

    @torch.no_grad()
    def spatial_output(self, f, c):
        # Retain the original batch padding before the two feature maps are decoded.
        n = len(f)
        index = torch.arange(((n + 4) // 5) * 5, device=f.device).clamp_max(n - 1)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = self.spatial.decode(*self.spatial(f[index], c[index]))
        return [a[:n].cpu().numpy() for a in outputs]
