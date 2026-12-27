"""Score competing hand regions and assign tracks across the clip."""

import numpy as np
import torch
import cv2
from torch import nn
from torch.nn import functional as F
from .geometry import apply, optical, boxes, project

H, W = 96, 128


def thumbnails(rgb):
    return np.stack([cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA) for a in rgb])


def block(c, k, stride=1):
    return nn.Sequential(
        nn.Conv2d(c, k, 3, stride, padding=1, bias=False), nn.BatchNorm2d(k), nn.SiLU()
    )


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        v, u = torch.meshgrid(
            torch.linspace(-1, 1, H // 4), torch.linspace(-1, 1, W // 4), indexing="ij"
        )
        self.register_buffer("uv", torch.stack([u, v])[None])
        self.stem = nn.Sequential(block(3, 12, 2), block(12, 20, 2))
        self.mid = nn.Sequential(block(22, 32), block(32, 40, 2), block(40, 40))
        self.deep = nn.Sequential(block(40, 56, 2), block(56, 56))
        self.read = nn.Sequential(block(118, 32), nn.Conv2d(32, 5, 1))

    def forward(self, x):
        a = torch.cat([self.stem(x), self.uv.expand(len(x), -1, -1, -1)], 1)
        b = self.mid(a)
        c = self.deep(b)
        return self.read(
            torch.cat(
                [a, F.interpolate(b, scale_factor=2), F.interpolate(c, scale_factor=4)],
                1,
            )
        )

    def sample(self, rgb, centers):
        frames = torch.as_tensor(rgb).float().permute(0, 3, 1, 2) / 127.5 - 1
        maps = torch.cat([self(x) for x in frames.split(48)])
        # Small neighborhoods around each candidate's palm, plus full-frame image peaks.
        y = F.max_pool2d(maps.sigmoid(), 3, stride=1, padding=1)
        p = torch.as_tensor(centers, dtype=torch.float32)
        return (
            F.grid_sample(y, p[:, :, None, :] * 2 - 1, align_corners=False)[
                :, :, :, 0
            ].transpose(1, 2),
            maps,
        )


def pairwise(u, span):
    diff = u[1:, :, None] - u[:-1, None, :]
    return np.linalg.norm(diff, axis=-1) / np.maximum(
        1.0, (span[1:, :, None] + span[:-1, None, :]) * 0.5
    )


def region_features(d, heat):
    x = d["xyz"].astype(float)
    k = d["K"]
    op = optical(d)
    pix = project(x, k)
    p = pix / d["size"]
    loc = (p.min(2) + p.max(2)) * 0.5
    wrist = p[:, :, 0]
    base = p[:, :, [5, 9, 13, 17]].mean(2)
    axis = wrist - base
    axis = axis / np.maximum(0.005, np.linalg.norm(axis, axis=-1, keepdims=True))
    span = np.ptp(pix, axis=2).max(-1).clip(1)
    z = x[:, :, 0, 2]
    right = d["right"].astype(int)
    sign = 2 * right - 1
    score = d["score"]
    diff = np.linalg.norm(pix - d["head_xy"], axis=-1).mean(2) / span
    s = heat.numpy()
    i = np.arange(len(s))[:, None]
    q = np.arange(s.shape[1])[None, :]
    u, v = loc.transpose(2, 0, 1)
    vec = np.stack(
        [
            (score - 0.7) * 3,
            (z - 0.5) * 3,
            (u - 0.5) * sign * 2,
            (v - 0.5) * 2,
            (wrist[..., 0] - 0.5) * sign * 2,
            (wrist[..., 1] - 0.5) * 2,
            axis[..., 0] * sign,
            axis[..., 1],
            np.log(span / d["size"][0] + 1e-4),
            diff * 10,
            (wrist[..., 1] - v) * 8,
            (wrist[..., 0] - u) * sign * 8,
            op[0] + np.zeros_like(z),
            op[1] + np.zeros_like(z),
            s[i, q, right],
            s[i, q, 1 - right],
            s[..., 2],
            s[i, q, 3 + right],
            s[i, q, 4 - right],
            (s[i, q, right] - s[..., 2]) * 3,
        ],
        -1,
    )
    vec = vec.clip(-3, 3) * d["valid"][..., None]
    # Softly propagate descriptors along nearby wrists, independent of the proposal order.
    near = pairwise(pix[:, :, 0], span)
    weights = np.exp(-3 * near**2) * (
        d["valid"][1:, :, None] & d["valid"][:-1, None, :]
    )
    if d["fps"] < 5:
        weights *= 0
    context = vec.copy()
    for _ in range(3):
        agg = vec.copy()
        count = np.ones_like(vec[..., :1])
        agg[1:] += weights @ context[:-1]
        count[1:] += weights.sum(2, keepdims=True)
        agg[:-1] += weights.transpose(0, 2, 1) @ context[1:]
        count[:-1] += weights.sum(1)[..., None]
        context = agg / count
    return torch.tensor(np.concatenate([vec, context], -1), dtype=torch.float32)


def viterbi(d, logit, accept, delay):
    """All joint assignments of up to four full-frame candidates, plus missing observations."""
    x = d["xyz"]
    v = d["valid"]
    n, m = v.shape
    center = project(x, d["K"])
    size = np.ptp(center, axis=2).max(-1)
    gap = pairwise(center[:, :, [0, 5, 9, 13, 17]].mean(2), size)
    states = np.array(
        [(l, r) for l in range(-1, m) for r in range(-1, m) if l != r or l == -1]
    )
    # Unary confidence and side cost. Each proposal can discharge at most one target query.
    unary = np.zeros((n, len(states)))
    for side in (0, 1):
        sel = states[:, side]
        valid = sel >= 0
        score = np.where(v, logit - accept, -1e5)
        unary[:, valid] += score[:, sel[valid]] - 9.0 * (
            d["right"][:, sel[valid]] != side
        )
    prev = np.zeros_like(unary, dtype=int)
    rewards = unary[0]
    for t in range(1, n):
        cost = np.zeros((m + 1, m + 1))
        if d["fps"] >= 5:
            cost[:m, :m] = np.minimum(4, 3 * gap[t - 1] ** 2)
            cost[:m, m] = cost[m, :m] = 0.7
        transitions = sum(cost[s[:, None], s[None, :]] for s in states.T)
        path_score = rewards[None, :] - delay * transitions
        prev[t] = path_score.argmax(axis=1)
        rewards = unary[t] + path_score.max(axis=1)
    route = [rewards.argmax()]
    for t in range(n - 1, 0, -1):
        route.append(prev[t, route[-1]])
    return states[route[::-1]]


def fill_short_gaps(p):
    x = p["xyz"]
    v = p["valid"]
    s = p["score"]
    filled = np.zeros_like(v)
    if float(p["fps"]) >= 10:
        for side in range(2):
            ids = np.where(v[:, side])[0]
            for i, j in zip(ids[:-1], ids[1:]):
                if j - i <= 1 or j - i > round(0.17 * float(p["fps"])):
                    continue
                a, b = x[[i, j], side]
                if np.linalg.norm(a - b, axis=-1).mean() > 0.09:
                    continue
                idx = np.arange(i + 1, j)
                w = (idx - i) / (j - i)
                x[idx, side] = a + (b - a) * w[:, None, None]
                s[idx, side] = min(s[i, side], s[j, side]) * 0.6
                v[idx, side] = True
                filled[idx, side] = True
    p["recovered"] = filled
    return p


class Tracks(nn.Module):
    def __init__(self):
        super().__init__()
        self.locator = Locator()
        self.owner = nn.Sequential(
            nn.Linear(40, 32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.register_buffer("policy", torch.tensor([1.0, 0.0, 0.8]))
        self.register_buffer("centers", torch.zeros(4, 4, dtype=torch.float64))
        self.register_buffer("positions", torch.zeros(4, 26, 3, dtype=torch.float64))
        self.register_buffer("shapes", torch.zeros(4, 21, 21, dtype=torch.float64))
        self.register_buffer("biases", torch.zeros(4, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(4, 5, dtype=torch.float64))

    def metric_params(self):
        return [
            dict(
                center=c.numpy(),
                position=a.numpy(),
                shape=b.numpy(),
                bias=h.numpy(),
                gain=g.numpy(),
            )
            for c, a, b, h, g in zip(
                self.centers, self.positions, self.shapes, self.biases, self.gains
            )
        ]

    @torch.no_grad()
    def features(self, d, rgb):
        px = project(d["xyz"], d["K"])
        centers = (px.min(2) + px.max(2)) * 0.5 / d["size"]
        heat, _ = self.locator.sample(rgb, centers)
        return region_features(d, heat)

    def forward(self, features):
        return self.owner(features).squeeze(-1)

    @torch.no_grad()
    def tracks(self, d, features):
        logits = self(features).numpy()
        strength, threshold, motion = self.policy.tolist()
        conf = d["score"].clip(0.001, 0.999)
        # Only the training domain with nearby people supplies negatives. Fade unfamiliar optics.
        f = optical(d)
        distance = max(0.0, f[0] - 0.45)
        gate = np.exp(-0.5 * (distance / 0.24) ** 2)
        score = np.log(conf / (1 - conf)).clip(-3.0, 4.0) + 0.5
        score = score + strength * gate * logits.clip(-9.0, 2.0)
        indices = viterbi(d, score, threshold, motion)
        t = np.arange(len(indices))[:, None]
        obs = {k: d[k][t, indices].copy() for k in ["xyz", "head_xy", "right"]}
        obs["right"] = np.broadcast_to(np.array([False, True]), indices.shape)
        # Regional confidence remains bounded even for extrapolated owner logits.
        obs["score"] = np.where(indices >= 0, 1 / (1 + np.exp(-score[t, indices])), 0.0)
        obs["valid"] = indices >= 0
        assigned = apply(dict(d, **obs), self.metric_params())
        assigned["indices"] = indices
        return fill_short_gaps(assigned)
