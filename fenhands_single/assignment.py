"""Region scoring, temporal assignment and confidence calibration."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import overlap


def encode_features(record):
    b, prob = record["box"].astype("f"), record["prob"].astype("f")
    if not np.isfinite(b).all():
        raise ValueError("Invalid region coordinates")
    n, k, _ = b.shape
    # Same feature order for both hands, coordinates relative to the expected arm side.
    side = np.arange(2)[None, :, None]
    exists = prob.max(-1) > 0
    center = (b[..., :2] + b[..., 2:]) / 2
    wh = (b[..., 2:] - b[..., :2]).clip(0.001)
    vis = record["visual"].astype("f")
    path = []
    for shift in (-1, 1, -3, 3):
        t = np.arange(n) + shift
        in_range = ((t >= 0) & (t < n))[:, None, None]
        t = t.clip(0, n - 1)
        sim = overlap(b[:, :, None], b[t, None, :]) * exists[t, None, :] * in_range
        path.append(
            np.stack(
                [
                    sim.max(-1),
                    (sim * prob[t, None, :, 0]).max(-1),
                    (sim * prob[t, None, :, 1]).max(-1),
                ],
                -1,
            )
        )
    adj = (
        overlap(b[:, :, None], b[:, None, :])
        * (1 - np.eye(k))[None]
        * exists[:, None, :]
    )
    context = adj.max(-1)
    sign = side * 2 - 1
    mask = record["silhouette"].astype("f").reshape(n, k, 10, 10)
    mask = np.stack([mask, mask[:, :, :, ::-1]], 1).reshape(n, 2, k, 100)
    right = prob.transpose(0, 2, 1)
    left = right[:, ::-1]
    v = lambda a: np.broadcast_to(a[:, None, :], (n, 2, k))
    attrs = [
        right,
        left,
        np.log(right + 0.0005) / 6,
        np.log(left + 0.0005) / 6,
        (v(center[..., 0]) - 0.5) * sign * 2,
        v(center[..., 1]) * 2 - 1,
        v(wh[..., 0]) * 4,
        v(wh[..., 1]) * 4,
        v(np.log(wh[..., 0] / wh[..., 1]).clip(-2, 2)),
        v(context),
        v(np.minimum(b[..., :2], 1 - b[..., 2:]).min(-1) / wh.max(-1)).clip(0, 1),
    ]
    for a in path:
        attrs.extend(
            [
                v(a[..., 0]),
                a[..., 1:].transpose(0, 2, 1),
                a[..., 1:].transpose(0, 2, 1)[:, ::-1],
            ]
        )
    return dict(
        geo=np.concatenate([np.stack(attrs, -1), mask], -1).astype("f"),
        visual=vis,
        box=b,
        active=exists,
    )


def layer(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())


class Identity(nn.Module):
    """Two persistent hand slots exchange visual context, then attend to the proposals again."""

    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.look = nn.Sequential(nn.Dropout(0.25), layer(960, 32))
        self.where = layer(123, 48)
        self.embed = layer(80, width)
        self.seed = nn.Parameter(torch.randn(2, width) * 0.08)
        self.absent = nn.Parameter(torch.randn(1, 1, 1, 1, width) * 0.08)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.pair = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.time = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.verify = nn.Sequential(
            layer(width * 3, width), nn.Dropout(0.12), nn.Linear(width, 7)
        )
        self.state = nn.Linear(width, 3)  # absent, occluded, visible
        self.hidden_box = nn.Linear(width, 4)

    def forward(self, geo, visual, active):
        b, t, s, k, _ = geo.shape
        w = self.width
        appearance = self.look(visual)[:, :, None].expand(-1, -1, 2, -1, -1)
        tokens = self.embed(torch.cat([self.where(geo), appearance], -1))
        scene = torch.cat([tokens, self.absent.expand(b, t, 2, 1, w)], -2).reshape(
            -1, k + 1, w
        )
        blocked = (
            F.pad(~active, (0, 1), value=False)[:, :, None]
            .expand(-1, -1, 2, -1)
            .reshape(-1, k + 1)
        )
        query = self.seed[None].expand(b * t, 2, w)
        summary = (
            self.read(
                query.reshape(-1, 1, w),
                scene,
                scene,
                key_padding_mask=blocked,
                need_weights=False,
            )[0].view(-1, s, w)
            + query
        )
        pair = self.norm(
            summary + self.pair(summary, summary, summary, need_weights=False)[0]
        )
        seq = pair.reshape(b, t, s, w).transpose(1, 2).reshape(-1, t, w)
        track = self.time(seq)[0].reshape(b, s, t, w).transpose(1, 2)
        state = self.state(track)
        location = self.hidden_box(track).sigmoid()
        context = track.unsqueeze(-2).expand_as(tokens)
        decision = self.verify(torch.cat([tokens, context, tokens * context], -1))
        return decision, state, location


def shifted(box, delta):
    wh = (box[..., 2:] - box[..., :2]).clamp_min(0.001)
    return (box + delta.tanh() * 0.35 * torch.cat([wh, wh], -1)).clamp(0, 1)


@torch.no_grad()
def estimate(head, x):
    x = {
        k: torch.from_numpy(v).unsqueeze(0)
        for k, v in x.items()
        if k in ("box", "geo", "visual", "active")
    }
    h, state, loc = head(x["geo"], x["visual"], x["active"])
    b = x["box"][:, :, None].expand(-1, -1, 2, -1, -1)
    alt = shifted(b, h[..., 1:5])
    learned = h[..., 0].sigmoid()
    # Use the two learned error heads only for reranking and uncertainty.
    post = (
        learned * (0.65 + 0.35 * h[..., 5].sigmoid()) * (1 - 0.35 * h[..., 6].sigmoid())
    )
    prior = x["geo"][..., 0]
    return {
        k: v[0].numpy()
        for k, v in dict(
            box=b,
            alt=alt,
            post=post,
            prior=prior,
            active=x["active"],
            state=state.softmax(-1),
            loc=loc,
        ).items()
    }


def finish(x, threshold, correction, gap):
    b = (1 - correction) * x["box"] + correction * x["alt"]
    q = x["score"].copy()
    v = q >= threshold
    restored = np.zeros_like(v)
    if gap:
        for side in (0, 1):
            seen = np.flatnonzero(v[:, side])
            for start, end in zip(seen, seen[1:]):
                if not 1 < end - start <= gap + 1:
                    continue
                a, d = b[start, side], b[end, side]
                span = np.maximum(a[2:] - a[:2], d[2:] - d[:2]).max()
                if np.linalg.norm(d[:2] + d[2:] - a[:2] - a[2:]) > 2.5 * span:
                    continue
                times = np.arange(start + 1, end)
                w = (times[:, None] - start) / (end - start)
                blend = (1 - w) * a + w * d
                # Do not resurrect a slot after a confident exit or copy the other hand.
                allow = (x["state"][times, side, 0] < 0.85) & ~(
                    v[times, 1 - side] & (overlap(blend, b[times, 1 - side]) > 0.80)
                )
                t = times[allow]
                b[t, side] = blend[allow]
                q[t, side] = 0.6 * min(q[start, side], q[end, side])
                v[t, side] = True
                restored[t, side] = True
    return dict(
        wearer_box=b,
        wearer_score=q,
        wearer_valid=v,
        filled=restored,
        state=x["state"],
        slot=x["slot"],
    )


def regions(obs, dense):
    # Query the same detector at the two dense wearer centers as well as its generic regions.
    b = np.clip(dense["box"].astype("f"), 0, 1)
    q = dense["prob"].astype("f")
    q = q * ((b[..., 2:] - b[..., :2]).min(-1) > 0.008)
    n = len(b)
    r = dict(
        box=np.concatenate([obs["box"], b], 1),
        prob=np.concatenate(
            [obs["prob"], q[:, :, None] * np.eye(2, dtype="f")[None]], 1
        ),
    )
    # No borrowed output from another model. The feature on a dense proposal is the
    # matched local feature if one exists. It is zero for a genuinely missing region.
    iou = (
        overlap(b[:, :, None], obs["box"][:, None]) * (obs["prob"].max(-1) > 0)[:, None]
    )
    idx = iou.argmax(-1)
    for k in ("visual", "silhouette"):
        local = obs[k][np.arange(n)[:, None], idx].astype("f")
        r[k] = np.concatenate([obs[k], local * iou.max(-1)[..., None]], 1)
    return encode_features(r)


class RegionDecoder(Identity):
    def __init__(self):
        super().__init__(80)
        # Residual update to the shared detector's pooled fine and coarse feature maps.
        self.adapt = nn.Sequential(
            nn.Linear(960, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 960, bias=False),
        )
        nn.init.zeros_(self.adapt[-1].weight)
        self.detector = nn.Sequential(
            layer(960 + 23, 80), nn.Dropout(0.1), nn.Linear(80, 7)
        )
        self.context = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 123))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.det = None

    def forward(self, geo, visual, active):
        v = visual + self.adapt(visual)
        self.det = self.detector(torch.cat([v, geo[:, :, 0, :, :23]], -1))
        # The region loss and the two persistent slots backpropagate into the same adapter.
        extra = self.context(self.det).unsqueeze(2)
        return super().forward(geo + extra, v, active)


def choose(z, continuity=True):
    raw = z["post"] * z["active"][:, None]
    n, s, k = raw.shape
    b = z["alt"]
    support = np.zeros_like(raw)
    for dt in (-1, 1):
        i = np.arange(n) + dt
        mask = (i >= 0) & (i < n)
        i = i.clip(0, n - 1)
        ov = overlap(b[:, :, :, None], b[i, :, None])
        support += 0.5 * (ov * raw[i, :, None]).max(-1) * mask[:, None, None]
    q = np.where(z["active"][:, None], raw + 0.36 * (1 - raw) * support, 0)
    # Exclusive decoding including two null slots and conflicts across pyramid scales.
    r = np.pad(q, ((0, 0), (0, 0), (0, 1)), constant_values=0.002)
    reward = r[:, 0, :, None] + r[:, 1, None, :]
    conflict = overlap(b[:, 0, :, None], b[:, 1, None])
    reward[:, :k, :k] -= 5 * ((conflict > 0.74) | np.eye(k, dtype=bool)[None])
    if continuity and n > 1:
        # Joint Viterbi scan over the top assignments, preferring continued tracks.
        reward = reward.reshape(n, -1)
        top = np.argsort(-reward, axis=1)[:, :12]
        score = np.take_along_axis(reward, top, axis=1)
        ids = np.stack([top // (k + 1), top % (k + 1)], -1)
        bb = np.pad(b, ((0, 0), (0, 0), (0, 1), (0, 0)))[
            np.arange(n)[:, None, None], np.arange(2), ids
        ]
        affinity = overlap(bb[:-1, :, None], bb[1:, None])
        switched = overlap(bb[:-1, :, None], bb[1:, None, :, ::-1])
        w = (affinity - 0.65 * switched).sum(-1) * 0.095
        prev = []
        for t in range(1, n):
            path = score[t - 1, :, None] + w[t - 1]
            prev.append(path.argmax(0))
            score[t] += path.max(0)
        ix = [score[-1].argmax()]
        for p in prev[::-1]:
            ix.append(p[ix[-1]])
        idx = top[np.arange(n), ix[::-1]]
    else:
        idx = reward.reshape(n, -1).argmax(-1)
    ids = np.stack([idx // (k + 1), idx % (k + 1)], 1)
    ix = (np.arange(n)[:, None], np.arange(2)[None], ids.clip(max=k - 1))
    return dict(
        box=z["box"][ix],
        alt=b[ix],
        score=np.where(ids < k, q[ix], 0.0),
        slot=ids,
        state=z["state"],
    )


def predict(net, obs, dense, policy):
    threshold, correction, gap, cont, slope, bias = policy
    d = choose(estimate(net, regions(obs, dense)), bool(cont))
    p = finish(d, threshold, correction, int(gap))
    p["precalibration"] = p["wearer_score"]
    p["wearer_score"] = calibrated(p["wearer_score"], slope, bias)
    return p


def calibrated(q, slope, bias):
    q = q.astype("d").clip(1e-12, 1 - 1e-12)
    return 1 / (1 + np.exp(-np.clip(slope * np.log(q / (1 - q)) + bias, -40, 40)))
