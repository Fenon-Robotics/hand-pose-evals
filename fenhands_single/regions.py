"""Full-frame proposals and same-backbone keypoint reads."""

import numpy as np
import torch
import cv2
from torch.nn import functional as F
from .model import overlap
from .geometry import boxes


def pad(a, S):
    h, w = a.shape[:2]
    scale = S / max(h, w)
    x, y = round(w * scale), round(h * scale)
    a = cv2.resize(a, (x, y), interpolation=cv2.INTER_LINEAR)
    l, t = (S - x) // 2, (S - y) // 2
    return cv2.copyMakeBorder(
        a, t, S - y - t, l, S - x - l, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    ), [l, t, x, y]


@torch.no_grad()
def batch(model, images, S):
    from torchvision.ops import batched_nms

    img, shape = zip(*(pad(x, S) for x in images))
    a = torch.as_tensor(np.stack(img), device="cuda").permute(0, 3, 1, 2).half() / 255
    sh = torch.tensor(shape, device="cuda").float()
    n = len(img)
    keep = {}
    for m in model.layers:
        arg = [
            a if j == -1 else keep[j] for j in ([m.f] if isinstance(m.f, int) else m.f)
        ]
        a = m(arg[0] if isinstance(m.f, int) else arg)
        if m.i in model.save:
            keep[m.i] = a
    out, proto = a
    pred = out.transpose(1, 2).float()
    wh = pred[:, :, 2:4]
    rect = torch.cat([pred[:, :, :2] - wh / 2, pred[:, :, :2] + wh / 2], -1)
    score = pred[:, :, 4:6].amax(-1)
    q, c = score.topk(96)
    t = torch.arange(n, device="cuda")[:, None]
    b = rect[t, c]
    ids = batched_nms(b.reshape(-1, 4), q.flatten(), t.expand_as(c).flatten(), 0.64)
    index = torch.zeros_like(q).flatten()
    index[ids] = q.flatten()[ids]
    val, loc = index.view(n, -1).topk(7)
    loc = c.gather(1, loc)
    rb = rect[t, loc]
    r = pred[t, loc]
    size = sh[:, None, 2:]
    xy = sh[:, None, :2]
    box = ((rb - xy.repeat(1, 1, 2)) / size.repeat(1, 1, 2)).clamp(0, 1)
    good = (val > 0.002) & ((box[:, :, 2:] - box[:, :, :2]).amin(-1) > 0.008)
    prob = torch.where(good[..., None], r[:, :, 4:6], 0.0)
    center = r[:, :, :2]
    span = r[:, :, 2:4].amax(-1, keepdim=True).clamp_min(8)
    v, u = torch.meshgrid(
        torch.linspace(-0.7, 0.7, 10, device="cuda"),
        torch.linspace(-0.7, 0.7, 10, device="cuda"),
        indexing="ij",
    )
    points = (
        center[:, :, None, :]
        + torch.stack([u, v], -1).reshape(1, 1, -1, 2) * span[:, :, None]
    )
    sampled = F.grid_sample(proto.float(), 2 * points / S - 1, align_corners=False)
    mask = (sampled * r[:, :, 6:].permute(0, 2, 1)[..., None]).sum(1).sigmoid()

    # Pool at the hand and across the adjacent arm and object context.
    def maps(layer):
        positions = torch.tensor(
            [[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0]], device="cuda", dtype=torch.float
        )
        points = center[:, :, None, :] + positions * span[:, :, None]
        return F.grid_sample(
            keep[layer].float(), 2 * points / S - 1, align_corners=False
        ).permute(0, 2, 3, 1)

    p = maps(15)
    emb = torch.cat(
        [
            p[:, :, 0],
            p[:, :, 1] - p[:, :, 2],
            p[:, :, 3] - p[:, :, 4],
            maps(18)[:, :, 0],
        ],
        -1,
    )
    emb = F.normalize(emb, dim=-1) * 20.0
    return [x.cpu().numpy() for x in [box, prob, mask.half(), emb.half()]]


def encode(net, rgb, size=576):
    blocks = [batch(net, rgb[i : i + 16], size) for i in range(0, len(rgb), 16)]
    return dict(
        zip(["box", "prob", "silhouette", "visual"], map(np.concatenate, zip(*blocks)))
    )


@torch.no_grad()
def crops(est, bgr, k, rect, side, frame):
    from fah.estimator import flip_boxes

    h, w = bgr[0].shape[:2]
    k = np.asarray(k, dtype="f")
    mirrored = k.copy()
    mirrored[0, 2] = w - 1 - mirrored[0, 2]
    rect = rect.astype("f").clip(0, np.array([w - 1, h - 1, w - 1, h - 1], dtype="f"))
    inside = np.where(side[:, None], rect, flip_boxes(rect, w))
    # Use a distinct image for every crop. The upstream GPU frame cache assumes one image.
    assert not est.persp_crop and not est.refine_box_iters
    est.gpu_crop = False
    est.fast_batch = False
    result = []
    for start in range(0, len(rect), 12):
        i = slice(start, start + 12)
        items = [
            (bgr[t], b, k if s else mirrored, not s)
            for t, b, s in zip(frame[i], inside[i], side[i])
        ]
        z = est._run_crops(items)
        result.extend(
            est._results(z, rect[i], inside[i], side[i], np.ones(len(items)), k, h, w)
        )
    assert len(rect) == len(result)
    return result


def finish(est, cam, bgr, p, feedback=0.5):
    t, s = np.where(p["wearer_valid"])
    rect = p["wearer_box"][t, s]
    hands = crops(est, bgr, cam["K"], rect, s.astype(bool), t)
    dims = (*p["wearer_valid"].shape, 21)
    xy = np.zeros((*dims, 2), "f")
    xyz = np.zeros((*dims, 3), "f")
    verify = np.zeros((*dims[:2], 2), "f")
    for i, j, h in zip(t, s, hands, strict=True):
        xy[i, j] = h["keypoints_2d"]
        xyz[i, j] = h["keypoints_3d"]
        verify[i, j] = [h.get("presence", 1), h.get("side_score", 1)]
    assert np.isfinite(xy).all() and np.isfinite(xyz).all()
    loc = boxes(xy, 0.13)
    initial = p["wearer_box"]
    use = (overlap(initial, loc) >= 0.3) & p["wearer_valid"]
    box = np.where(use[..., None], (1 - feedback) * initial + feedback * loc, initial)
    return dict(
        p, wearer_box=box, initial_box=initial, wearer_xy=xy, xyz=xyz, verify=verify
    )
