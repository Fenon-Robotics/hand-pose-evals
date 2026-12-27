"""Camera calibration, projection and pose correction."""

import numpy as np


def project(x, k):
    h = x @ k.T
    return h[..., :2] / np.maximum(h[..., 2:], 1e-8)


def boxes(xy, margin=0.15):
    lo = xy.min(-2)
    hi = xy.max(-2)
    pad = margin * (hi - lo)
    return np.concatenate((lo - pad, hi + pad), -1)


def optical(d):
    k = d["K"]
    size = d["size"]
    return np.r_[np.log(np.diag(k)[:2] / size), k[:2, 2] / size]


def local(x):
    c = x[..., 2:, :].mean(-2)
    return c, x - c[..., None, :]


def ray(c):
    return c[..., :2] / c[..., 2:].clip(0.025)


def features(x, right, k, xy):
    c, r = local(x)
    sign = np.where(right, -1.0, 1.0)
    z = c[..., 2].clip(0.05, 2)
    u, v = np.moveaxis(ray(c), -1, 0)
    palm = np.linalg.norm(r[..., [5, 9, 13, 17], :] - r[..., :1, :], axis=-1).mean(-1)
    err = (xy - project(x, k)) / np.diag(k)[:2]
    h = np.stack(
        [
            z * 3,
            np.log(z),
            sign,
            u * sign * 3,
            v * 3,
            (palm - 0.085) * 60,
            (u**2 + v**2) * 3,
            r[..., 2].std(-1) * 20,
            err[..., 0].mean(-1) * sign * 60,
            err[..., 1].mean(-1) * 60,
        ],
        -1,
    )
    h = np.concatenate(
        [
            np.ones_like(h[..., :1]) * 5,
            h,
            r[..., [0, 5, 9, 13, 17], :].reshape(*right.shape, 15) * 9,
        ],
        -1,
    )
    return h.clip(-5, 5)


def offsets(d, p):
    x = d["xyz"].astype(float)
    c, y = local(x)
    sign = np.where(d["right"], -1.0, 1.0)
    feats = features(x, d["right"], d["K"], d["head_xy"])
    shift = feats @ p["position"]
    shift[..., 0] *= sign
    joints = np.einsum("...ac,ab->...bc", y, p["shape"])
    joints -= joints[..., 2:, :].mean(-2, keepdims=True)
    return shift, joints


def apply(d, params):
    x = d["xyz"].astype(float)
    cam = optical(d)
    center, rel = local(x)
    delta = 0.0
    dz = 0.0
    dr = 0.0
    pix = 0.0
    smooth = 0.0
    for p in params:
        distance = np.linalg.norm(cam - p["center"])
        # Smooth radial basis, with flat support within the calibration rig's variation.
        phi = np.exp(-0.5 * (max(0, distance - 0.065) / 0.035) ** 2)
        if phi < 1e-6:
            continue
        ray_gain, z_gain, shape_gain, pix_gain, lowpass = p["gain"]
        m, joints = offsets(d, p)
        delta += phi * m[..., :2].clip(-0.04, 0.04) * ray_gain
        dz += phi * (p["bias"][2] + z_gain * m[..., 2:].clip(-0.24, 0.24))
        dr += phi * joints.clip(-0.024, 0.024) * shape_gain
        pix += phi * pix_gain
        smooth += phi * lowpass
    xyz = x.copy()
    if not np.isscalar(delta):
        xyz[..., :2] += (delta * center[..., 2:])[..., None, :]
    xyz += dr
    if pix:
        error = (d["head_xy"] - project(x, d["K"])).clip(-20, 20) / np.diag(d["K"])[:2]
        xyz[..., :2] += pix * error * xyz[..., 2:]
    if not np.isscalar(dz):
        xyz *= np.exp(dz[..., None])
    v = d["valid"] & (xyz[..., 2] > 0.01).all(-1)
    if smooth > 0 and len(x) > 2 and d["fps"] > 8:
        # Only smooth after assignment to the same anatomical slot.
        change = (xyz[:-2] + xyz[2:]) * 0.5 - xyz[1:-1]
        ok = (v[1:-1] & v[:-2] & v[2:])[..., None, None]
        xyz[1:-1] += (
            smooth * ok * change / (1 + (change**2).sum(-1, keepdims=True) / 0.00015)
        )
    return dict(d, xyz=np.where(v[..., None, None], xyz, 0.0), valid=v)


def descriptors(p):
    x = p["xyz"]
    c, r = local(x)
    k = p["K"]
    uv = project(x, k)
    span = np.ptp(uv, axis=2).max(-1).clip(2)
    v = p["valid"]
    diff = np.linalg.norm(uv - p["head_xy"], axis=-1) / span[..., None]
    scale = np.linalg.norm(x[..., [5, 9, 13, 17], :] - x[..., :1, :], axis=-1).mean(-1)
    z = c[..., 2].clip(0.05, 2.0)
    sp = np.ptp(uv, axis=2).clip(1.0)
    edges = np.minimum(uv, p["size"] - uv).min((2, 3)) / span
    detection = p["score"].clip(0.001, 0.999)
    motion = np.zeros_like(z)
    if len(x) > 2 and p["fps"] >= 8:
        motion[1:-1] = np.linalg.norm(np.diff(x, axis=0, n=2), axis=-1).mean(-1)
        motion[1:-1] *= v[2:] & v[:-2]
        motion[[0, -1]] = motion[[1, -2]]
    shape = np.linalg.norm(r, axis=-1)
    gap = np.linalg.norm(c - c[:, ::-1], axis=-1)
    return np.stack(
        [
            np.ones_like(z) * 2,
            np.log(detection / (1 - detection)),
            np.abs(0.9 - detection) * 5,
            diff.mean(-1) * 20,
            diff.max(-1) * 6,
            diff.std(-1) * 20,
            shape.mean(-1) * 20,
            (z - 0.5) * 4,
            (scale - 0.08) * 45,
            np.log(sp[..., 0] / sp[..., 1]),
            edges,
            np.abs(np.log(sp[..., 0] / sp[..., 1])),
            np.log(span / p["size"][0]),
            np.minimum(1.0, gap * 5),
            motion * 40,
            np.abs(scale - 0.085) * 60,
            np.abs(uv.mean(2) - p["size"] * 0.5).max(-1) / span,
        ],
        -1,
    ).clip(-4, 4)


def update(p, beta):
    if not np.any(beta):
        return p
    conf = p["score"].clip(1.0e-5, 1 - 1.0e-5)
    logodds = np.log(conf / (1 - conf)) + (descriptors(p) @ beta).clip(-6, 6)
    return dict(
        p, score=np.where(p["valid"], 0.051 + 0.949 / (1 + np.exp(-logodds)), 0.0)
    )


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-6)


def frame(x, side):
    # Orthogonal palm basis with chirality normalization.
    u = unit(x[..., 5, :] - x[..., 17, :])
    v = unit(x[..., 9, :] - x[..., 0, :])
    n = unit(np.cross(u, v))
    return np.stack([u, np.cross(n, u), n * np.where(side[..., None], -1.0, 1.0)], -1)


def shape_basis(p):
    x = p["xyz"]
    c, r = local(x)
    basis = frame(x, p["right"])
    y = r @ basis
    size = (
        np.linalg.norm(x[..., [5, 9, 13, 17], :] - x[..., :1, :], axis=-1)
        .mean(-1)
        .clip(0.04, 0.15)
    )
    scaled = y / size[..., None, None]
    features = np.concatenate(
        [np.ones_like(size[..., None]) * 3, scaled.reshape(*size.shape, 63)], -1
    )
    return features.clip(-2.0, 2.0), basis, size


def apply_shape(p, coef):
    if not np.any(coef):
        return p
    features, b, size = shape_basis(p)
    x = p["xyz"]
    offset = (features @ coef).reshape(x.shape) @ b.swapaxes(-1, -2)
    offset -= offset[..., 2:, :].mean(-2, keepdims=True)
    x = x + (offset * size[..., None, None]).clip(-0.012, 0.012)
    return dict(
        p,
        xyz=np.where(
            (p["valid"] & (x[..., 2] > 0.01).all(-1))[..., None, None], x, p["xyz"]
        ),
    )
