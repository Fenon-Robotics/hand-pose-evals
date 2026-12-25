"""Subject-cross-fitted camera-space correction on the external FAH branch."""

from pathlib import Path
import numpy as np
from blend import check_pair
from tracks import project
from model import camera
from score import procrustes
from fusion import camera_scale


def local(x):
    c = x[..., 2:, :].mean(-2)
    return c, x - c[..., None, :]


def features(x, k, size):
    # Saturate pose features outside the normal training volume. Soft lookup by
    # intrinsics allows two differently calibrated rigs of similar FOV to differ.
    c, y = local(x)
    z = np.maximum(c[..., 2:], 0.25)
    ray = c[..., :2] / z
    length = np.linalg.norm(y[..., [5, 9, 13, 17], :] - y[..., 0:1, :], axis=-1).mean(
        -1, keepdims=True
    )
    u = ray[..., 0:1]
    v = ray[..., 1:]
    vec = np.concatenate(
        [
            np.ones_like(z) * 3,
            (z - 0.60) / 0.12,
            u / 0.2,
            v / 0.2,
            (length - 0.085) / 0.008,
            (u * u + v * v) / 0.06,
        ],
        -1,
    )
    optic = np.r_[camera(k, size), k[:2, 2] / size]
    return np.clip(vec, -3, 3), optic


def coefficients(A, Y, weights, lam, cutoff):
    w = weights
    for _ in range(6):
        rhs = A.T * w
        beta = np.linalg.solve(rhs @ A + lam * np.eye(A.shape[1]), rhs @ Y)
        error = np.linalg.norm(Y - A @ beta, axis=1)
        w = weights / np.sqrt(1 + (error / cutoff) ** 2)
    return beta


def design(X, optics, centers):
    radial = np.exp(-0.5 * (((optics[..., None, :] - centers) / 0.009) ** 2).sum(-1))
    return np.concatenate([X, radial * 1.6], axis=-1)


def fit(data):
    poses, truth, features_, cams, weights = map(np.concatenate, zip(*data))
    c, y = local(poses)
    target, t = local(truth)
    centers = np.unique(cams, axis=0)
    A = design(features_, cams, centers)
    # Predict changes in normalized ray and log metric scale separately.
    ray = target[:, :2] / target[:, 2:] - c[:, :2] / c[:, 2:]
    factor = target[:, 2:] / c[:, 2:]
    xy = coefficients(A, ray, weights, 18, 0.012)
    depth = coefficients(A, np.log(factor / 1.3), weights, 35, 0.10)
    # Coordinate-shared linear landmark map commutes with all rotations and reflections.
    X = y.transpose(0, 2, 1).reshape(-1, 21)
    delta = (t / factor[..., None] - y).transpose(0, 2, 1).reshape(-1, 21)
    shape = coefficients(X, delta, np.repeat(weights, 3), 0.002, 0.023)
    return dict(centers=centers, xy=xy, depth=depth, shape=shape)


def apply(x, feat, cam, params, base):
    shape = x.shape
    x = x.reshape(-1, 21, 3)
    c, y = local(x)
    A = design(feat.reshape(-1, feat.shape[-1]), cam.reshape(-1, 4), params["centers"])
    d = np.clip(A @ params["xy"], -0.032, 0.032) * params["gain"][0]
    scale = 1.3 * np.exp(np.clip(A @ params["depth"], -0.24, 0.24))
    z = base + (scale - base) * params["gain"][1]
    dy = np.einsum("nac,ab->nbc", y, params["shape"]) * params["gain"][2]
    dy -= dy[:, 2:].mean(1, keepdims=True)
    c[:, :2] += d * c[:, 2:]
    out = (c[:, None] + y + dy) * z[..., None]
    return out.reshape(shape)


def collect(split):
    path = Path("runs/giga_fit")
    for src in sorted((path / "input" / split / "External").glob("*.ref.npz")):
        name = src.name.removesuffix(".ref.npz")
        with np.load(src) as r, np.load(path / "poses" / split / (name + ".npz")) as p:
            check_pair(r, p)
            x = p["xyz"].astype(float)
            g = r["gt"]
            a = project(x, p["K"])
            b = project(g, p["K"])
            span = np.maximum(1, np.ptp(b, axis=2).max(-1))
            ok = (
                r["mask"]
                & p["valid"]
                & (np.linalg.norm(a[:, :, 0] - b[:, :, 0], axis=-1) < 0.65 * span)
            )
            ok &= np.median(np.linalg.norm(a - b, axis=-1), axis=-1) < 0.38 * span
            ok &= g[:, :, 2:, 2].mean(2) > 0.25
            features_, cam = features(x, p["K"], p["size"])
            n = int(ok.sum())
            yield name, str(p["video_sha256"]), (
                x[ok],
                g[ok],
                features_[ok],
                np.broadcast_to(cam, (n, 4)),
                np.full(n, 1 / max(n, 1)),
            )


def train():
    entries = list(collect("train")) + list(collect("extra"))
    if len(entries) != 36 or len({name.split("-")[0] for name, _, _ in entries}) != 36:
        raise ValueError("incomplete or overlapping subjects")
    rows = [data for name, h, data in entries if len(data[0]) >= 5]
    if len(rows) < 12:
        raise ValueError("too few usable subjects")
    grid = np.linspace(0, 1, 5)
    risk = []
    for i, (x, g, vec, cams, _) in enumerate(rows):
        m = fit(rows[:i] + rows[i + 1 :])
        m["gain"] = np.ones(3)
        u, v = local(g)
        base = np.median(
            [
                np.median(q[:, 2:, 2].mean(1) / p[:, 2:, 2].mean(1))
                for p, q, *_ in rows[:i] + rows[i + 1 :]
            ]
        )
        losses = []
        for alpha in grid:
            m["gain"][:] = alpha
            pred = apply(x, vec, cams, m, base)
            c, _ = local(pred)
            ray = np.linalg.norm(
                (c[:, :2] / c[:, 2:] - u[:, :2] / u[:, 2:]) * u[:, 2:], axis=-1
            )
            depth = np.abs(c[:, 2] - u[:, 2])
            pa = procrustes(pred[:, 2:], g[:, 2:]).mean(1)
            losses.append(
                [
                    np.minimum(ray, 0.045).mean(),
                    np.minimum(depth, 0.16).mean(),
                    np.minimum(pa, 0.015).mean(),
                ]
            )
        risk.append(losses)
    costs = np.mean(risk, axis=0)
    # Prefer conservative changes if estimated differences are small.
    gain = grid[
        (costs + np.array([0.0002, 0.001, 0.00005]) * grid[:, None] ** 2).argmin(0)
    ]
    m = fit(rows)
    print(len(rows), "usable subjects", sum(len(d[0]) for d in rows), "hands")
    print("Ray, depth, PA error by gain (bounded mm)", costs * 1000, "selected", gain)
    np.savez(
        "rig_refine.npz",
        **m,
        gain=gain,
        training_hashes=[h for _, h, _ in entries],
        risk=costs
    )


def correct(pose, params):
    if float(pose["metric_scale"]) == 1:
        return pose["xyz"].copy()
    base = float(pose["metric_scale"])
    x = pose["xyz"] / base
    vec, cam = features(x, pose["K"], pose["size"])
    result = apply(x, vec, np.broadcast_to(cam, (*vec.shape[:-1], 4)), params, base)
    use = pose["valid"] & ~pose["recovered"] & (result[..., 2] > 0.025).all(2)
    return np.where(use[..., None, None], result, pose["xyz"])


if __name__ == "__main__":
    train()
