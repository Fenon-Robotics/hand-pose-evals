"""Robust FAH view voting, scale-free joint calibration and detection quality estimation."""

from pathlib import Path
import numpy as np
from blend import check_pair
from fusion import regularize
from tracks import project, PALM
from rig_refine import correct
from tracking_v2 import surface_bounds
from tracks import boxes


def agree(a, b):
    return np.median(np.linalg.norm(a - b, axis=-1), axis=-1)


def gather(p, raw, views):
    check_pair(p, raw)
    check_pair(p, views)

    def stack(key):
        return np.stack([raw[key], views["mirror_" + key], views["turn_" + key]], 2)

    x = stack("xyz").astype(float)
    valid = stack("valid")
    score = np.clip(stack("score").astype(float), 0, 1) * valid
    xy = project(x, p["K"])
    span = np.maximum(2, np.ptp(xy, axis=3).max(-1))
    gap = agree(xy[:, :, :, None], xy[:, :, None, :]) / np.sqrt(
        span[:, :, :, None] * span[:, :, None, :]
    )
    depth = x[..., 2:, 2].mean(-1)
    dz = np.abs(depth[:, :, :, None] - depth[:, :, None, :])
    ok = (gap < 0.30) & (dz < 0.20) & valid[:, :, :, None] & valid[:, :, None, :]
    sim = ok / (1 + (gap / 0.17) ** 2 + (dz / 0.14) ** 2)
    trust = (0.20 + score) * valid * np.array([1.25, 1, 0.9])
    votes = (sim * trust[:, :, None, :]).sum(3)
    best = np.argmax(votes, 2)
    anchor = np.take_along_axis(sim, best[..., None, None], axis=2)[:, :, 0]
    wt = trust * anchor
    wt /= np.maximum(1.0e-9, wt.sum(-1, keepdims=True))
    # Combining in ray/depth coordinates avoids perspective bias.
    ray = xy + 0.25 * np.clip(stack("head_xy") - xy, -16, 16)
    image = np.einsum("tsv,tsvjk->tsjk", wt, ray)
    z = np.einsum("tsv,tsvj->tsj", wt, x[..., 2])
    X = np.concatenate(
        [((image - p["K"][:2, 2]) / np.diag(p["K"])[:2]) * z[..., None], z[..., None]],
        axis=-1,
    )
    active = anchor > 0
    num = active.sum(2)
    conf = (wt * score).sum(2)
    # No solitary rotated view can open a new track.
    usable = (valid[:, :, 0] & (active[:, :, 0] | (num >= 2))) | (
        (num >= 2) & (conf >= 0.48)
    )
    dupe = agree(image, image[:, ::-1]) < 0.25 * np.maximum(
        1, np.ptp(image, axis=2).max(-1)
    )
    usable &= ~(dupe & ~valid[:, :, 0] & valid[:, ::-1, 0])
    obs = dict(
        p,
        xyz=X * float(p["metric_scale"]),
        valid=usable,
        recovered=np.zeros_like(usable),
    )
    with np.load("rig_refine.npz") as rig:
        q = correct(obs, rig)
    # Forward evidence is retained when the other views have no consensus.
    use = usable & (num >= 2)
    v = p["valid"] | use
    coord = np.where(use[..., None, None], q, p["xyz"])
    coord = regularize(coord, v, p["frame_ids"], float(p["fps"]))
    ratio = 0.70 * np.where(active[:, :, 0], 1.0, 0.0) + 0.3
    f = np.where(p["valid"], np.where(use, 0.68 * ratio, 0.0), 1.0)
    coord = p["xyz"] + f[..., None, None] * (coord - p["xyz"])
    # Per-view disagreement and instability inform ranking independent of pose.
    aux = dict(conf=conf, num=num, agreement=anchor.sum(2), sources=score, changed=use)
    return (
        dict(p, xyz=coord, valid=v, recovered=p["recovered"] | (v & ~p["valid"])),
        aux,
    )


def normalized(x):
    y = x - x[..., 2:, :].mean(axis=-2, keepdims=True)
    radius = np.sqrt(np.mean(np.sum(y[..., 2:, :] ** 2, -1), -1))
    return y / np.maximum(0.005, radius[..., None, None]), radius


def align(src, tgt):
    # Map each centered ground truth into its prediction frame via proper rotation.
    u, s, vh = np.linalg.svd(src[:, 2:].transpose(0, 2, 1) @ tgt[:, 2:])
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
    return src @ (u @ vh)


def fit_shape(x, g, weights):
    y, _ = normalized(x)
    target, _ = normalized(g)
    beta = np.zeros((21, 21))
    X = y.transpose(0, 2, 1).reshape(-1, 21)
    for _ in range(6):
        b = y + np.einsum("nac,ab->nbc", y, beta)
        diff = align(target, b) - y
        delta = diff.transpose(0, 2, 1).reshape(-1, 21)
        err = np.linalg.norm(delta - X @ beta, axis=1).reshape(-1, 3)
        w = weights / np.sqrt(1 + np.mean(err**2, axis=1) / 0.32**2)
        rhs = X.T * np.repeat(w, 3)
        beta = np.linalg.solve(rhs @ X + 0.65 * np.eye(21), rhs @ delta)
        beta -= beta[:, 2:].mean(1, keepdims=True)
    return beta


def adjust_shape(x, beta, alpha):
    y = x - x[..., 2:, :].mean(axis=-2, keepdims=True)
    d = np.einsum("...ac,ab->...bc", y, beta)
    z = y + alpha * d
    a = normalized(y)[1]
    b = normalized(z)[1]
    out = x - y + z * (a / np.maximum(0.005, b))[..., None, None]
    return np.where((out[..., 2] > 0.025).all(-1)[..., None, None], out, x)


def features(q, aux):
    x = q["xyz"]
    y = project(x, q["K"])
    v = q["valid"]
    span = np.ptp(y, axis=2)
    side = np.maximum(span.max(-1), 1)
    visible = ((y >= 0) & (y < q["size"])).all(-1).mean(2)
    palm = y[:, :, PALM].mean(2)
    radius = normalized(x)[1]
    jitter = np.zeros_like(side)
    if len(v) > 2:
        jitter[1:-1] = np.linalg.norm(np.diff(palm, 2, axis=0), axis=-1) / side[1:-1]
    frac = aux["num"] / 3
    conf = aux["conf"]
    extended = np.linalg.norm(x[:, :, 12] - x[:, :, 0], axis=-1) / np.maximum(
        radius, 0.01
    )
    feats = np.stack(
        [
            q["score"],
            frac,
            conf,
            aux["agreement"] / 3,
            *aux["sources"].transpose(2, 0, 1),
            visible,
            np.minimum(1, jitter),
            span.min(-1) / side,
            extended / 4,
            np.minimum(1, side / q["size"][1]),
            np.clip((radius - 0.05) / 0.03, -2, 2),
            np.clip((x[:, :, 2:, 2].mean(2) - 0.8) / 0.3, -2, 2),
        ],
        -1,
    )
    return np.concatenate(
        [
            feats,
            np.broadcast_to(
                (feats * v[..., None]).sum(0) / np.maximum(v.sum(0)[:, None], 1),
                feats.shape,
            ),
        ],
        -1,
    )


def consistency(q, raw, views):
    # Require localization in two of the three separate predictions.
    y = project(q["xyz"], q["K"])
    span = np.maximum(1, np.ptp(y, axis=2).max(-1))
    errors = []
    for prefix, source in (("", raw), ("mirror_", views), ("turn_", views)):
        d = agree(source[prefix + "head_xy"], y) / span
        errors.append(np.where(source[prefix + "valid"], np.minimum(0.4, d), 0.4))
    return np.exp(-np.median(errors, axis=0) / 0.10)


def predict(p, raw, views, params):
    q, a = gather(p, raw, views)
    q["xyz"] = adjust_shape(q["xyz"], params["beta"], float(params["shape_gain"]))
    Z = (features(q, a) - params["center"]) / params["spread"]
    logit = np.clip(Z, -3, 3) @ params["coef"] + params["bias"]
    model = 1 / (1 + np.exp(-np.clip(logit, -20, 20)))
    simple = (q["score"] + a["conf"] + a["agreement"] / 3) / 3
    simple = 0.5 * (simple + consistency(q, raw, views))
    gain = float(params["rank_gain"])
    score = gain * model + (1 - gain) * simple
    filtered = stabilize(q["xyz"], q["valid"], q["frame_ids"], float(q["fps"]))
    q["xyz"] = 0.5 * (q["xyz"] + filtered)
    xy = project(q["xyz"], q["K"])
    return dict(
        q,
        xy=xy,
        box=boxes(xy, 0),
        surface_box=surface_bounds(q["xyz"], q["K"], q["valid"]),
        score=np.where(q["valid"], score, 0.0),
        view_confidence=a["conf"],
        view_agreement=a["agreement"],
        view_update=a["changed"],
    )


def simulate(raw):
    # Recreate the external branch without needing unrelated image networks for training.
    from fusion import camera_scale
    from model import refine
    from tracking_v2 import rank

    with np.load("fah_residual.npz") as w:
        p = refine(raw, w)
    with np.load("external_scale.npz") as w:
        scale = camera_scale(p["K"], p["size"], w)
    x = regularize(p["xyz"], p["valid"], p["frame_ids"], float(p["fps"]))
    q = dict(p, xyz=x * scale, metric_scale=scale, video_sha256=raw["video_sha256"])
    with np.load("rig_refine.npz") as w:
        x = correct(q, w)
    delta = raw["head_xy"] - project(p["xyz"], p["K"])
    x[..., :2] += (
        0.25
        * np.clip(delta / np.diag(p["K"])[:2] * x[..., 2:], -0.018, 0.018)
        * p["valid"][..., None, None]
    )
    q["xyz"] = regularize(x, p["valid"], p["frame_ids"], float(p["fps"]))
    q["xy"] = project(q["xyz"], q["K"])
    q["score"] = rank(q)
    return q


def margin_diagnostic(q, raw, views):
    """Exploratory confidence ranking. Selected after the pilot, never used in the main model."""
    y = q["xy"]
    span = np.maximum(1, np.ptp(y, axis=2).max(-1))
    margin = np.minimum(y, q["size"] - y).min((2, 3)) / span
    disp = agree(raw["head_xy"], project(raw["xyz"], q["K"])) / span
    ext = np.linalg.norm(q["xyz"][:, :, 0] - q["xyz"][:, :, 12], axis=2) / 0.2
    score = (
        q["view_confidence"]
        + 0.5 * np.clip(margin, 0, 2)
        - np.minimum(0.2, disp)
        + 0.2 * ext
    )
    return dict(q, score=np.where(q["valid"], 1 / (1 + np.exp(-score)), 0.0))


def stabilize(x, valid, ids, fps):
    # Offline local linear regression, robust to fast motion and short-lived outliers.
    flat = x.transpose(1, 0, 2, 3)
    output = x.copy()
    for s in range(2):
        for i in np.flatnonzero(valid[:, s]):
            dt = (ids.astype(float) - ids[i]) / float(fps)
            keep = (np.abs(dt) <= 0.15) & valid[:, s]
            js = np.flatnonzero(keep)
            # Require two-sided support and continuous visibility.
            js = js[np.array([valid[min(i, j) : max(i, j) + 1, s].all() for j in js])]
            if js.min() == i or js.max() == i:
                continue
            pts = flat[s, js]
            gap = np.linalg.norm(pts[:, 0] - flat[s, i, 0], axis=1)
            u = dt[js] / 0.07
            prior = np.exp(-0.5 * u**2) / (1 + (gap / (0.06 + 0.06 * np.abs(u))) ** 4)
            A = np.stack([np.ones_like(u), u], 1)
            weights = prior
            for _ in range(3):
                H = A.T * weights
                coefs = np.linalg.solve(
                    H @ A + np.diag([0.0, 1.0e-7]), H @ pts.reshape(len(js), -1)
                )
                resid = np.median(
                    np.linalg.norm((A @ coefs).reshape(pts.shape) - pts, axis=-1),
                    axis=1,
                )
                weights = prior / np.sqrt(1 + (resid / 0.012) ** 2)
            delta = coefs[0].reshape(21, 3) - x[i, s]
            output[i, s] += delta / (
                1 + (np.linalg.norm(delta, axis=1).mean() / 0.035) ** 2
            )
    return output
