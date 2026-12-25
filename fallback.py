"""Full-frame hand proposals when wearer tracking has little support."""

import numpy as np


def place(local, px, k):
    """Fit metric translation to normalized image rays using Huber IRLS."""
    uv = (px - k[:2, 2]) / np.diag(k)[:2]
    a = np.empty((21, 2, 3))
    a[:, :, :2] = np.eye(2)
    a[:, :, 2] = -uv
    rhs = uv * local[:, 2:] - local[:, :2]
    weights = np.ones((21, 1))
    for _ in range(4):
        t = np.linalg.lstsq(
            (a * weights[:, :, None]).reshape(-1, 3),
            (rhs * weights).ravel(),
            rcond=None,
        )[0]
        residual = np.linalg.norm(a @ t - rhs, axis=1)
        weights = np.sqrt(np.minimum(1, 0.008 / np.maximum(residual, 1e-9)))[:, None]
    return local + t, np.median(residual)


def proposals(video, k):
    import mediapipe as mp

    n, h, w = video.shape[:3]
    xyz = np.zeros((n, 2, 21, 3))
    score = np.zeros((n, 2))
    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.45,
    ) as hands:
        for i, frame in enumerate(video):
            result = hands.process(frame)
            if not result.multi_hand_landmarks:
                continue
            for side, points, local in zip(
                result.multi_handedness,
                result.multi_hand_landmarks,
                result.multi_hand_world_landmarks,
            ):
                label = side.classification[0]
                # MediaPipe assumes mirrored input. Our images are unmirrored.
                s = int(label.label == "Left")
                px = np.array([[p.x * w, p.y * h] for p in points.landmark])
                coords = np.array([[p.x, p.y, p.z] for p in local.landmark])
                x, err = place(coords, px, k)
                conf = label.score * np.exp(-err / 0.015)
                if (
                    conf > max(0.25, score[i, s])
                    and (x[:, 2] > 0.04).all()
                    and x[0, 2] < 4
                ):
                    score[i, s], xyz[i, s] = conf, x
    return xyz, score


def augment(raw, video):
    """Allow new claims only for low-coverage clips, never replace an existing track."""
    backup = np.zeros_like(raw["valid"])
    if raw["valid"].sum() < 0.7 * len(video):
        x, s = proposals(video, raw["K"])
        ok = (s > 0) & ~raw["valid"]
        # Avoid duplicates and unstable isolated claims.
        other = raw["xyz"][:, ::-1, 0]
        dist = np.linalg.norm(x[:, :, 0] - other, axis=-1)
        ok &= (~raw["valid"][:, ::-1]) | (dist > 0.06)
        neighbors = np.linalg.norm(np.diff(x[:, :, 0], axis=0), axis=-1) < 0.14
        linked = neighbors & ok[1:] & ok[:-1]
        backup = ok & (
            np.pad(linked, ((1, 0), (0, 0))) | np.pad(linked, ((0, 1), (0, 0)))
        )
        return {
            "backup": backup,
            "backup_xyz": np.where(backup[..., None, None], x, 0),
            "backup_score": np.where(backup, s, 0),
        }
    return {"backup": backup}


def merge(p):
    fill = p.get("backup", np.zeros_like(p["valid"]))
    x = p["xyz"].astype(float)
    score = p["score"].copy()
    if fill.any():
        x[fill] = p["backup_xyz"][fill]
        score[fill] = p["backup_score"][fill]
    return x, p["valid"] | fill, score, fill
