from __future__ import annotations
from typing import Any
from typing import Iterable
from typing import Sequence
import math
import numpy as np

BODY_SIZE = 224
MIN_FACE_CONTAINMENT = 0.3
FACE_ALIGN_PX = 12
SOFT_FACE_PX = 80.0
SMALL_FACE_PX = 20
MIN_FACE_FRAMES = 3


def contain(face_box: Sequence[float], person_box: Sequence[float]) -> float:
    (x0, y0) = (max(face_box[0], person_box[0]), max(face_box[1], person_box[1]))
    (x1, y1) = (min(face_box[2], person_box[2]), min(face_box[3], person_box[3]))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    face_area = (face_box[2] - face_box[0]) * (face_box[3] - face_box[1])
    return float(inter / face_area) if face_area > 0 else 0.0


def assign_faces_to_persons(
    face_boxes: Sequence[Sequence[float]],
    person_boxes: Sequence[Sequence[float]],
    min_containment: float = MIN_FACE_CONTAINMENT,
) -> list[tuple[int, int, float]]:
    (n_person, n_face) = (len(person_boxes), len(face_boxes))
    if not n_person or not n_face:
        return []
    scores = np.asarray(
        [[contain(face, person) for face in face_boxes] for person in person_boxes],
        dtype=float,
    )
    valid = scores >= float(min_containment)
    augmented = np.concatenate(
        [np.where(valid, scores, -1.0), np.zeros((n_person, n_person), dtype=float)],
        axis=1,
    )
    from scipy.optimize import linear_sum_assignment

    (person_rows, columns) = linear_sum_assignment(-augmented)
    assignments = []
    for person_index, column in zip(person_rows, columns):
        if column < n_face and valid[person_index, column]:
            assignments.append(
                (int(person_index), int(column), float(scores[person_index, column]))
            )
    return sorted(assignments)


def letterbox_body(
    crop: np.ndarray, size: int = BODY_SIZE, pad_value: int = 114
) -> tuple[np.ndarray, dict[str, Any]]:
    if crop is None or crop.ndim < 2 or crop.shape[0] <= 0 or (crop.shape[1] <= 0):
        raise ValueError("body crop must be a non-empty image")
    (height, width) = crop.shape[:2]
    scale = min(size / width, size / height)
    resized_w = min(size, max(1, int(round(width * scale))))
    resized_h = min(size, max(1, int(round(height * scale))))
    import cv2

    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    left = (size - resized_w) // 2
    right = size - resized_w - left
    top = (size - resized_h) // 2
    bottom = size - resized_h - top
    shape = (size, size) if crop.ndim == 2 else (size, size, crop.shape[2])
    canvas = np.full(shape, pad_value, dtype=crop.dtype)
    canvas[top : top + resized_h, left : left + resized_w] = resized
    padding = {
        "top": int(top),
        "bottom": int(bottom),
        "left": int(left),
        "right": int(right),
        "original_shape": [int(height), int(width)],
        "resized_shape": [int(resized_h), int(resized_w)],
        "scale": float(scale),
    }
    return (canvas, padding)


def weight_diagnostics(weights: Iterable[float]) -> dict[str, float | int]:
    w = np.asarray(list(weights), dtype=float)
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be a finite nonnegative vector")
    weight_sum = float(w.sum())
    square_sum = float(w @ w)
    ess = float(weight_sum * weight_sum / square_sum) if square_sum > 0 else 0.0
    return {"n": int(w.size), "weight_sum": weight_sum, "ess": ess}


def weighted_pool(
    embeddings: np.ndarray, weights: Iterable[float]
) -> tuple[np.ndarray | None, dict[str, float | int]]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings must be finite")
    w = np.asarray(list(weights), dtype=float)
    if matrix.shape[0] != w.size:
        raise ValueError("embedding and weight counts differ")
    diagnostics = weight_diagnostics(w)
    if matrix.shape[0] == 0 or diagnostics["weight_sum"] <= 0:
        return (None, diagnostics)
    vector = (matrix * w[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-09:
        return (None, diagnostics)
    return ((vector / norm).astype(np.float32), diagnostics)


def _clip_box(
    box: Sequence[float], width: int, height: int
) -> tuple[int, int, int, int]:
    x0 = int(np.clip(box[0], 0, width))
    y0 = int(np.clip(box[1], 0, height))
    x1 = int(np.clip(box[2], 0, width))
    y1 = int(np.clip(box[3], 0, height))
    return (x0, y0, x1, y1)


def face_coverage(mask, origin_bbox, face_box):
    (x, y) = (max(0, int(face_box[0])), max(0, int(face_box[1])))
    (X, Y) = (math.ceil(face_box[2]), math.ceil(face_box[3]))
    if X <= x or Y <= y:
        return 0.0
    (mx, my, mr, md) = map(int, origin_bbox)
    (left, top, right, bottom) = (max(x, mx), max(y, my), min(X, mr), min(Y, md))
    hits = (
        0
        if left >= right or top >= bottom
        else int(np.count_nonzero(mask[top - my : bottom - my, left - mx : right - mx]))
    )
    return hits / ((X - x) * (Y - y))


def refine_boundaries(frame_differences, seeds, radius=5):
    d = np.asarray(frame_differences, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("Invalid frame differences")
    out = []
    for seed in seeds:
        lo = max(1, int(seed) - radius)
        hi = min(len(d), int(seed) + radius + 1)
        if lo >= hi:
            continue
        out.append(int(lo + np.argmax(d[lo:hi])))
    return sorted(set(out))


def region_assignments(detections, people, regions, frame):
    if not any((regions.is_native(pid) for (pid, _) in people)):
        return (
            assign_faces_to_persons(
                [d["box"] for d in detections], [b for (_, b) in people]
            ),
            [],
        )
    from scipy.optimize import linear_sum_assignment

    (n, k) = (len(people), len(detections))
    if not n or not k:
        return ([], [])
    scores = np.asarray(
        [[contain(d["box"], box) for d in detections] for (pid, box) in people]
    )
    valid = scores >= MIN_FACE_CONTAINMENT
    audit = []
    for i, (pid, _) in enumerate(people):
        if not regions.is_native(pid):
            continue
        region = regions.get(pid, frame)
        for j, d in enumerate(detections):
            coverage = regions.face_coverage(region, d["box"])
            valid[i, j] = valid[i, j] and coverage >= 0.5
            audit.append(
                dict(
                    person_id=pid,
                    face_index=j,
                    region_face_coverage=coverage,
                    eligible=bool(valid[i, j]),
                )
            )
    augmented = np.concatenate(
        [np.where(valid, scores, -1.0), np.zeros((n, n))], axis=1
    )
    (rows, cols) = linear_sum_assignment(-augmented)
    return (
        sorted(
            (
                (int(i), int(j), float(scores[i, j]))
                for (i, j) in zip(rows, cols)
                if j < k and valid[i, j]
            )
        ),
        audit,
    )


def box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def unit_vector(v):
    return v / max(1e-08, np.linalg.norm(v))


def compare_prototypes(a, b):
    return {
        k: float(a[k] @ b[k]) if a[k] is not None and b[k] is not None else None
        for k in ["body", "face"]
    }


def covers_point(mask, point, radius):
    (x, y) = map(lambda v: int(round(v)), point)
    (h, w) = mask.shape
    (x0, x1) = (max(0, x - radius), min(w, x + radius + 1))
    (y0, y1) = (max(0, y - radius), min(h, y + radius + 1))
    if x0 >= x1 or y0 >= y1:
        return False
    (yy, xx) = np.ogrid[y0:y1, x0:x1]
    return bool(
        np.any(mask[y0:y1, x0:x1] & ((xx - x) ** 2 + (yy - y) ** 2 <= radius**2))
    )


def area_evidence(o):
    z = np.load(o["candidate_region_bundle"])
    packed = z["packed"]
    cache = {}
    rows = []
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    for p in o["persons"]:
        fs = sorted(p["frames"], key=int)
        stats = []
        if not fs:
            continue
        for f in [
            fs[i] for i in np.linspace(0, len(fs) - 1, min(5, len(fs))).astype(int)
        ]:
            ent = o.get("candidate_region_index", {}).get(str(p["person_id"]) + "/" + f)
            if not ent:
                continue
            pack = packed
            if ent.get("extra_bundle"):
                name = ent["extra_bundle"]
                if name not in cache:
                    cache[name] = np.load(name)["packed"]
                pack = cache[name]
            pix = int(lut[pack[ent["row"]]].sum())
            b = p["frames"][f]
            a = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            stats.append(dict(frame=int(f), pixels=pix, fill=pix / a, box=b))
        rows.append(dict(pid=p["person_id"], stats=stats))
    return dict(rows=rows)


def points_in_box(points, box, pad=0.0):
    (x, y, X, Y) = box
    w = X - x
    h = Y - y
    return (
        (points[:, 0] >= x - pad * w)
        & (points[:, 0] <= X + pad * w)
        & (points[:, 1] >= y - pad * h)
        & (points[:, 1] <= Y + pad * h)
    )
