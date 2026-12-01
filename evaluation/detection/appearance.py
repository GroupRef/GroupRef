from collections import defaultdict
from pathlib import Path
import collections
import copy
import cv2
import hashlib
import itertools
import json
import numpy as np
import time

MASK_MARGIN = 0.04
BACKGROUND = 124
read = lambda p: json.loads(Path(p).read_text())


class Case:

    def __init__(self, initial_dir, face_dir, decode_policy="frozen_random_seek"):
        if decode_policy not in ("frozen_random_seek", "sequential"):
            raise ValueError("Unknown body-evidence decode policy")
        self.decode_policy = decode_policy
        self.root = Path(initial_dir)
        self.obs = read(self.root / "candidate_observations.json")
        self.video = self.obs["video"]
        self.pose = read(self.root / "pose.json")["tracks"]
        self.mask_ev = {
            (r["frame"], r["source_index"]): r
            for r in read(self.root / "association.json")["mask_evidence"]
        }
        self.ledger = {}
        for r in self.pose["detection_ledger"]:
            if r["status"] == "canonical":
                self.ledger.setdefault((r["frame"], r["physical_id"]), []).append(r)
        self.frame_faces = {}
        with np.load(Path(face_dir) / "identity.npz", allow_pickle=False) as z:
            embeddings = {
                (int(r[0]), int(r[1]), round(float(r[2]), 2)): r[5:].astype(np.float32)
                for r in z["frames"]
            }
        fa = read(Path(face_dir) / "face_assignments.json")
        for q, rows in fa["faces"].items():
            for fr in rows:
                e = embeddings.get(
                    (int(q), int(fr["frame"]), round(float(fr["x_center"]), 2))
                )
                if e is not None:
                    d = dict(
                        frame=int(fr["frame"]),
                        box=[float(v) for v in fr["face_box"]],
                        px=float(fr["px"]),
                        det=float(fr["det"]),
                        emb=e,
                    )
                    self.frame_faces.setdefault(d["frame"], []).append(d)
        self._frame_cache = {}
        self._mask_cache = {}

    def preload(self, wanted):
        if self.decode_policy == "sequential":
            from evaluation.video import frames

            self._frame_cache = dict(
                frames(self.video, wanted, expected_count=self.obs["frame_count"])
            )
            return
        cap = cv2.VideoCapture(self.video)
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            for frame in sorted(wanted):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                (ok, image) = cap.read()
                if not ok:
                    raise ValueError("Body evidence frame decode failed")
                self._frame_cache[frame] = image
        finally:
            cap.release()

    def frame(self, f):
        return self._frame_cache[f]

    def release(self):
        self._frame_cache.clear()
        self._mask_cache.clear()

    def masks(self, direction, frame):
        key = (direction, frame)
        if key not in self._mask_cache:
            with np.load(
                self.root / direction / "masks" / f"{frame:05d}.npz", allow_pickle=False
            ) as z:
                self._mask_cache[key] = (
                    z["ids"].tolist(),
                    z["packed"].copy(),
                    int(z["shape"][1]),
                    int(z["shape"][2]),
                )
            if len(self._mask_cache) > 8:
                self._mask_cache.pop(next(iter(self._mask_cache)))
        return self._mask_cache[key]

    @staticmethod
    def _iou(bits, box):
        (ys, xs) = np.nonzero(bits)
        if len(xs) == 0:
            return 0.0
        mb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        box = [int(round(v)) for v in box]
        (ix1, iy1) = (max(mb[0], box[0]), max(mb[1], box[1]))
        (ix2, iy2) = (min(mb[2], box[2]), min(mb[3], box[3]))
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (
            (mb[2] - mb[0]) * (mb[3] - mb[1])
            + (box[2] - box[0]) * (box[3] - box[1])
            - inter
        )
        return inter / union if union > 0 else 0.0

    def face_containment(self, face, mask, box):
        (x1, y1, x2, y2) = face["box"]
        if mask is not None:
            (bits, h, w) = (mask["bits"], mask["h"], mask["w"])
            pts = [
                (x1 + (x2 - x1) * u / 6, y1 + (y2 - y1) * v / 6)
                for u in range(7)
                for v in range(7)
            ]
            inside = 0
            for x, y in pts:
                (xi, yi) = (int(round(x)), int(round(y)))
                if 0 <= yi < h and 0 <= xi < w and bits[yi, xi]:
                    inside += 1
            return inside / len(pts)
        (x1f, y1f, x2f, y2f) = box
        (ix1, iy1) = (max(x1, x1f), max(y1, y1f))
        (ix2, iy2) = (min(x2, x2f), min(y2, y2f))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1e-09, (x2 - x1) * (y2 - y1))
        return inter / area

    def mask_for(self, frame, source_index, box):
        ev = self.mask_ev.get((frame, source_index))
        candidates = []
        if ev is not None:
            for direction, prefix in (("forward", "F"), ("backward", "R")):
                node = ev[prefix]["node"]
                if node:
                    candidates.append(
                        (
                            prefix,
                            direction,
                            int(node.split(":")[1]),
                            (
                                float(ev[prefix]["scores"][0]["score"])
                                if ev[prefix]["scores"]
                                else 0.0
                            ),
                        )
                    )
        if candidates:
            (prefix, direction, mid, score) = max(candidates, key=lambda t: t[3])
            (ids, packed, h, w) = self.masks(direction, frame)
            if mid in ids:
                bits = unpack_mask(packed[ids.index(mid)], w)
                return dict(
                    bits=bits,
                    direction=direction,
                    mask_id=mid,
                    source=prefix.lower(),
                    iou=self._iou(bits, box),
                    h=h,
                    w=w,
                    score=score,
                )
        best = None
        for direction, prefix in (("forward", "F"), ("backward", "R")):
            try:
                (ids, packed, h, w) = self.masks(direction, frame)
            except FileNotFoundError:
                continue
            for mid, row in zip(ids, packed):
                bits = unpack_mask(row, w)
                iou = self._iou(bits, box)
                if best is None or iou > best[4]:
                    best = (direction, prefix, mid, bits, iou, h, w)
        if best and best[4] >= 0.3:
            (direction, prefix, mid, bits, iou, h, w) = best
            return dict(
                bits=bits,
                direction=direction,
                mask_id=mid,
                source=prefix.lower() + "_iou",
                iou=iou,
                h=h,
                w=w,
                score=None,
            )
        return None


def unpack_mask(packed_row, width):
    return np.unpackbits(packed_row, axis=-1)[..., :width].astype(bool)


def masked_crop(im, mask, box):
    (h, w) = im.shape[:2]
    if mask is not None:
        bits = mask["bits"]
        (ys, xs) = np.nonzero(bits)
        (x1, y1, x2, y2) = (xs.min(), ys.min(), xs.max(), ys.max())
        pad_x = max(2, int(round((x2 - x1) * MASK_MARGIN)))
        pad_y = max(2, int(round((y2 - y1) * MASK_MARGIN)))
    else:
        (x1, y1, x2, y2) = [int(round(v)) for v in box]
        pad_x = pad_y = 2
    (x1, y1) = (max(0, int(x1) - pad_x), max(0, int(y1) - pad_y))
    (x2, y2) = (min(w, int(x2) + pad_x + 1), min(h, int(y2) + pad_y + 1))
    crop = im[y1:y2, x1:x2].copy()
    if mask is not None:
        sub = mask["bits"][y1:y2, x1:x2]
        crop[~sub] = BACKGROUND
    return crop


def colour_features(im, mask, box):
    if mask is not None:
        (ys, xs) = np.nonzero(mask["bits"])
        if len(xs) < 50:
            return np.zeros(3 * 12 * 4 * 4, dtype=np.float32)
        (mx1, my1, mx2, my2) = (xs.min(), ys.min(), xs.max(), ys.max())
        sel_full = mask["bits"]
        region = im[int(my1) : int(my2) + 1, int(mx1) : int(mx2) + 1]
        sel = sel_full[int(my1) : int(my2) + 1, int(mx1) : int(mx2) + 1]
    else:
        (x1, y1, x2, y2) = [int(round(v)) for v in box]
        (x1, y1) = (max(0, x1), max(0, y1))
        (x2, y2) = (min(im.shape[1], x2 + 1), min(im.shape[0], y2 + 1))
        if x2 <= x1 or y2 <= y1:
            return np.zeros(3 * 12 * 4 * 4, dtype=np.float32)
        (mx1, my1, mx2, my2) = (x1, y1, x2 - 1, y2 - 1)
        region = im[y1:y2, x1:x2]
        sel = np.ones(region.shape[:2], dtype=bool)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    (ys, xs) = np.nonzero(sel)
    split = (my2 - my1 + 1) * 0.5
    out = []
    for part in ("upper", "lower", "all"):
        if part == "upper":
            take = ys < split
        elif part == "lower":
            take = ys >= split
        else:
            take = np.ones_like(ys, dtype=bool)
        if take.sum() < 30:
            out.append(np.zeros(12 * 4 * 4, dtype=np.float32))
            continue
        hch = hsv[ys[take], xs[take]]
        (hist, _) = np.histogramdd(
            hch, bins=(12, 4, 4), range=((0, 180), (0, 256), (0, 256))
        )
        hist = hist.ravel() / max(1e-09, hist.sum())
        out.append(hist.astype(np.float32))
    return np.concatenate(out)


def segment_samples(seg, max_samples=8):
    fs = sorted((int(f) for f in seg["frames"]))
    if len(fs) <= max_samples:
        return fs
    idx = np.linspace(0, len(fs) - 1, max_samples).round().astype(int)
    return sorted({fs[i] for i in idx})


def gap_windows(seg, k=3, min_gap=2):
    fs = sorted((int(f) for f in seg["frames"]))
    events = []
    for i in range(1, len(fs)):
        if fs[i] - fs[i - 1] < min_gap:
            continue
        left = fs[max(0, i - k) : i]
        right = fs[i : i + k]
        events.append(
            dict(
                index=i,
                before=fs[i - 1],
                after=fs[i],
                gap=fs[i] - fs[i - 1] - 1,
                left=left,
                right=right,
            )
        )
    return events


def find_ledger_row(case, seg, frame, box):
    tol = 0.01
    best = None
    for pid in seg["pose_ids"]:
        for r in case.ledger.get((frame, pid), []):
            d = r["detection"]["box"]
            dist = max((abs(a - b) for (a, b) in zip(d, box)))
            if best is None or dist < best[0]:
                best = (dist, r)
    if best is None or best[0] > tol:
        return None
    return best[1]


from evaluation.models import full_precision


def group_seg(person):
    return dict(
        segment_id=person["person_id"],
        parent_person_id=person["person_id"],
        pose_ids=person["pose_ids"],
        shot=None,
        frames=person["frames"],
    )


def mask_table(case, direction, frame, cache):
    key = (direction, frame)
    if key in cache:
        return cache[key]
    try:
        (ids, packed, h, w) = case.masks(direction, frame)
    except FileNotFoundError:
        cache[key] = []
        return []
    rows = []
    for mid, row in zip(ids, packed):
        bits = unpack_mask(row, w)
        (ys, xs) = np.nonzero(bits)
        if len(xs) < 30:
            continue
        rows.append(
            (
                mid,
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
                len(xs),
                bits,
            )
        )
    if len(cache) > 6:
        cache.pop(next(iter(cache)))
    cache[key] = rows
    return rows


def tight_mask_for(case, frame, source_index, box, cache):
    ev = case.mask_ev.get((frame, source_index)) or {}
    preferred = set()
    for prefix, direction in (("F", "forward"), ("R", "backward")):
        node = (ev.get(prefix) or {}).get("node")
        if node:
            preferred.add((direction, int(node.split(":")[1])))
    (bx1, by1, bx2, by2) = [float(v) for v in box]
    box_area = max(1e-09, (bx2 - bx1) * (by2 - by1))
    best = None
    for direction in ("forward", "backward"):
        for mid, mx1, my1, mx2, my2, nz, bits in mask_table(
            case, direction, frame, cache
        ):
            barea = (mx2 - mx1 + 1) * (my2 - my1 + 1)
            if barea > 3.0 * box_area:
                continue
            (ix1, iy1) = (max(mx1, bx1), max(my1, by1))
            (ix2, iy2) = (min(mx2, bx2), min(my2, by2))
            inter_bbox = max(0, ix2 - ix1 + 1) * max(0, iy2 - iy1 + 1)
            bbox_inside = inter_bbox / barea
            if bbox_inside < 0.35:
                continue
            if ix2 < ix1 or iy2 < iy1:
                continue
            inside = int(bits[int(iy1) : int(iy2) + 1, int(ix1) : int(ix2) + 1].sum())
            inside_frac = inside / max(1, nz)
            if inside_frac < 0.5 or inside < 50:
                continue
            iou = Case._iou(bits, box)
            area_ratio = barea / box_area
            score = iou + 0.5 * inside_frac + 0.2 * min(area_ratio, 1.0)
            score -= 0.15 * max(0.0, area_ratio - 1.5)
            if (direction, mid) in preferred:
                score += 0.05
            if best is None or score > best["score"]:
                best = dict(
                    bits=bits,
                    direction=direction,
                    mask_id=mid,
                    source="tight",
                    iou=iou,
                    h=int(np.asarray(bits).shape[0]),
                    w=int(np.asarray(bits).shape[1]),
                    score=score,
                    nz=nz,
                    bbox=[mx1, my1, mx2, my2],
                    inside_frac=inside_frac,
                    bbox_inside=bbox_inside,
                    area_ratio=area_ratio,
                )
    if best is None or best["score"] < 0.4:
        return None
    return best


def build_kinds(person, max_samples=8, k=3, min_gap=2):
    frames = sorted((int(f) for f in person["frames"]))
    kinds = {}
    for f in segment_samples({"frames": frames}, max_samples):
        kinds.setdefault(f, set()).add("sample")
    events = gap_windows({"frames": frames}, k, min_gap)
    for ev in events:
        for f in ev["left"]:
            kinds.setdefault(int(f), set()).add(f"gapL:{ev['before']}->{ev['after']}")
        for f in ev["right"]:
            kinds.setdefault(int(f), set()).add(f"gapR:{ev['before']}->{ev['after']}")
    for f in frames[:3]:
        kinds.setdefault(f, set()).add("head")
    for f in frames[-3:]:
        kinds.setdefault(f, set()).add("tail")
    return (frames, kinds, events)


@full_precision
def extract(case, encoder, output):
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    fobs = case.obs
    persons = fobs["persons"]
    (observations, crops, colours) = ([], [], [])
    (face_rows, face_meta) = ([], [])
    person_meta = []
    frame_candidates = {}
    for p in persons:
        for f in p["frames"]:
            frame_candidates.setdefault(int(f), []).append((p, p["frames"][f]))
    try:
        needed = {}
        mask_cache = {}
        for p in persons:
            (frames, kinds, events) = build_kinds(p)
            person_meta.append(
                dict(
                    person_id=p["person_id"],
                    pose_ids=p["pose_ids"],
                    first=frames[0],
                    last=frames[-1],
                    nframes=len(frames),
                    gap_events=events,
                    is_fg=bool(p.get("is_fg")),
                )
            )
            for f in sorted(kinds):
                needed[p["person_id"], f] = (p, kinds[f])
        case.preload({frame for (_, frame) in needed})
        obs_masks = {}
        obs_index = {}
        for (pid, f), (p, kinds) in sorted(
            needed.items(), key=lambda kv: (kv[0][1], kv[0][0])
        ):
            box = p["frames"][str(f)]
            lrow = find_ledger_row(case, group_seg(p), f, box)
            if lrow is None:
                observations.append(dict(person_id=pid, frame=f, missing_ledger=True))
                continue
            det = lrow["detection"]
            mask = tight_mask_for(case, f, lrow["source_index"], det["box"], mask_cache)
            im = case.frame(f)
            crop = masked_crop(im, mask, det["box"])
            crops.append(crop)
            colours.append(colour_features(im, mask, det["box"]))
            idx = len(observations)
            obs_index[pid, f] = idx
            obs_masks[pid, f] = mask
            observations.append(
                dict(
                    person_id=pid,
                    frame=f,
                    source_index=lrow["source_index"],
                    box=[float(v) for v in det["box"]],
                    keypoints=det["keypoints"],
                    kinds=sorted(kinds),
                    missing_ledger=False,
                    mask=(
                        None
                        if mask is None
                        else dict(
                            source=mask["source"],
                            mask_id=mask["mask_id"],
                            direction=mask["direction"],
                            iou=round(mask["iou"], 4),
                            nz=mask["nz"],
                            bbox=mask["bbox"],
                            inside_frac=round(mask["inside_frac"], 3),
                            area_ratio=round(mask["area_ratio"], 3),
                        )
                    ),
                    face_count=0,
                )
            )
        for f in sorted({k[1] for k in needed}):
            faces = case.frame_faces.get(f, [])
            if not faces:
                continue
            cand = []
            for p, box in frame_candidates.get(f, []):
                key = (p["person_id"], f)
                if key in obs_masks:
                    mask = obs_masks[key]
                else:
                    lrow = find_ledger_row(case, group_seg(p), f, box)
                    mask = (
                        None
                        if lrow is None
                        else tight_mask_for(
                            case,
                            f,
                            lrow["source_index"],
                            lrow["detection"]["box"],
                            mask_cache,
                        )
                    )
                cand.append((p["person_id"], box, mask))
            if not cand:
                continue
            for face in faces:
                scored = []
                for pid, box, mask in cand:
                    c = case.face_containment(face, mask, box)
                    scored.append((c, pid, mask is not None))
                scored.sort(reverse=True)
                best = scored[0]
                second = scored[1][0] if len(scored) > 1 else 0.0
                threshold = 0.7 if best[2] else 0.9
                if best[0] < threshold or best[0] - second < 0.05:
                    continue
                key = (best[1], f)
                if key not in obs_index:
                    continue
                oi = obs_index[key]
                observations[oi]["face_count"] += 1
                face_rows.append(face["emb"])
                face_meta.append(
                    dict(
                        obs_index=oi,
                        person_id=best[1],
                        frame=f,
                        px=face["px"],
                        det=face["det"],
                        box=face["box"],
                        containment=round(best[0], 3),
                    )
                )
        dino = encoder.embed(crops)
        colour = np.asarray(colours, dtype=np.float32).reshape(
            len(crops), 3 * 12 * 4 * 4
        )
        meta = dict(
            n_persons=len(persons),
            persons=person_meta,
            observations=observations,
            faces=face_meta,
            n_crops=len(crops),
            n_masks=sum(
                (
                    1
                    for o in observations
                    if not o.get("missing_ledger") and o.get("mask")
                )
            ),
            reference_identity_used=False,
            target_count_used=False,
            elapsed_seconds=time.time() - t0,
            status="complete",
            feature_availability=(
                "available" if crops else "no_retained_person_observations"
            ),
            raw_detection_ledger_count=len(case.pose["detection_ledger"]),
            raw_candidate_status_counts={
                s: sum((r["status"] == s for r in case.pose["detection_ledger"]))
                for s in sorted({r["status"] for r in case.pose["detection_ledger"]})
            },
        )
        meta["decode_policy"] = case.decode_policy
        np.savez_compressed(
            dest / "appearance.npz",
            dino=dino,
            colour=colour,
            faces=np.asarray(face_rows, dtype=np.float32).reshape(-1, 512),
        )
        (dest / "meta.json").write_text(json.dumps(meta, indent=1))
        return meta
    finally:
        case.release()


@full_precision
def region_features_extract(video, frame_count, rows, mask_root, encoder, output):
    grouped = defaultdict(list)
    keys = set()
    for index, row in enumerate(rows):
        key = (row["frame"], str(row["observation_id"]))
        if key in keys:
            raise ValueError("Duplicate region feature observation")
        keys.add(key)
        grouped[row["frame"]].append((index, row))
    (images, receipts, vectors, pending) = ([], [], [], [])

    def flush():
        if not images:
            return
        embeddings = encoder.embed(images, batch=24)
        if embeddings.shape != (len(images), 768) or not np.isfinite(embeddings).all():
            raise ValueError("Malformed body encoder output")
        if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=0.0001):
            raise ValueError("Body embeddings are not normalized")
        vectors.extend(embeddings)
        receipts.extend(pending)
        images.clear()
        pending.clear()

    for frame, image in frames(video, grouped, expected_count=frame_count):
        for index, row in grouped[frame]:
            with np.load(
                Path(mask_root) / row["mask_file"], allow_pickle=False
            ) as archive:
                mask = unpack_crop(row, archive)
            crop = region_features_masked_crop(image, row, mask)
            pending.append(
                dict(
                    row,
                    input_row_index=index,
                    source_image_shape=list(image.shape),
                    mask_pixels=int(mask.sum()),
                    mask_fraction=float(mask.mean()),
                    crop_bgr_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                    mask_sha256=hashlib.sha256(
                        np.packbits(mask, axis=-1).tobytes()
                    ).hexdigest(),
                )
            )
            images.append(crop)
            if len(images) >= 24:
                flush()
    flush()
    order = np.argsort([r["input_row_index"] for r in receipts])
    receipts = [receipts[int(i)] for i in order]
    matrix = np.asarray(vectors, dtype=np.float32).reshape(-1, 768)[order]
    if len(receipts) != len(rows):
        raise ValueError("Incomplete region features")
    for i, row in enumerate(receipts):
        row["feature_index"] = i
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        dest / "vectors.npz",
        vectors=matrix,
        input_row_indices=np.asarray(
            [r["input_row_index"] for r in receipts], dtype=np.int64
        ),
        frames=np.asarray([r["frame"] for r in receipts], dtype=np.int64),
    )
    (dest / "rows.json").write_text(json.dumps(receipts, allow_nan=False))
    return (receipts, matrix)


def unpack_crop(row, archive):
    if row.get("mask_space", "crop") != "crop":
        raise ValueError("Only explicit crop-local masks are accepted")
    index = int(row["mask_index"])
    packed = archive[f"m{index}"]
    shape = row.get("mask_shape")
    if shape is None:
        shape = archive[f"shape{index}"].tolist()
    if len(shape) != 2 or any((int(x) != x or x <= 0 for x in shape)):
        raise ValueError("Invalid mask_shape")
    (h, w) = map(int, shape)
    if packed.dtype != np.uint8 or packed.shape != (h, (w + 7) // 8):
        raise ValueError(
            f"Packed mask shape/dtype mismatch: {packed.shape}/{packed.dtype}"
        )
    mask = np.unpackbits(packed, axis=-1)[:, :w].astype(bool)
    if not mask.any():
        raise ValueError("Empty mask is not an appearance observation")
    return mask


def region_features_masked_crop(image, row, mask):
    box = row["crop_box"]
    if len(box) != 4 or any((int(x) != x for x in box)):
        raise ValueError("crop_box must contain integer pixel boundaries")
    (x0, y0, x1, y1) = map(int, box)
    (h, w) = image.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"crop_box outside source image {w}x{h}: {box}")
    if mask.shape != (y1 - y0, x1 - x0):
        raise ValueError("Crop dimensions and mask dimensions disagree")
    crop = image[y0:y1, x0:x1].copy()
    crop[~mask] = 124
    return crop


MODEL_KEY = "dinov3_vitb16@lvd1689m"


class Dinov3Associator:
    role = "associate"
    dim = 768

    def __init__(self, checkpoint, device="cuda"):
        import torch
        from transformers import AutoImageProcessor
        from transformers import AutoModel

        self.proc = AutoImageProcessor.from_pretrained(
            checkpoint, local_files_only=True, use_fast=True
        )
        self.model = (
            AutoModel.from_pretrained(checkpoint, local_files_only=True)
            .to(device)
            .eval()
        )
        self.torch = torch
        self.device = device
        self.key = MODEL_KEY

    @full_precision
    def embed(self, bgr_crops, batch=32):
        if not len(bgr_crops):
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self.torch
        outs = []
        for i in range(0, len(bgr_crops), batch):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in bgr_crops[i : i + batch]]
            inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inp)
            pooled = getattr(out, "pooler_output", None)
            if pooled is None:
                pooled = out.last_hidden_state[:, 0]
            outs.append(pooled.float().cpu().numpy())
        E = np.concatenate(outs, 0)
        n = np.linalg.norm(E, axis=1, keepdims=True)
        return (E / np.maximum(n, 1e-09)).astype(np.float32)


KP_CONF = 0.3


def torso_box(o, force=None):
    kp = o["keypoints"]
    P = lambda i: (float(kp[i][0]), float(kp[i][1]), float(kp[i][2]))
    (sh, hp) = ([P(5), P(6)], [P(11), P(12)])
    (bx1, by1, bx2, by2) = [float(v) for v in o["box"]]
    bh = by2 - by1
    if (
        force != "box"
        and min((s[2] for s in sh)) >= KP_CONF
        and (min((h[2] for h in hp)) >= KP_CONF)
    ):
        (nx, ny, nc) = P(0)
        top = (
            ny
            if nc >= KP_CONF
            else min((s[1] for s in sh))
            - 0.45 * (np.mean([h[1] for h in hp]) - np.mean([s[1] for s in sh]))
        )
        xs = [s[0] for s in sh] + [h[0] for h in hp]
        ys = [s[1] for s in sh] + [h[1] for h in hp]
        h = max(ys) - min(ys)
        x1 = min(xs) - 0.18 * (max(xs) - min(xs) + 1e-06)
        x2 = max(xs) + 0.18 * (max(xs) - min(xs) + 1e-06)
        return ([x1, top, x2, max(ys) + 0.1 * h], "kp")
    return ([bx1, by1, bx2, by1 + 0.55 * bh], "box")


def anchor_mode(obs_list):
    if all((torso_box(o)[1] == "kp" for o in obs_list)):
        return "kp"
    return "box"


def crop_for(case, o, force=None):
    im = case.frame(o["frame"])
    (h, w) = im.shape[:2]
    (tb, src) = torso_box(o, force=force)
    if tb is None:
        return (None, None)
    (x1, y1, x2, y2) = [int(round(v)) for v in tb]
    (x1, x2) = (max(0, x1), min(w, x2))
    (y1, y2) = (max(0, y1), min(h, y2))
    if x2 - x1 < 16 or y2 - y1 < 24:
        return (None, None)
    crop = im[y1:y2, x1:x2].copy()
    m = case.mask_for(o["frame"], o["source_index"], o["box"])
    if m is not None:
        sub = m["bits"][y1:y2, x1:x2]
        if sub.shape == crop.shape[:2] and sub.mean() >= 0.35:
            crop[~sub] = BACKGROUND
    return (crop, src)


def hsv(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]
    ).ravel()
    return hist / max(hist.sum(), 1e-09)


def bh(p, q):
    return 1.0 - float(np.sum(np.sqrt(np.maximum(p, 0) * np.maximum(q, 0))))


def refresh(result, ledger, encoder, output, batch=8):
    chosen = sorted(
        [
            o
            for o in ledger["observations"]
            if o["effective_feature"]["state"] == "needs_refresh"
            and o.get("region_override")
        ],
        key=lambda o: (o["frame"], o["id"]),
    )
    if not chosen:
        return (copy.deepcopy(result), dict(refreshed=0))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "full_masks"
    dest.mkdir()
    cap = cv2.VideoCapture(ledger["video"])
    masks = Regions(ledger["source_root"])
    grouped = {}
    for o in chosen:
        grouped.setdefault(o["frame"], []).append(o)
    cursor = 0
    rows = []
    vectors = []
    images = []
    pending = []

    def flush():
        if not images:
            return
        value = encoder.embed(images, batch=batch)
        assert value.shape == (len(pending), 768) and np.isfinite(value).all()
        assert np.allclose(np.linalg.norm(value, axis=1), 1, atol=0.0001)
        vectors.extend(value)
        rows.extend(pending)
        images.clear()
        pending.clear()

    try:
        for frame, observations in sorted(grouped.items()):
            while cursor < frame:
                if not cap.grab():
                    raise ValueError(f"Cannot decode actual frame {frame}")
                cursor += 1
            (ok, image) = cap.read()
            cursor += 1
            if not ok or image.shape[:2] != (ledger["height"], ledger["width"]):
                raise ValueError(f"Invalid actual frame {frame}")
            for o in observations:
                (mask, box) = masks.load(o)
                (x, y, X, Y) = map(int, box)
                source = Path(o["visible_region"]["mask_file"])
                if not source.is_absolute():
                    source = Path(ledger["source_root"]) / source
                crop = region_features_masked_crop(
                    image, dict(crop_box=list(box)), mask
                )
                digest = hashlib.sha256(
                    np.packbits(mask, axis=-1).tobytes()
                ).hexdigest()
                assert digest == o["effective_feature"]["input"]["mask_digest"]
                full = np.zeros((ledger["height"], ledger["width"]), bool)
                full[y:Y, x:X] = mask
                key = hashlib.sha256((o["id"] + "@" + str(frame)).encode()).hexdigest()[
                    :16
                ]
                mp = dest / (key + ".npz")
                np.savez_compressed(
                    mp,
                    shape=np.asarray(full.shape, dtype=np.int32),
                    packed=np.packbits(full, axis=-1),
                )
                row = dict(
                    observation_id=o["id"],
                    frame=frame,
                    video_sha256=ledger["video_sha256"],
                    mask_file=str(mp),
                    mask_file_sha256=sha(mp),
                    mask_bbox=list(box),
                    crop_box=list(box),
                    source_mask_file=str(source),
                    source_mask_file_sha256=sha(source),
                    mask_digest=digest,
                    mask_pixels=int(mask.sum()),
                    crop_bgr_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                    decoded_frame_bgr_sha256=hashlib.sha256(
                        image.tobytes()
                    ).hexdigest(),
                    source_image_shape=list(image.shape),
                    accepted_for_association=True,
                    feature_index=len(rows) + len(pending),
                )
                images.append(crop)
                pending.append(row)
                if len(pending) >= batch:
                    flush()
        flush()
    finally:
        cap.release()
    vf = out / "vectors.npz"
    rp = out / "rows.json"
    np.savez_compressed(
        vf,
        vectors=np.asarray(vectors, dtype=np.float32),
        frames=np.asarray([r["frame"] for r in rows]),
    )
    save(rp, rows)
    vsha = sha(vf)
    rsha = sha(rp)
    current = copy.deepcopy(result)
    for row in rows:
        ev = current["observation_region_overrides"][row["observation_id"]].setdefault(
            "evidence", {}
        )
        ev.update(
            feature_file=str(vf),
            feature_file_sha256=vsha,
            feature_index=row["feature_index"],
            run_rows_path=str(rp),
            run_rows_sha256=rsha,
            observed_full_mask_file=row["mask_file"],
            observed_full_mask_sha256=row["mask_file_sha256"],
            feature_status="available",
            feature_available=True,
            previous_feature_not_reused=True,
            feature_input={
                k: row[k]
                for k in [
                    "observation_id",
                    "frame",
                    "video_sha256",
                    "crop_box",
                    "mask_digest",
                    "mask_pixels",
                    "crop_bgr_sha256",
                    "decoded_frame_bgr_sha256",
                    "source_mask_file",
                    "source_mask_file_sha256",
                ]
            },
        )
    for key in [
        "entities",
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "face_node_to_entities",
        "face_owner_overrides",
        "face_body_attachments",
        "count",
        "N_main",
        "N_all",
    ]:
        assert current.get(key) == result.get(key), key
    return (
        current,
        dict(refreshed=len(rows), rows=str(rp), vectors=str(vf), owners_changed=False),
    )


def selector(ledger, sam_root):
    samroot = Path(sam_root)
    stats = collections.Counter()
    cache_sources = {}
    rawcache = {}
    raw_run_checks = {}

    def raw_masks(frame):
        if frame in rawcache:
            return rawcache[frame]
        raw = []
        for direction in ["forward", "backward"]:
            runp = samroot / direction / "RUN.json"
            if str(runp) not in raw_run_checks:
                receipt = alias_probe_read(runp) if runp.exists() else {}
                raw_run_checks[str(runp)] = dict(
                    valid=receipt.get("video_sha256") == ledger["video_sha256"]
                    and receipt.get("status") in ["completed", "complete"],
                    sha256=sha(runp) if runp.exists() else None,
                    video_sha256=receipt.get("video_sha256"),
                )
            if not raw_run_checks[str(runp)]["valid"]:
                stats["unverified_raw_sam_source"] += 1
                continue
            cache_sources[str(runp)] = raw_run_checks[str(runp)]["sha256"]
            p = samroot / direction / "masks" / f"{frame:05d}.npz"
            if not p.exists():
                stats["missing_raw_mask_files"] += 1
                continue
            ph = sha(p)
            cache_sources[str(p)] = ph
            with np.load(p, allow_pickle=False) as z:
                (h, w) = (int(z["shape"][1]), int(z["shape"][2]))
                assert (h, w) == (ledger["height"], ledger["width"])
                for j, mid in enumerate(z["ids"]):
                    mask = np.unpackbits(z["packed"][j], axis=-1)[:, :w].astype(bool)
                    if mask.any():
                        raw.append(
                            dict(
                                direction=direction,
                                mask_id=int(mid),
                                mask=mask,
                                path=str(p),
                                sha256=ph,
                            )
                        )
        rawcache[frame] = raw
        return raw

    def region_for(o, f, actual_faces):
        kp = np.array(o["pose"])
        goods = []
        aud = []
        if not geom_face(o, f) or not np.all(kp[[5, 6], 2] >= 0.5):
            return (
                None,
                dict(
                    reason="face_head_shoulders_not_geometrically_supported",
                    candidates=[],
                ),
            )
        others = [
            q for q in actual_faces if box_ios(f["face_box"], q["face_box"]) < 0.1
        ]
        for r in raw_masks(o["frame"]):
            m = r["mask"]
            own = core(m, f["face_box"])
            if own < POLICY["own_face_core"]:
                continue
            kh = hits(m, kp[:, :2])
            fg = [
                dict(face=q["face_id"], capture=core(m, q["face_box"])) for q in others
            ]
            reasons = []
            if any((x["capture"] > POLICY["foreign_face_core"] for x in fg)):
                reasons.append("foreign_face_captured")
            if int((kh[:3] & (kp[:3, 2] >= 0.5)).sum()) < 2 or not kh[[5, 6]].all():
                reasons.append("own_head_or_shoulders_unsupported")
            (x, y, X, Y) = map(int, o["box"])
            (h, w) = m.shape
            (x, y, X, Y) = (max(0, x), max(0, y), min(w, X), min(h, Y))
            frac = (
                float(m[y:Y, x:X].sum() / max(1, int(m.sum())))
                if X > x and Y > y
                else 0.0
            )
            if frac < POLICY["minimum_source_box_fraction"]:
                reasons.append("region_outside_source_body")
            row = dict(
                direction=r["direction"],
                mask_id=r["mask_id"],
                source_path=r["path"],
                source_sha256=r["sha256"],
                own_face_core=own,
                foreign_faces=fg,
                source_box_fraction=frac,
                head_hits=kh[:3].tolist(),
                shoulder_hits=kh[[5, 6]].tolist(),
                rejections=reasons,
            )
            aud.append(row)
            if not reasons:
                goods.append((r, row))
        pairs = []
        for a, b in itertools.combinations(goods, 2):
            if a[0]["direction"] == b[0]["direction"]:
                continue
            overlap = iou(a[0]["mask"], b[0]["mask"])
            if overlap < POLICY["mask_iou"]:
                continue
            mask = a[0]["mask"] & b[0]["mask"]
            kh = hits(mask, kp[:, :2])
            if (
                core(mask, f["face_box"]) < 0.7
                or int((kh[:3] & (kp[:3, 2] >= 0.5)).sum()) < 2
                or (not kh[[5, 6]].all())
            ):
                continue
            pairs.append((overlap, mask, [a[1], b[1]]))
        if not pairs:
            return (None, dict(reason="no_valid_bidirectional_region", candidates=aud))
        pairs.sort(key=lambda p: -p[0])
        best = pairs[0]
        if any((iou(best[1], x[1]) < 0.8 for x in pairs[1:])):
            return (
                None,
                dict(reason="ambiguous_pure_region_alternatives", candidates=aud),
            )
        return (
            best[1],
            dict(
                reason="accepted_region_candidate",
                bidirectional_iou=best[0],
                sources=best[2],
                candidates=aud,
            ),
        )

    return (region_for, lambda: rawcache.clear(), cache_sources, raw_run_checks)


def face_choice(o, raw):
    pp = np.asarray(o["pose"])
    if pp.shape != (17, 3) or not np.all(pp[[5, 6], 2] >= 0.5):
        return (None, "missing_shoulders")
    fs = [f for f in raw if geom_face(o, f)]
    if not fs:
        return (None, "no_geometric_raw_face")
    if any(
        (
            box_ios(a["face_box"], b["face_box"]) < 0.5
            for (a, b) in itertools.combinations(fs, 2)
        )
    ):
        return (None, "multiple_distinct_geometric_faces")
    fs.sort(
        key=lambda f: -(f["face_box"][2] - f["face_box"][0])
        * (f["face_box"][3] - f["face_box"][1])
    )
    return (fs[0], None)


def infer(ledger, sam_root, face_root):
    l = copy.deepcopy(ledger)
    for item in l["observations"]:
        item["baseline_assignment"] = item.get(
            "current_assignment", item.get("baseline_assignment")
        )
    obs = {o["id"]: o for o in l["observations"]}
    frames = collections.defaultdict(list)
    owned = collections.defaultdict(list)
    for o in obs.values():
        frames[o["frame"]].append(o)
    for f in l["faces"].values():
        if f["attachment_status"] == "attached":
            owned[str(f["body_observation_id"])].append(f)
    fp = Path(face_root) / "face_assignments.json"
    rf = alias_probe_read(fp)
    raw = collections.defaultdict(list)
    for row in rf["assignments"]:
        for i, b in enumerate(row["face_boxes"]):
            if min(b[2] - b[0], b[3] - b[1]) >= 8:
                raw[int(row["frame"])].append(
                    dict(
                        face_id=f"raw:{row['frame']}:{i}",
                        face_box=list(map(float, b[:4])),
                    )
                )
    for f in l["faces"].values():
        if not any(
            (box_ios(f["face_box"], q["face_box"]) >= 0.5 for q in raw[f["frame"]])
        ):
            raw[f["frame"]].append(f)
    (select, clear, sources, checks) = selector(l, sam_root)
    pairs = []
    negative = []
    skips = collections.Counter()
    all_selectors = []
    nneg = 0
    for frame, oo in sorted(frames.items()):
        bound = [
            o
            for o in oo
            if len(owned[o["id"]]) == 1 and geom_face(o, owned[o["id"]][0])
        ]
        cache = {}

        def region(o, f):
            key = (o["id"], f["face_id"])
            if key not in cache:
                (m, e) = select(o, f, raw[frame])
                cache[key] = (m, e)
                all_selectors.append(
                    dict(
                        observation=o["id"],
                        frame=frame,
                        face=f,
                        own_box=o["box"],
                        own_pose=o["pose"],
                        raw_pose=o["raw_pose"],
                        region_evidence=e,
                        mask_digest=(
                            hashlib.sha256(
                                np.packbits(m, axis=-1).tobytes()
                            ).hexdigest()
                            if m is not None
                            else None
                        ),
                    )
                )
            return cache[key]

        def assess(q, a, qf, negative_control=False):
            af = owned[a["id"]][0]
            (qm, qe) = region(q, qf)
            (am, ae) = region(a, af)
            p = np.asarray(q["pose"])
            ap = np.asarray(a["pose"])
            h = max(1.0, min(q["box"][3] - q["box"][1], a["box"][3] - a["box"][1]))
            valid = (p[:3, 2] >= 0.5) & (ap[:3, 2] >= 0.5)
            dist = np.linalg.norm(p[:3, :2][valid] - ap[:3, :2][valid], axis=1) / h
            should = np.linalg.norm(p[[5, 6], :2] - ap[[5, 6], :2], axis=1) / h
            reject = []
            independent = [
                f
                for f in owned[q["id"]]
                if box_ios(f["face_box"], af["face_box"]) < 0.1
            ]
            if independent:
                reject.append("independent_distinct_query_face")
            if box_ios(qf["face_box"], af["face_box"]) < 0.8:
                reject.append("different_spatial_face")
            if (
                len(dist) < 2
                or np.median(dist) > 0.035
                or np.max(dist) > 0.07
                or (np.max(should) > 0.07)
            ):
                reject.append("head_or_shoulders_not_same_geometry")
            ov = iou(qm, am) if qm is not None and am is not None else None
            if ov is None:
                reject.append("independent_region_selection_unavailable")
            elif ov < 0.8:
                reject.append("different_visible_regions")
            visible = not reject
            conflicts = []
            if qm is not None:
                supported = hits(qm, p[:, :2])
                for other in bound:
                    of = owned[other["id"]][0]
                    if (
                        other["id"] in [q["id"], a["id"]]
                        or box_ios(of["face_box"], qf["face_box"]) >= 0.1
                    ):
                        continue
                    (om, oe) = region(other, of)
                    if om is None:
                        continue
                    js = [
                        j
                        for j in range(17)
                        if p[j, 2] >= 0.5
                        and (not supported[j])
                        and hits(om, p[j : j + 1, :2])[0]
                    ]
                    if len(js) >= 2 and set(js) & {5, 6, 11, 12}:
                        conflicts.append(
                            dict(
                                observation=other["id"],
                                face_id=of["face_id"],
                                claimed_query_joints=js,
                                query_region_overlap=ios(qm, om),
                                independent_region_evidence=oe,
                            )
                        )
            return dict(
                query=q["id"],
                anchor=a["id"],
                frame=frame,
                query_current_entity=q["baseline_assignment"]["entity"],
                anchor_current_entity=a["baseline_assignment"]["entity"],
                negative_control=negative_control,
                query_face=qf,
                anchor_face=af,
                common_head_points=len(dist),
                head_normalized_distances=dist.tolist(),
                shoulder_normalized_distances=should.tolist(),
                visible_mask_iou=ov,
                same_visible_instance_supported=visible,
                whole_observation_alias_supported=visible and (not conflicts),
                rejections=reject,
                mixed_body_conflicts=conflicts,
                owners_changed=False,
                source_inputs_independent=True,
            )

        for q in oo:
            if owned[q["id"]]:
                continue
            (qf, reason) = face_choice(q, raw[frame])
            if qf is None:
                skips[reason] += 1
                continue
            anchors = [
                a
                for a in bound
                if box_ios(qf["face_box"], owned[a["id"]][0]["face_box"]) >= 0.5
            ]
            if len(anchors) != 1:
                skips["no_unique_independent_face_anchor"] += 1
                continue
            pairs.append(assess(q, anchors[0], qf))
        if nneg < 12:
            for q, a in itertools.combinations(bound, 2):
                if nneg >= 12:
                    break
                if (
                    box_ios(
                        owned[q["id"]][0]["face_box"], owned[a["id"]][0]["face_box"]
                    )
                    >= 0.1
                    or box_ios(q["box"], a["box"]) <= 0
                ):
                    continue
                negative.append(assess(q, a, owned[q["id"]][0], True))
                nneg += 1
        clear()
    return dict(
        video_sha256=l["video_sha256"],
        raw_face_path=str(fp),
        raw_face_sha256=sha(fp),
        source_inputs=l["input_hashes"],
        pairs=pairs,
        negative_controls=negative,
        selectors=all_selectors,
        skip_reasons=dict(skips),
        raw_mask_source_hashes=sources,
        raw_run_checks=checks,
        owners_changed=False,
        no_embeddings_consumed=True,
    )


def actual_mask(sel):
    e = sel["region_evidence"]
    if e["reason"] != "accepted_region_candidate":
        return None
    masks = []
    for x in e["sources"]:
        assert sha(x["source_path"]) == x["source_sha256"]
        with np.load(x["source_path"], allow_pickle=False) as z:
            idx = list(map(int, z["ids"])).index(x["mask_id"])
            w = int(z["shape"][2])
            masks.append(np.unpackbits(z["packed"][idx], axis=-1)[:, :w].astype(bool))
    m = masks[0] & masks[1]
    assert (
        hashlib.sha256(np.packbits(m, axis=-1).tobytes()).hexdigest()
        == sel["mask_digest"]
    )
    return m


def component_conflicts(mask, o, ownface, others):
    (n, lab, stats, cent) = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    kp = np.asarray(o["pose"])
    out = []
    for ci in range(1, n):
        cm = lab == ci
        if core(cm, ownface["face_box"]) > 0 or any(
            (kp[j, 2] >= 0.5 and hits(cm, kp[j : j + 1, :2])[0] for j in range(17))
        ):
            continue
        (x, y, w, h, area) = map(int, stats[ci])
        compet = []
        for other, face in others:
            pp = np.asarray(other["pose"])
            js = [
                j
                for j in [9, 10, 15, 16]
                if pp[j, 2] >= 0.5 and hits(cm, pp[j : j + 1, :2])[0]
            ]
            if js:
                compet.append(
                    dict(
                        observation=other["id"],
                        face_id=face["face_id"],
                        joints=[dict(index=j, point=pp[j].tolist()) for j in js],
                    )
                )
        if compet:
            out.append(
                dict(
                    component=ci, area=area, bbox=[x, y, x + w, y + h], competing=compet
                )
            )
    return out


def case(base, ledger, ev, out):
    out = Path(out)
    spec = dict(model="current", sample_id="current")
    obs = {o["id"]: o for o in ledger["observations"]}
    faces = collections.defaultdict(list)
    byframe = collections.defaultdict(list)
    for f in ledger["faces"].values():
        if f["attachment_status"] == "attached":
            faces[str(f["body_observation_id"])].append(f)
    for o in obs.values():
        if len(faces[o["id"]]) == 1 and geom_face(o, faces[o["id"]][0]):
            byframe[o["frame"]].append((o, faces[o["id"]][0]))
    probe = ev["fresh_probe"]
    sels = {(x["observation"], x["face"]["face_id"]): x for x in probe["selectors"]}
    groups = collections.defaultdict(list)
    for p in probe["pairs"]:
        if (
            p["whole_observation_alias_supported"]
            and p["same_visible_instance_supported"]
            and (not p["mixed_body_conflicts"])
            and (not ev["source_checks"].get(p["query"], {}).get("matches", False))
        ):
            groups[p["anchor"]].append(p)
    current = copy.deepcopy(base)
    trials = []
    changes = []
    mask_cache = {}

    def get(sel):
        k = (sel["observation"], sel["face"]["face_id"])
        if k not in mask_cache:
            mask_cache[k] = actual_mask(sel)
        return mask_cache[k]

    for anchor, ps in groups.items():
        o = obs[anchor]
        f = faces[anchor]
        reasons = []
        if len(f) != 1:
            trials.append(
                dict(
                    anchor=anchor, accepted=False, rejections=["no_unique_current_face"]
                )
            )
            continue
        f = f[0]
        ss = [sels[anchor, p["anchor_face"]["face_id"]] for p in ps]
        digests = {s["mask_digest"] for s in ss}
        trial = dict(
            anchor=anchor,
            frame=o["frame"],
            entity=o["current_assignment"]["entity"],
            query_ids=[p["query"] for p in ps],
            current_region=copy.deepcopy(o["visible_region"]),
            expected_digests=sorted(digests),
            accepted=False,
            rejections=[],
        )
        if len(digests) != 1 or None in digests:
            trial["rejections"] = ["non_unique_validated_region"]
            trials.append(trial)
            continue
        sel = ss[0]
        m = get(sel)
        assert m is not None
        assert m.shape == (ledger["height"], ledger["width"])
        assert sel["frame"] == o["frame"]
        assert all((p["frame"] == o["frame"] for p in ps))
        others = [
            (q, qf)
            for (q, qf) in byframe[o["frame"]]
            if q["id"] != anchor
            and q["current_assignment"]["entity"] != o["current_assignment"]["entity"]
            and (box_ios(f["face_box"], qf["face_box"]) < 0.1)
        ]
        supported = hits(m, np.asarray(o["pose"])[:, :2])
        foreign = []
        for q, qf in others:
            ns = sels.get((q["id"], qf["face_id"]))
            if ns is None:
                continue
            nm = get(ns)
            if nm is None:
                continue
            pp = np.asarray(o["pose"])
            jj = [
                j
                for j in range(17)
                if pp[j, 2] >= 0.5
                and (not supported[j])
                and hits(nm, pp[j : j + 1, :2])[0]
            ]
            if len(jj) >= 2 and set(jj) & {5, 6, 11, 12}:
                foreign.append(
                    dict(
                        observation=q["id"],
                        face=qf["face_id"],
                        claimed_anchor_joints=jj,
                        region_evidence=ns["region_evidence"],
                    )
                )
        components = component_conflicts(m, o, f, others)
        if foreign:
            reasons.append("anchor_has_independent_foreign_body_pose_evidence")
        if components:
            reasons.append("detached_component_terminal_limb_conflict")
        if (
            core(m, f["face_box"]) < 0.7
            or not hits(m, np.asarray(o["pose"])[[5, 6], :2]).all()
        ):
            reasons.append("current_anchor_face_or_shoulders_not_supported")
        trial.update(
            foreign_body=foreign,
            component_conflicts=components,
            rejections=reasons,
            validated_region=sel["region_evidence"],
            validated_mask_digest=sel["mask_digest"],
        )
        if reasons:
            trials.append(trial)
            continue
        bb = bbox(m)
        (x, y, X, Y) = bb
        mp = (
            out
            / "masks"
            / spec["model"]
            / spec["sample_id"]
            / (anchor.replace(":", "_") + ".npz")
        )
        mp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mp, m0=np.packbits(m[y:Y, x:X], axis=1))
        mh = sha(mp)
        region = dict(
            frame=o["frame"],
            observation_id=o["source_id"],
            crop_box=bb,
            mask_file=str(mp),
            mask_sha256=mh,
            mask_index=0,
            mask_space="crop",
            mask_shape=[Y - y, X - x],
            role=o["role"],
            mask_source=dict(
                method="independently_validated_forward_backward_intersection_for_canonical_alias_anchor",
                source_masks=sel["region_evidence"]["sources"],
            ),
        )
        evidence = dict(
            source_frame=o["frame"],
            video_sha256=ledger["video_sha256"],
            independent_owned_face=f["face_id"],
            own_face_owner=f["entity"],
            validated_full_mask_digest=sel["mask_digest"],
            raw_source_masks=sel["region_evidence"]["sources"],
            alias_queries=trial["query_ids"],
            feature_status="needs_refresh",
            feature_available=False,
            previous_feature_not_reused=True,
            foreign_body_rejections=[],
            component_conflicts=[],
            component_veto_passed=True,
            pose_unchanged=True,
            body_hidden_extent_not_inferred=True,
            visible_supported_joint_indices=[
                j for j in range(17) if o["pose"][j][2] >= 0.5 and supported[j]
            ],
            unsupported_joint_indices=[
                j for j in range(17) if o["pose"][j][2] >= 0.5 and (not supported[j])
            ],
            pose_ownership_verification="unchanged_raw_estimate_not_validated_by_new_mask",
        )
        current.setdefault("observation_region_overrides", {})[anchor] = dict(
            region=region,
            source_box=o["raw_box"],
            previous_override=base.get("observation_region_overrides", {}).get(anchor),
            evidence=evidence,
            reason="install_actual_independently_validated_alias_anchor_region_before_feature_consumption",
        )
        current.setdefault("observation_box_overrides", {})[anchor] = dict(
            effective_box=bb,
            source_box=o["raw_box"],
            previous_override=base.get("observation_box_overrides", {}).get(anchor),
            reason="Actual visible-mask bounding rectangle; no union of detector boxes.",
            region_mask_file=str(mp),
            region_mask_sha256=mh,
            source_frame=o["frame"],
            manually_specified=False,
        )
        change = dict(
            observation=anchor,
            frame=o["frame"],
            entity=o["current_assignment"]["entity"],
            old_box=o["box"],
            new_box=bb,
            feature_status="needs_refresh",
            invalid_joint_indices=[],
        )
        changes.append(change)
        trial.update(accepted=True, output_region=region)
        trials.append(trial)
    if changes:
        current["previous_visible_ownership_before_alias_input_install"] = (
            copy.deepcopy(base.get("maintenance_visible_ownership"))
        )
        current["maintenance_visible_ownership"] = dict(
            changes=changes,
            owners_changed=False,
            raw_observations_preserved=True,
            scope_recompute_required=True,
            features_need_refresh=True,
            method="alias_region_install",
        )
        current["version"] = "alias-input-install"
        current["maintenance_alias_region_install"] = dict(
            changes=changes, pose_unchanged=True, no_entity_union=True
        )
    for k in [
        "entities",
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "secondary_unresolved",
        "face_node_to_entities",
        "face_owner_overrides",
        "face_body_attachments",
        "additional_face_observations",
        "observation_pose_overrides",
        "count",
        "N_main",
        "N_all",
    ]:
        assert current.get(k) == base.get(k), k
    return (
        current,
        dict(trials=trials, changes=changes, selected_anchor_count=len(groups)),
    )


def anatomy_and_perspective(observations, ledger):
    o = copy.deepcopy(observations)
    l = ledger
    poses = {}
    for a in l["observations"]:
        if a.get("raw_pose"):
            poses.setdefault(a["frame"], []).append(np.array(a["raw_pose"]))
    changes = []
    for e in o["persons"]:
        a = e.get("new_track_evidence")
        if not a or a.get("face_frames", 0) > 0:
            continue
        hits = 0
        with np.load(o["candidate_region_bundle"]) as z:
            packed = z["packed"]
            shape = z["shape"]
            for f in e["frames"]:
                rr = o.get("candidate_region_index", {}).get(
                    str(e["person_id"]) + "/" + f
                )
                if rr is None:
                    continue
                mask = np.unpackbits(packed[rr["row"]], axis=1)[
                    :, : int(shape[1])
                ].astype(bool)
                (h, w) = mask.shape
                for pose in poses.get(int(f), []):
                    q = pose[pose[:, 2] >= 0.5, :2].round().astype(int)
                    if len(q) < 5:
                        continue
                    q[:, 0] = q[:, 0].clip(0, w - 1)
                    q[:, 1] = q[:, 1].clip(0, h - 1)
                    if mask[q[:, 1], q[:, 0]].mean() >= 0.75:
                        hits += 1
                        break
        boxes = list(e["frames"].values())
        thin = np.median([(b[2] - b[0]) / max(1, b[3] - b[1]) for b in boxes]) < 0.2
        edge = np.mean([b[0] <= 2 or b[2] >= l["width"] - 2 for b in boxes]) >= 0.8
        if hits < 3 and thin and edge:
            changes.append(
                dict(
                    person=e["person_id"],
                    reason="new_native_only_without_independent_anatomy",
                    pose_frames=hits,
                )
            )
            e["role"] = "unconfirmed"
    sizes = sorted(
        [
            (
                float(np.median([b[3] - b[1] for b in e["frames"].values()])),
                e["person_id"],
            )
            for e in o["persons"]
            if e.get("role", "main") == "main"
        ],
        reverse=True,
    )
    people = {e["person_id"]: e for e in o["persons"]}
    for i in range(1, len(sizes) - 1):
        if sizes[i][0] / max(1, sizes[i + 1][0]) < 3:
            continue
        major = [pid for (_, pid) in sizes[: i + 1]]
        for size, pid in sizes[i + 1 :]:
            e = people[pid]
            total = good = 0
            if (
                np.quantile([b[3] - b[1] for b in e["frames"].values()], 0.95)
                > sizes[i][0] / 2
            ):
                continue
            for f, b in e["frames"].items():
                bs = [people[q]["frames"][f] for q in major if f in people[q]["frames"]]
                if len(bs) < 2:
                    continue
                total += 1
                good += b[3] < np.median([a[1] + (a[3] - a[1]) * 2 / 3 for a in bs])
            if total >= 5 and good / total >= 0.8:
                changes.append(
                    dict(person=pid, reason="perspective_background", frames=total)
                )
                e["role"] = "background"
        break
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["role_changes"] = changes
    return o


def boundary_duplicates(observations, ledger, regions):
    o = copy.deepcopy(observations)
    reg = copy.deepcopy(regions)
    width = ledger["width"]
    changes = []
    retired = set()
    archive = []
    for e in o["persons"]:
        if not e.get("new_track_evidence"):
            continue
        candidates = []
        for t in o["persons"]:
            if t is e or t.get("new_track_evidence"):
                continue
            common = set(e["frames"]) & set(t["frames"])
            hits = []
            for f in common:
                (a, b) = (e["frames"][f], t["frames"][f])
                (aw, bw) = (a[2] - a[0], b[2] - b[0])
                edge = (
                    a[0] <= 2 and b[0] <= 2 or (a[2] >= width - 2 and b[2] >= width - 2)
                )
                horizontal = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                intersection = horizontal * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                area = min(aw * (a[3] - a[1]), bw * (b[3] - b[1]))
                if (
                    edge
                    and max(aw, bw) < 0.06 * width
                    and (horizontal / max(1, aw, bw) > 0.8)
                    and (intersection / max(1, area) > 0.8)
                ):
                    hits.append(f)
            if len(hits) >= 3 and len(hits) / max(1, len(common)) >= 0.8:
                candidates.append((t, hits))
        if len(candidates) != 1:
            continue
        (t, hits) = candidates[0]
        (eid, tid) = (e["person_id"], t["person_id"])
        archive.append({"source": copy.deepcopy(e), "target_before": copy.deepcopy(t)})
        expected = set(e["frames"]) | set(t["frames"])
        for f, box in e["frames"].items():
            idx = o.get("candidate_region_index", {})
            src = f"{eid}/{f}"
            dst = f"{tid}/{f}"
            if f not in t["frames"] or (src in idx and dst not in idx):
                t["frames"][f] = copy.deepcopy(box)
                t.setdefault("frame_sources", {})[f] = copy.deepcopy(
                    e.get("frame_sources", {}).get(f, [])
                )
                if src in idx:
                    idx[dst] = copy.deepcopy(idx[src])
            if src in idx:
                del idx[src]
        assert set(t["frames"]) == expected
        t.setdefault("merged_source_ids", []).append(eid)
        retired.add(eid)
        changes.append(
            {
                "person": eid,
                "target": tid,
                "reason": "duplicate_edge_observations",
                "support_frames": sorted(map(int, hits)),
                "union_frame_count": len(expected),
            }
        )
    o["persons"] = [e for e in o["persons"] if e["person_id"] not in retired]
    o["merged_boundary_archive"] = archive
    o["all_person_count"] = len(o["persons"])
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["candidate_only_not_formal_metrics"] = True
    o["candidate_version"] = "legacy-refinement"
    ids = {e["person_id"] for e in o["persons"]}
    assert all(
        (int(k.split("/")[0]) in ids for k in o.get("candidate_region_index", {}))
    )
    oldindex = observations.get("candidate_region_index", {})
    oldcontours = regions.get("contours", {})
    reg["contours"] = {}
    for k, v in o.get("candidate_region_index", {}).items():
        candidates = [
            q
            for (q, r) in oldindex.items()
            if r.get("row") == v.get("row") and q in oldcontours
        ]
        if k in oldcontours:
            reg["contours"][k] = copy.deepcopy(oldcontours[k])
        elif candidates:
            reg["contours"][k] = copy.deepcopy(oldcontours[candidates[0]])
    reg["index"] = o.get("candidate_region_index", {})
    o["boundary_changes"] = changes
    return (o, reg)


def appearance_pairs(o, l):
    obs = {x["id"]: x for x in l["observations"]}
    cache = {}
    features = {}
    faces = {}
    out = []
    for e in o["persons"]:
        vs = []
        faces[e["person_id"]] = {}
        for f, oid in e.get("observation_ids", {}).items():
            ob = obs.get(oid, {})
            fs = [
                l["faces"][fid]["face_box"]
                for fid in ob.get("face_ids", [])
                if fid in l["faces"]
            ]
            if fs:
                faces[e["person_id"]][f] = fs
            feat = ob.get("feature", {})
            if feat.get("status") != "available":
                continue
            path = feat["vectors_path"]
            if path not in cache:
                cache[path] = np.load(path)["vectors"]
            v = cache[path][feat["row"]["feature_index"]]
            vs.append(v / max(1e-08, np.linalg.norm(v)))
        if vs:
            v = np.mean(vs, axis=0)
            features[e["person_id"]] = v / max(1e-08, np.linalg.norm(v))
    for a, b in itertools.combinations(o["persons"], 2):
        (ai, bi) = (a["person_id"], b["person_id"])
        if ai not in features or bi not in features:
            continue
        score = float(features[ai] @ features[bi])
        conflicts = 0
        for f in set(faces[ai]) & set(faces[bi]):
            for aa in faces[ai][f]:
                for bb in faces[bi][f]:
                    ca = np.array([(aa[0] + aa[2]) / 2, (aa[1] + aa[3]) / 2])
                    cb = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
                    scale = max(1, min(aa[3] - aa[1], bb[3] - bb[1]))
                    conflicts += np.linalg.norm(ca - cb) > 0.5 * scale
        common = set(a["frames"]) & set(b["frames"])
        contain = []
        for f in common:
            aa = a["frames"][f]
            bb = b["frames"][f]
            i = max(0, min(aa[2], bb[2]) - max(aa[0], bb[0])) * max(
                0, min(aa[3], bb[3]) - max(aa[1], bb[1])
            )
            ar = min(
                (aa[2] - aa[0]) * (aa[3] - aa[1]), (bb[2] - bb[0]) * (bb[3] - bb[1])
            )
            contain.append(i / max(1, ar))
        rr = {
            "a": ai,
            "b": bi,
            "score": score,
            "face_conflicts": int(conflicts),
            "face_frames": [len(faces[ai]), len(faces[bi])],
            "common": len(common),
            "contain_fraction": (
                float(np.mean(np.array(contain) >= 0.8)) if contain else None
            ),
        }
        out.append(rr)
    return out


def merge_shared_provenance(observations, regions, probe):
    o = copy.deepcopy(observations)
    reg = copy.deepcopy(regions)
    people = {e["person_id"]: e for e in o["persons"]}
    changes = []
    archive = []

    def sources(e):
        return collections.Counter(
            (
                str(x.get("source_person"))
                for a in e.get("frame_sources", {}).values()
                for x in a
                if x.get("source_person") is not None
            )
        )

    for pair in probe:
        if (
            pair["score"] < 0.8
            or pair["face_conflicts"]
            or pair["a"] not in people
            or (pair["b"] not in people)
        ):
            continue
        (a, b) = (people[pair["a"]], people[pair["b"]])
        if set(a["frames"]) & set(b["frames"]):
            continue
        (sa, sb) = (sources(a), sources(b))
        shared = [k for k in sa.keys() & sb.keys() if min(sa[k], sb[k]) >= 3]
        if not shared:
            continue
        if min(pair["face_frames"]) < 3:
            continue
        (target, source) = sorted((a, b), key=lambda e: e["person_id"])
        (tid, sid) = (target["person_id"], source["person_id"])
        archive.append(copy.deepcopy(source))
        old_frames = set(target["frames"])
        target["frames"].update(copy.deepcopy(source["frames"]))
        for field in ["frame_sources", "observation_ids"]:
            target.setdefault(field, {}).update(copy.deepcopy(source.get(field, {})))
        for key in list(o.get("candidate_region_index", {})):
            if key.startswith(str(sid) + "/"):
                nk = str(tid) + "/" + key.split("/")[1]
                o["candidate_region_index"][nk] = o["candidate_region_index"].pop(key)
                if key in reg.get("contours", {}):
                    reg["contours"][nk] = reg["contours"].pop(key)
        target.setdefault("merged_source_ids", []).append(sid)
        del people[sid]
        changes.append(
            {
                "source": sid,
                "target": tid,
                "reason": "shared_video_provenance_disjoint_frames_body_similarity",
                "body_similarity": pair["score"],
                "shared_source_tracks": shared,
                "face_conflicts": 0,
                "frames_before": [len(old_frames), len(source["frames"])],
                "frames_after": len(target["frames"]),
            }
        )
    o["persons"] = list(people.values())
    o["notes_association_archive"] = archive
    o["notes_association_changes"] = changes
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["all_person_count"] = len(people)
    reg["index"] = o.get("candidate_region_index", {})
    return (o, reg)


def pose_duplicates(o, l):
    out = []
    obs = {a["id"]: a for a in l["observations"]}
    z = None
    for e in o["persons"]:
        if not e.get("new_track_evidence"):
            continue
        if z is None:
            z = np.load(o["candidate_region_bundle"])
            packed = z["packed"]
            (h, w) = map(int, z["shape"])
        for t in o["persons"]:
            if t is e or t.get("new_track_evidence"):
                continue
            common = set(e["frames"]) & set(t["frames"])
            if len(common) < 3:
                continue
            hits = []
            for f in common:
                raw = obs.get(t.get("observation_ids", {}).get(f), {})
                pose = np.array(raw.get("raw_pose", []))
                rec = o["candidate_region_index"].get(str(e["person_id"]) + "/" + f)
                if rec is None or pose.ndim != 2:
                    continue
                valid = pose[:, 2] >= 0.5
                heads = valid[:5]
                if valid.sum() < 5 or heads.sum() < 2:
                    continue
                xy = pose[:, :2].round().astype(int)
                xy[:, 0] = xy[:, 0].clip(0, w - 1)
                xy[:, 1] = xy[:, 1].clip(0, h - 1)
                mask = np.unpackbits(packed[rec["row"]], axis=1)[:, :w]
                support = mask[xy[:, 1], xy[:, 0]]
                if support[valid].mean() >= 0.75 and support[:5][heads].mean() >= 0.75:
                    hits.append(int(f))
            if len(hits) >= 3 and len(hits) / len(common) >= 0.8:
                rr = dict(
                    new=e["person_id"],
                    old=t["person_id"],
                    common=len(common),
                    support=sorted(hits),
                )
                out.append(rr)
    return out


def merge_pose_duplicates(observations, regions, dup):
    o = copy.deepcopy(observations)
    reg = copy.deepcopy(regions)
    people = {e["person_id"]: e for e in o["persons"]}
    changes = []
    archive = []
    for match in dup:
        same = [x for x in dup if x["new"] == match["new"]]
        if len(same) != 1:
            continue
        (sid, tid) = (match["new"], match["old"])
        (e, t) = (people[sid], people[tid])
        archive.append(copy.deepcopy(e))
        union = set(e["frames"]) | set(t["frames"])
        for f, b in e["frames"].items():
            oldk = str(sid) + "/" + f
            newk = str(tid) + "/" + f
            if f not in t["frames"] or oldk in o["candidate_region_index"]:
                t["frames"][f] = copy.deepcopy(b)
                t.setdefault("frame_sources", {})[f] = copy.deepcopy(
                    e.get("frame_sources", {}).get(f, [])
                )
                if f in e.get("observation_ids", {}):
                    t.setdefault("observation_ids", {})[f] = e["observation_ids"][f]
                if oldk in o["candidate_region_index"]:
                    o["candidate_region_index"][newk] = o["candidate_region_index"].pop(
                        oldk
                    )
                if oldk in reg.get("contours", {}):
                    reg["contours"][newk] = reg["contours"].pop(oldk)
        assert set(t["frames"]) == union
        del people[sid]
        changes.append(
            dict(
                match,
                reason="same_frame_unique_head_and_pose_support",
                union_frames=len(union),
            )
        )
    o["persons"] = list(people.values())
    o["new_duplicate_archive"] = archive
    o["new_duplicate_changes"] = changes
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["all_person_count"] = len(people)
    reg["index"] = o["candidate_region_index"]
    return (o, reg)


def persistent_duplicates(o):
    out = []
    for a, b in itertools.combinations(o["persons"], 2):
        common = set(a["frames"]) & set(b["frames"])
        n = min(len(a["frames"]), len(b["frames"]))
        if len(common) < 5 or len(common) / n < 0.9:
            continue
        vals = []
        for f in common:
            (x, y) = (a["frames"][f], b["frames"][f])
            i = max(0, min(x[2], y[2]) - max(x[0], y[0])) * max(
                0, min(x[3], y[3]) - max(x[1], y[1])
            )
            aa = (x[2] - x[0]) * (x[3] - x[1])
            bb = (y[2] - y[0]) * (y[3] - y[1])
            vals.append(i / max(1, aa + bb - i))
        if np.mean(np.array(vals) >= 0.85) < 0.9:
            continue
        out.append(
            dict(
                a=a["person_id"],
                b=b["person_id"],
                common=sorted(map(int, common)),
                iou_min=min(vals),
                iou_mean=float(np.mean(vals)),
                ratio=len(common) / n,
            )
        )
    return out


def merge_persistent_duplicates(observations, regions, matches):
    o = copy.deepcopy(observations)
    reg = copy.deepcopy(regions)
    people = {e["person_id"]: e for e in o["persons"]}
    changes = []
    for pair in matches:
        if pair["a"] not in people or pair["b"] not in people:
            continue
        (a, b) = (people[pair["a"]], people[pair["b"]])
        (target, source) = sorted((a, b), key=lambda e: -len(e["frames"]))
        (sid, tid) = (source["person_id"], target["person_id"])
        if not set(source["frames"]).issubset(target["frames"]):
            o.setdefault("rejected_duplicate_merges", []).append(
                dict(
                    pair,
                    reason="source_has_uncovered_observations",
                    uncovered_frames=sorted(
                        set(source["frames"]) - set(target["frames"]), key=int
                    ),
                )
            )
            continue
        o.setdefault("duplicate_observation_archive", []).append(copy.deepcopy(source))
        for f in source["frames"]:
            target.setdefault("duplicate_evidence", {})[f] = {
                "source_person": sid,
                "box": source["frames"][f],
                "sources": source.get("frame_sources", {}).get(f, []),
            }
            k = str(sid) + "/" + f
            o.get("candidate_region_index", {}).pop(k, None)
            reg.get("contours", {}).pop(k, None)
        del people[sid]
        changes.append(
            dict(
                pair,
                source=sid,
                target=tid,
                reason="persistent_nearly_identical_duplicate_observation",
                geometry_preserved=True,
            )
        )
    o["persons"] = list(people.values())
    o["persistent_duplicate_changes"] = changes
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["all_person_count"] = len(people)
    reg["index"] = o["candidate_region_index"]
    return (o, reg)


def face_scales(o, l):
    faces = collections.defaultdict(list)
    for face in l["faces"].values():
        faces[str(face["frame"])].append(face["face_box"])
    people = o["persons"]
    stats = []
    for e in people:
        vals = []
        for f, b in e["frames"].items():
            for a in faces[f]:
                cx = (a[0] + a[2]) / 2
                cy = (a[1] + a[3]) / 2
                candidates = [
                    t
                    for t in people
                    if f in t["frames"]
                    and t["frames"][f][0] <= cx <= t["frames"][f][2]
                    and (t["frames"][f][1] <= cy <= t["frames"][f][3])
                    and (
                        cy
                        < t["frames"][f][1]
                        + 0.45 * (t["frames"][f][3] - t["frames"][f][1])
                    )
                ]
                if (
                    len(candidates) == 1
                    and candidates[0]["person_id"] == e["person_id"]
                ):
                    vals.append((a[3] - a[1]) / l["height"])
        stats.append(
            dict(
                id=e["person_id"],
                n=len(vals),
                face=float(np.quantile(vals, 0.75)) if vals else None,
                role=e.get("role", "main"),
            )
        )
    return stats


def scene_gap(o, stats):
    faces = sorted(
        [x for x in stats if x["face"] and x["n"] >= 3 and (x["role"] == "main")],
        key=lambda x: x["face"],
    )
    gaps = [(faces[i + 1]["face"] / faces[i]["face"], i) for i in range(len(faces) - 2)]
    changes = []
    gap = max(gaps, default=(0, 0))
    if gap[0] >= 2.5:
        anchors = {x["id"] for x in faces[gap[1] + 1 :]}
        ps = {e["person_id"]: e for e in o["persons"]}
        for e in o["persons"]:
            if e["person_id"] in anchors or e.get("role", "main") != "main":
                continue
            total = good = 0
            for f, b in e["frames"].items():
                aa = [ps[k]["frames"][f] for k in anchors if f in ps[k]["frames"]]
                if len(aa) < 2:
                    continue
                total += 1
                front = [a for a in aa if a[3] - a[1] >= 1.5 * (b[3] - b[1])]
                good += len(front) >= 2 and b[3] < np.median(
                    [a[1] + 0.5 * (a[3] - a[1]) for a in front]
                )
            if total >= 10 and good / total >= 0.8:
                changes.append(
                    {"id": e["person_id"], "support": int(good), "total": total}
                )
    return dict(changes=changes, gap=gap[0])


def apply_scene_gap(observations, probe):
    o = copy.deepcopy(observations)
    bg = {x["id"]: x for x in probe["changes"]}
    for e in o["persons"]:
        if e["person_id"] in bg:
            e["role"] = "background"
            e["role_evidence"] = {
                "type": "scene_face_scale_gap_and_persistent_rear_layer",
                "face_scale_gap": probe["gap"],
                **bg[e["person_id"]],
            }
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    return o


def temporal_roles(o, stats):
    faces = sorted(
        [x for x in stats if x["face"] and x["n"] >= 3 and (x["role"] == "main")],
        key=lambda x: x["face"],
    )
    gaps = [(faces[i + 1]["face"] / faces[i]["face"], i) for i in range(len(faces) - 2)]
    gap = max(gaps, default=(0, 0))
    changes = []
    audit = []
    if gap[0] >= 2.5:
        anchors = {x["id"] for x in faces[gap[1] + 1 :]}
        ps = {p["person_id"]: p for p in o["persons"]}
        for e in o["persons"]:
            if e["person_id"] in anchors or e.get("role", "main") != "main":
                continue
            positive = []
            negative = []
            unknown = []
            for f, b in e["frames"].items():
                aa = [ps[k]["frames"][f] for k in anchors if f in ps[k]["frames"]]
                if len(aa) < 2:
                    unknown.append(int(f))
                    continue
                bh = b[3] - b[1]
                front = [a for a in aa if a[3] - a[1] >= 1.5 * bh]
                if len(front) >= 2 and b[3] < np.median(
                    [a[1] + 0.5 * (a[3] - a[1]) for a in front]
                ):
                    positive.append(int(f))
                elif (
                    sum(
                        (
                            bh >= 0.8 * (a[3] - a[1])
                            and b[3] >= a[1] + 0.8 * (a[3] - a[1])
                            for a in aa
                        )
                    )
                    >= 2
                ):
                    negative.append(int(f))
                else:
                    unknown.append(int(f))
            ev = dict(
                id=e["person_id"],
                positive=sorted(positive),
                contradiction=sorted(negative),
                unknown=sorted(unknown),
            )
            audit.append(ev)
            if len(positive) >= 10 and (not negative):
                changes.append(ev)
    return dict(changes=changes, audit=audit)


def clean_matches(o, rows, vec):
    feats = {}
    out = []
    for e in o["persons"]:
        for kind in ["full", "upper"]:
            ix = [
                i
                for (i, a) in enumerate(rows)
                if a["person"] == e["person_id"] and a["kind"] == kind
            ]
            if not ix:
                continue
            a = vec[ix].mean(0)
            feats[e["person_id"], kind] = a / max(np.linalg.norm(a), 1e-08)
    for a, b in itertools.combinations(o["persons"], 2):
        (ai, bi) = (a["person_id"], b["person_id"])
        common = set(a["frames"]) & set(b["frames"])
        if common:
            continue
        score = {
            k: float(feats[ai, k] @ feats[bi, k])
            for k in ["full", "upper"]
            if (ai, k) in feats and (bi, k) in feats
        }
        if not score:
            continue
        rr = dict(a=ai, b=bi, scores=score)
        out.append(rr)
    return out


def reentry_candidates(o, l, pairs):
    W = l["width"]
    people = {e["person_id"]: e for e in o["persons"]}
    pp = pairs
    best = {}
    out = []
    for p in pp:
        for ai, bi in [(p["a"], p["b"]), (p["b"], p["a"])]:
            best.setdefault(ai, []).append((p["scores"].get("full", -1), bi))
    for k in best:
        best[k].sort(reverse=True)
    for p in pp:
        (ai, bi) = (p["a"], p["b"])
        score = p["scores"].get("full", -1)
        if score < 0.7 or best[ai][0][1] != bi or best[bi][0][1] != ai:
            continue
        margins = [
            score - v[1][0] if len(v) > 1 else None for v in [best[ai], best[bi]]
        ]
        if any((x is not None and x < 0.1 for x in margins)):
            continue
        (a, b) = (people[ai], people[bi])
        af = sorted(map(int, a["frames"]))
        bf = sorted(map(int, b["frames"]))
        if af[-1] > bf[0]:
            (a, b) = (b, a)
            (af, bf) = (bf, af)
        if af[-1] >= bf[0] or l["shot_boundary_evidence"]:
            continue

        def edge(e, fs):
            boxes = [e["frames"][str(f)] for f in fs]
            left = all((b[0] <= 0.02 * W for b in boxes))
            right = all((b[2] >= 0.98 * W for b in boxes))
            return "left" if left else "right" if right else None

        side = edge(a, af[-3:])
        entry = edge(b, bf[:3])
        if not side or side != entry:
            continue
        out.append(
            dict(
                a=a["person_id"],
                b=b["person_id"],
                score=score,
                margins=margins,
                edge=side,
                exit_frames=af[-3:],
                entry_frames=bf[:3],
                gap=bf[0] - af[-1],
            )
        )
    return out


def mixed_candidates(union):
    mixed = []
    for r in union:
        ev = r["evidence"]
        total = sum((x["joints"] for x in ev))
        supported = sum((x["supported"] for x in ev))
        if (
            len(ev) != r["frames"]
            or len(ev) < 3
            or any((x["faces"] for x in ev))
            or (total < 1)
        ):
            continue
        if supported / total < 0.8 or any((len(x["owners"]) < 2 for x in ev)):
            continue
        mixed.append(dict(r, union_support=supported / total))
    return mixed


def clean_features(o, enc):
    z = np.load(o["candidate_region_bundle"])
    (h, w) = map(int, z["shape"])
    packed = z["packed"]
    cap = cv2.VideoCapture(o["video"])
    jobs = {}
    images = []
    meta = []
    for e in o["persons"]:
        if e.get("role", "main") != "main":
            continue
        fs = sorted(
            (
                f
                for f in map(int, e["frames"])
                if str(e["person_id"]) + "/" + str(f) in o["candidate_region_index"]
            )
        )
        selected = (
            [fs[i] for i in sorted({round(j * (len(fs) - 1) / 5) for j in range(6)})]
            if fs
            else []
        )
        for f in selected:
            jobs.setdefault(f, []).append(e)
    for f, es in sorted(jobs.items()):
        cap.set(1, f)
        (ok, im) = cap.read()
        assert ok
        for e in es:
            row = o["candidate_region_index"][str(e["person_id"]) + "/" + str(f)]["row"]
            mask = np.unpackbits(packed[row], axis=1)[:, :w].astype(bool)
            (yy, xx) = np.where(mask)
            if not len(xx):
                continue
            (x, y, X, Y) = (
                int(xx.min()),
                int(yy.min()),
                int(xx.max()) + 1,
                int(yy.max()) + 1,
            )
            for kind, end in [("full", Y), ("upper", int(y + 0.6 * (Y - y)))]:
                if min(X - x, end - y) < 16:
                    continue
                crop = im[y:end, x:X].copy()
                crop[~mask[y:end, x:X]] = 124
                images.append(crop)
                meta.append(
                    dict(person=e["person_id"], frame=f, kind=kind, box=[x, y, X, end])
                )
    cap.release()
    z.close()
    vec = enc.embed(images, batch=24)
    return (meta, vec)


def native_residual(o, cp, tracking, mask_directory):
    mask_directory = Path(mask_directory)
    cores = set(cp["anchors"].values())
    trs = tracking["tracks"]
    cache = {}
    out = []
    for e in o["persons"]:
        if (
            e["person_id"] in cores
            or e.get("new_track_evidence")
            or e.get("role", "main") != "main"
        ):
            continue
        evidence = []
        for f, b in e["frames"].items():
            path = mask_directory / ("f" + f + ".npz")
            if not path.exists():
                continue
            if f not in cache:
                z = np.load(path)
                cache[f] = np.unpackbits(z["packed"], axis=-1)[
                    :, :, : int(z["shape"][2])
                ].astype(bool)
            masks = cache[f]
            (h, w) = masks.shape[1:]
            (x, y, X, Y) = np.round(b).astype(int)
            (x, y) = (max(0, x), max(0, y))
            (X, Y) = (min(w, X), min(h, Y))
            scores = []
            for tr in trs:
                target = cp["anchors"].get(str(tr["id"]))
                if target is None or target == e["person_id"] or f not in tr["sources"]:
                    continue
                mask = masks[tr["sources"][f]]
                coverage = float(mask[y:Y, x:X].mean())
                cx = int((x + X) / 2)
                cy = int((y + Y) / 2)
                center = bool(mask[cy, cx])
                scores.append(
                    dict(
                        target=target, track=tr["id"], coverage=coverage, center=center
                    )
                )
            scores.sort(key=lambda x: -x["coverage"])
            evidence.append(dict(frame=int(f), owners=scores[:3]))
        rr = dict(person=e["person_id"], frames=len(e["frames"]), evidence=evidence)
        out.append(rr)
    return out


def union_support_one(o, l, rr, cp, tracking, mask_directory):
    mask_directory = Path(mask_directory)
    e = next((e for e in o["persons"] if e["person_id"] == rr["person"]))
    obs = {x["id"]: x for x in l["observations"]}
    tracks = tracking["tracks"]
    evidence = []
    for f in e["frames"]:
        path = mask_directory / ("f" + f + ".npz")
        if not path.exists():
            continue
        z = np.load(path)
        masks = np.unpackbits(z["packed"], axis=-1)[:, :, : int(z["shape"][2])].astype(
            bool
        )
        (h, w) = masks.shape[1:]
        ob = obs.get(e.get("observation_ids", {}).get(f), {})
        pose = np.array(ob.get("raw_pose", []))
        pts = (
            pose[pose[:, 2] >= 0.5, :2].round().astype(int)
            if pose.ndim == 2
            else np.empty((0, 2), int)
        )
        if len(pts):
            pts[:, 0] = pts[:, 0].clip(0, w - 1)
            pts[:, 1] = pts[:, 1].clip(0, h - 1)
        support = np.zeros(len(pts), bool)
        owners = []
        for tr in tracks:
            pid = cp["anchors"].get(str(tr["id"]))
            if pid is None or pid == e["person_id"] or f not in tr["sources"]:
                continue
            mask = masks[tr["sources"][f]]
            hits = mask[pts[:, 1], pts[:, 0]]
            support |= hits
            if hits.any():
                owners.append(
                    dict(target=pid, track=tr["id"], joints=np.where(hits)[0].tolist())
                )
        evidence.append(
            dict(
                frame=int(f),
                joints=len(pts),
                supported=int(support.sum()),
                owners=owners,
                faces=ob.get("face_ids", []),
            )
        )
    return dict(person=rr["person"], frames=len(e["frames"]), evidence=evidence)


def install(
    observations, regions, roles, reentry, mixed, tracking, mask_directory, output
):
    o = copy.deepcopy(observations)
    reg = copy.deepcopy(regions)
    dst = Path(output)
    dst.mkdir(parents=True, exist_ok=True)
    mask_directory = Path(mask_directory)
    people = {p["person_id"]: p for p in o["persons"]}
    changes = []
    for ev in roles["changes"]:
        e = people[ev["id"]]
        e["role"] = "background"
        e["role_evidence"] = {
            "type": "persistent_rear_layer_with_no_foreground_contradiction",
            **ev,
        }
        changes.append(
            dict(
                type="temporal_role",
                person=e["person_id"],
                support=len(ev["positive"]),
                contradiction=len(ev["contradiction"]),
            )
        )
    for ev in reentry:
        (a, b) = (people[ev["a"]], people[ev["b"]])
        assert not set(a["frames"]) & set(b["frames"])
        o.setdefault("reentry_archive", []).append(copy.deepcopy(b))
        a["frames"].update(copy.deepcopy(b["frames"]))
        for field in ["frame_sources", "observation_ids"]:
            a.setdefault(field, {}).update(copy.deepcopy(b.get(field, {})))
        for f in b["frames"]:
            oldk = str(b["person_id"]) + "/" + f
            newk = str(a["person_id"]) + "/" + f
            if oldk in o["candidate_region_index"]:
                o["candidate_region_index"][newk] = o["candidate_region_index"].pop(
                    oldk
                )
            if oldk in reg["contours"]:
                reg["contours"][newk] = reg["contours"].pop(oldk)
        del people[b["person_id"]]
        changes.append(dict(type="boundary_reentry", **ev))
    for ev in mixed:
        e = people[ev["person"]]
        o.setdefault("mixed_observation_archive", []).append(
            {
                "observation": copy.deepcopy(e),
                "ownership_evidence": ev,
                "unexplained_joint_count": sum(
                    (x["joints"] - x["supported"] for x in ev["evidence"])
                ),
            }
        )
        tracks = {t["id"]: t for t in tracking["tracks"]}
        z = np.load(o["candidate_region_bundle"])
        packed = list(z["packed"])
        (h, w) = map(int, z["shape"])
        restored = []
        for fr in ev["evidence"]:
            f = str(fr["frame"])
            raw = np.load(mask_directory / ("f" + f + ".npz"))
            ms = np.unpackbits(raw["packed"], axis=-1)[
                :, :, : int(raw["shape"][2])
            ].astype(bool)
            for owner in fr["owners"]:
                tid = owner["target"]
                t = people.get(tid)
                if t is None or f in t["frames"] or len(owner["joints"]) < 2:
                    continue
                tr = tracks[owner["track"]]
                mask = ms[tr["sources"][f]]
                (yy, xx) = np.where(mask)
                assert len(xx)
                box = [
                    int(xx.min()),
                    int(yy.min()),
                    int(xx.max()) + 1,
                    int(yy.max()) + 1,
                ]
                t["frames"][f] = box
                t.setdefault("frame_sources", {})[f] = [
                    dict(
                        source="native_continuous_mask",
                        track=owner["track"],
                        frame=int(f),
                        raw_mask_index=tr["sources"][f],
                        repair_evidence="mixed_observation_joint_support",
                    )
                ]
                row = len(packed)
                packed.append(np.packbits(mask, axis=1))
                nk = str(tid) + "/" + f
                o["candidate_region_index"][nk] = {
                    "row": row,
                    "box": box,
                    "source_core": "native:" + str(owner["track"]),
                    "disputed_pixels": 0,
                }
                (cc, _) = cv2.findContours(
                    mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                reg["contours"][nk] = [
                    cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist()
                    for c in cc
                    if len(c) >= 3
                ]
                restored.append(
                    dict(
                        person=tid,
                        frame=int(f),
                        track=owner["track"],
                        pixel_count=int(mask.sum()),
                    )
                )
            oldk = str(e["person_id"]) + "/" + f
            o["candidate_region_index"].pop(oldk, None)
            reg["contours"].pop(oldk, None)
        np.savez_compressed(
            dst / "regions.npz", packed=np.stack(packed), shape=np.array([h, w])
        )
        o["candidate_region_bundle"] = str(dst / "regions.npz")
        del people[e["person_id"]]
        changes.append(
            dict(
                type="mixed_observation_routing",
                person=e["person_id"],
                support=ev["union_support"],
                restored=restored,
                unexplained_joints_retained=True,
            )
        )
    o["persons"] = list(people.values())
    o["appearance_refinement_changes"] = changes
    o["person_count"] = sum((e.get("role", "main") == "main" for e in o["persons"]))
    o["all_person_count"] = len(people)
    reg["index"] = o["candidate_region_index"]
    o["regions_path"] = str(dst / "REGIONS.json")
    appearance_pipeline_save(dst / "REGIONS.json", reg)
    appearance_pipeline_save(dst / "observations.json", o)
    return o


def run(observations, regions, ledger, core, tracking, mask_directory, encoder, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    o = anatomy_and_perspective(observations, ledger)
    (o, reg) = boundary_duplicates(o, ledger, regions)
    pairs = appearance_pairs(o, ledger)
    appearance_pipeline_save(out / "APPEARANCE_PAIRS.json", pairs)
    (o, reg) = merge_shared_provenance(o, reg, pairs)
    duplicates = pose_duplicates(o, ledger)
    appearance_pipeline_save(out / "POSE_DUPLICATES.json", duplicates)
    (o, reg) = merge_pose_duplicates(o, reg, duplicates)
    duplicates = persistent_duplicates(o)
    appearance_pipeline_save(out / "PERSISTENT_DUPLICATES.json", duplicates)
    (o, reg) = merge_persistent_duplicates(o, reg, duplicates)
    stats = face_scales(o, ledger)
    appearance_pipeline_save(out / "FACE_SCALE.json", stats)
    o = apply_scene_gap(o, scene_gap(o, stats))
    role = temporal_roles(o, stats)
    appearance_pipeline_save(out / "TEMPORAL_ROLE.json", role)
    (rows, vectors) = clean_features(o, encoder)
    appearance_pipeline_save(out / "CLEAN_ROWS.json", rows)
    np.savez_compressed(out / "CLEAN_VECTORS.npz", vectors=vectors)
    pairs = clean_matches(o, rows, vectors)
    appearance_pipeline_save(out / "CLEAN_MATCHES.json", pairs)
    residual = native_residual(o, core, tracking, mask_directory)
    appearance_pipeline_save(out / "NATIVE_RESIDUAL.json", residual)
    union = [
        union_support_one(o, ledger, r, core, tracking, mask_directory)
        for r in residual
    ]
    appearance_pipeline_save(out / "UNION_SUPPORT.json", union)
    reentry = reentry_candidates(o, ledger, pairs)
    mixed = mixed_candidates(union)
    appearance_pipeline_save(out / "REENTRY.json", reentry)
    appearance_pipeline_save(out / "MIXED.json", mixed)
    final = install(
        o, reg, role, reentry, mixed, tracking, mask_directory, out / "final"
    )
    appearance_pipeline_save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=final["person_count"],
            reference_used=False,
            labels_used=False,
        ),
    )
    return final


from evaluation.video import frames
from evaluation.detection.observations import Regions
from evaluation.detection.observations import save
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation.detection.fresh import POLICY
from evaluation.detection.fresh import geom_face
from evaluation.detection.fresh import box_ios
from evaluation.detection.fresh import core
from evaluation.detection.fresh import hits
from evaluation.detection.fresh import region_recovery_iou as iou
from evaluation.detection.fresh import ios
from evaluation.detection.fresh import region_recovery_bbox as bbox
from evaluation.detection.observations import read as alias_probe_read
from evaluation import save as appearance_pipeline_save
