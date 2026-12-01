from pathlib import Path
import copy
import itertools
import numpy as np
import shutil
import time

from evaluation.video import read_frames


def _sample(values, count):
    return [
        values[i]
        for i in np.linspace(0, len(values) - 1, min(count, len(values))).astype(int)
    ]


def _checkpoint(callback, value):
    if callback is not None:
        callback(value)


class PackedMasks:

    def __init__(self, o):
        (self.o, self.cache, self.shape) = (o, {}, None)
        self._bundle(o["candidate_region_bundle"])

    def _bundle(self, name):
        name = str(Path(name))
        if name not in self.cache:
            with np.load(name, allow_pickle=False) as z:
                (shape, packed) = (z["shape"], z["packed"])
            if (
                shape.ndim != 1
                or len(shape) not in (2, 3)
                or shape.dtype.kind not in "iu"
            ):
                raise ValueError("Invalid packed mask shape: " + name)
            (h, w) = map(int, shape[-2:])
            n = int(shape[0]) if len(shape) == 3 else len(packed)
            if (
                h <= 0
                or w <= 0
                or n < 0
                or (packed.dtype != np.uint8)
                or (packed.shape != (n, h, (w + 7) // 8))
            ):
                raise ValueError("Packed mask dimensions/dtype differ: " + name)
            if self.shape is not None and self.shape != (h, w):
                raise ValueError("Extra bundle dimensions differ: " + name)
            self.shape = (h, w)
            self.cache[name] = packed
        return self.cache[name]

    def packed(self, key):
        entry = self.o["candidate_region_index"].get(key)
        if entry is None:
            return None
        row = entry["row"]
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or row < 0:
            raise ValueError("Invalid packed mask row: " + key)
        pack = self._bundle(
            entry.get("extra_bundle") or self.o["candidate_region_bundle"]
        )
        if row >= len(pack):
            raise ValueError("Packed mask row out of range: " + key)
        return pack[row]

    def mask(self, pid, frame):
        packed = self.packed(str(pid) + "/" + str(frame))
        if packed is None:
            return None
        return np.unpackbits(packed, axis=-1)[:, : self.shape[1]].astype(bool)


def owned_faces(o, dense):
    result = {p["person_id"]: [] for p in o["persons"]}
    for r in dense["frames"]:
        (h, w) = r["shape"]
        for p in o["persons"]:
            box = p["frames"].get(str(r["frame"]))
            if not box:
                continue
            faces = [
                x
                for x in r["faces"]
                if inter(x["box"], box) / max(1, inter(x["box"], [0, 0, w, h])) > 0.6
            ]
            if len(faces) == 1:
                result[p["person_id"]].append(dict(frame=r["frame"], **faces[0]))
    return result


def crop_faces(o, detector, checkpoint=None):
    import cv2

    ps = [p for p in o["persons"] if p.get("role", "main") != "main"]
    tasks = {p["person_id"]: _sample(sorted(map(int, p["frames"])), 5) for p in ps}
    result = dict(rows=[], tasks=tasks)
    _checkpoint(checkpoint, result)
    indices = {f for fs in tasks.values() for f in fs}
    images = read_frames(o["video"], indices) if indices else {}
    for p in ps:
        for f in tasks[p["person_id"]]:
            im = images[f]
            (h, w) = im.shape[:2]
            box = p["frames"][str(f)]
            (x, y, right, bottom) = np.rint(box).astype(int)
            (x, y, right, bottom) = (
                max(0, x),
                max(0, y),
                min(w, right),
                min(h, bottom),
            )
            crop = im[y:bottom, x:right]
            if not crop.size:
                continue
            scale = max(1, 480 / crop.shape[0])
            big = cv2.resize(crop, None, fx=scale, fy=scale)
            faces = [
                dict(
                    box=(np.array(a["box"]) / scale + np.array([x, y, x, y])).tolist(),
                    px=float(a["px"] / scale),
                    det=float(a["det"]),
                )
                for a in detector.detect(big)
                if a["box"][1] < big.shape[0] * 0.5
            ]
            result["rows"].append(
                dict(pid=p["person_id"], frame=f, faces=faces, box=box)
            )
            _checkpoint(checkpoint, result)
    return result


def cut_scan(o, dense):
    (out, frames) = ([], dense["frames"])
    for i, r in enumerate(frames):
        if r["pixel_change"] < 25:
            continue
        for p in o["persons"]:
            fs = list(map(int, p["frames"]))
            if p.get("role", "main") != "main" or not min(fs) < r["frame"] < max(fs):
                continue
            groups = []
            for seq in (frames[max(0, i - 5) : i], frames[i : i + 6]):
                group = []
                for fr in seq:
                    box = p["frames"].get(str(fr["frame"]))
                    if not box:
                        continue
                    faces = [
                        fa
                        for fa in fr["faces"]
                        if inter(fa["box"], box) / max(1, area(fa["box"])) > 0.35
                    ]
                    if len(faces) == 1:
                        group.append(dict(frame=fr["frame"], **faces[0]))
                groups.append(group)
            (a, b) = groups
            if min(len(a), len(b)) < 2:
                continue

            def intra(v):
                z = np.array([x["vector"] for x in v])
                scores = z @ z.T
                return float(np.median(scores[np.triu_indices(len(z), 1)]))

            cross = similarity(a, b)
            if min(intra(a), intra(b)) < 0.7 or cross > 0.15:
                continue
            out.append(
                dict(
                    pid=p["person_id"],
                    boundary=r["frame"],
                    change=r["pixel_change"],
                    pre=len(a),
                    post=len(b),
                    cross=cross,
                )
            )
    return out


def mask_motion(sampled, crop, actions, checkpoint=None):
    import cv2

    masks = PackedMasks(sampled)
    (h, w) = masks.shape
    out = []
    _checkpoint(checkpoint, out)
    for action in actions:
        p = next((p for p in sampled["persons"] if p["person_id"] == action["pid"]))
        if p["role"] != "background":
            continue
        normalized = []
        for r in crop["rows"]:
            if r["pid"] != p["person_id"]:
                continue
            mask = masks.mask(p["person_id"], r["frame"])
            if mask is None:
                continue
            (x, y, right, bottom) = np.rint(r["box"]).astype(int)
            roi = mask[max(0, y) : min(h, bottom), max(0, x) : min(w, right)]
            if roi.size:
                normalized.append(
                    cv2.resize(
                        roi.astype("uint8"), (64, 128), interpolation=cv2.INTER_NEAREST
                    )
                    > 0
                )
        values = [
            float(np.logical_xor(a, b).mean())
            for (a, b) in itertools.combinations(normalized, 2)
        ]
        out.append(
            dict(
                pid=p["person_id"],
                motion=float(np.mean(values)) if values else 0,
                coverage=len(p["frames"]) / sampled["frame_count"],
            )
        )
        _checkpoint(checkpoint, out)
    return out


def shot_body(restored, dense, body_encoder, checkpoint=None):
    import cv2

    (tasks, cuts) = ([], [])
    for r in dense["frames"]:
        t = r["frame"]
        if r["pixel_change"] < 35:
            continue
        fs = [t - 8, t - 4, t + 4, t + 8]
        owners = [
            [
                p
                for p in restored["persons"]
                if p.get("role", "main") == "main" and str(f) in p["frames"]
            ]
            for f in fs
        ]
        if not all((len(x) == 1 for x in owners)):
            continue
        ids = [x[0]["person_id"] for x in owners]
        if len(set(ids)) != 1:
            continue
        cuts.append(dict(pid=ids[0], cut=t, frames=fs))
        tasks.extend(
            (
                dict(pid=ids[0], frame=f, box=p[0]["frames"][str(f)])
                for (f, p) in zip(fs, owners)
            )
        )
    result = dict(cuts=cuts, rows=[], tasks=tasks)
    _checkpoint(checkpoint, result)
    if not tasks:
        return result
    images = read_frames(restored["video"], {t["frame"] for t in tasks})
    (masks, crops) = (PackedMasks(restored), [])
    (h, w) = masks.shape
    for task in tasks:
        mask = masks.mask(task["pid"], task["frame"])
        if mask is None:
            continue
        im = images[task["frame"]].copy()
        if im.shape[:2] != (h, w):
            raise ValueError("Video and shot mask dimensions differ")
        im[~mask] = 127
        (x, y, right, bottom) = np.rint(task["box"]).astype(int)
        crop = im[max(0, y) : min(h, bottom), max(0, x) : min(w, right)]
        if not crop.size:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
        hist = hist / max(1, np.linalg.norm(hist))
        result["rows"].append(dict(task, hist=hist.tolist()))
        crops.append(crop)
        _checkpoint(checkpoint, result)
    if crops:
        vectors = np.asarray(body_encoder.embed(crops))
        if (
            vectors.ndim != 2
            or len(vectors) != len(crops)
            or (not np.isfinite(vectors).all())
        ):
            raise ValueError("Body encoder returned invalid vectors")
        for row, vector in zip(result["rows"], vectors):
            row["vector"] = vector.tolist()
        _checkpoint(checkpoint, result)
    return result


def interleave_scan(o, dense):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    (fe, out) = (owned_faces(o, dense), [])
    for a, b in itertools.combinations(ps, 2):
        if set(a["frames"]) & set(b["frames"]):
            continue
        seq = sorted(
            [(int(f), 0, v) for (f, v) in a["frames"].items()]
            + [(int(f), 1, v) for (f, v) in b["frames"].items()]
        )
        edges = [
            (x, y) for (x, y) in zip(seq, seq[1:]) if x[1] != y[1] and y[0] - x[0] <= 2
        ]
        if len(edges) < 4:
            continue
        overlap = float(np.median([iou(x[2], y[2]) for (x, y) in edges]))
        if overlap < 0.5:
            continue
        out.append(
            dict(
                a=a["person_id"],
                b=b["person_id"],
                iou=overlap,
                edges=len(edges),
                face=similarity(fe[a["person_id"]], fe[b["person_id"]]),
            )
        )
    return out


def duplicate_scan(o, checkpoint=None):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    (masks, out) = (PackedMasks(o), [])
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    _checkpoint(checkpoint, out)
    for a, b in itertools.combinations(ps, 2):
        fs = sorted(set(a["frames"]) & set(b["frames"]), key=int)
        if len(fs) < 5:
            continue
        containment = float(
            np.median(
                [
                    inter(a["frames"][f], b["frames"][f])
                    / max(1, min(area(a["frames"][f]), area(b["frames"][f])))
                    for f in fs
                ]
            )
        )
        if containment < 0.65:
            continue
        rows = []
        for f in _sample(fs, 9):
            (x, y) = (
                masks.packed(str(a["person_id"]) + "/" + f),
                masks.packed(str(b["person_id"]) + "/" + f),
            )
            if x is None or y is None or x.shape != y.shape:
                continue
            (aa, bb, ov) = (
                int(lookup[x].sum()),
                int(lookup[y].sum()),
                int(lookup[x & y].sum()),
            )
            rows.append(
                dict(
                    frame=int(f),
                    a=aa,
                    b=bb,
                    intersection=ov,
                    containment=ov / max(1, min(aa, bb)),
                    iou=ov / max(1, aa + bb - ov),
                )
            )
        out.append(
            dict(
                a=a["person_id"],
                b=b["person_id"],
                frames_a=len(a["frames"]),
                frames_b=len(b["frames"]),
                common=len(fs),
                box_containment=containment,
                rows=rows,
            )
        )
        _checkpoint(checkpoint, out)
    return out


def _roi(mask, box):
    (x, y, right, bottom) = np.rint(box).astype(int)
    return mask[
        max(0, y) : min(mask.shape[0], bottom), max(0, x) : min(mask.shape[1], right)
    ]


def alias_scan(o, dense, duplicates, checkpoint=None):
    ps = {p["person_id"]: p for p in o["persons"]}
    (masks, out) = (PackedMasks(o), [])
    _checkpoint(checkpoint, out)
    for item in duplicates:
        if item["box_containment"] < 0.95:
            continue
        (a, b) = sorted([ps[item["a"]], ps[item["b"]]], key=lambda p: len(p["frames"]))
        if (
            len(a["frames"]) > len(b["frames"]) * 0.5
            or item["common"] < len(a["frames"]) * 0.9
        ):
            continue
        (shared, conflicts, support) = ([], [], [])
        for r in dense["frames"]:
            (aa, bb) = (
                a["frames"].get(str(r["frame"])),
                b["frames"].get(str(r["frame"])),
            )
            if not aa or not bb:
                continue
            (h, w) = r["shape"]
            fa = [
                z
                for z in r["faces"]
                if inter(z["box"], aa) / max(1, inter(z["box"], [0, 0, w, h])) > 0.6
            ]
            fb = [
                z
                for z in r["faces"]
                if inter(z["box"], bb) / max(1, inter(z["box"], [0, 0, w, h])) > 0.6
            ]
            if len(fa) == 1 and len(fb) == 1 and (fa[0]["box"] == fb[0]["box"]):
                shared.append(r["frame"])
            elif fa:
                conflicts.append(r["frame"])
        for f in a["frames"]:
            if f not in b["frames"]:
                continue
            mask = masks.mask(b["person_id"], f)
            if mask is None:
                continue
            roi = _roi(mask, a["frames"][f])
            support.append(float(roi.mean()) if roi.size else 0)
        out.append(
            dict(
                source=a["person_id"],
                target=b["person_id"],
                shared=shared,
                conflicts=conflicts,
                mask_box_support=float(np.median(support)) if support else 0,
                containment=item["box_containment"],
                common=item["common"],
                n=len(a["frames"]),
            )
        )
        _checkpoint(checkpoint, out)
    return out


def alias_masks(o, aliases, checkpoint=None):
    ps = {p["person_id"]: p for p in o["persons"]}
    (masks, out) = (PackedMasks(o), [])
    _checkpoint(checkpoint, out)
    for r in aliases:
        (a, b) = (ps[r["source"]], ps[r["target"]])
        ownership = []
        for f in _sample(sorted(a["frames"], key=int), 9):
            (x, y, right, bottom) = np.rint(a["frames"][f]).astype(int)
            counts = {}
            for q in ps.values():
                if q["person_id"] == a["person_id"] or q.get("role", "main") != "main":
                    continue
                mask = masks.mask(q["person_id"], f)
                if mask is not None:
                    counts[q["person_id"]] = int(
                        _roi(mask, [x, y, right, bottom]).sum()
                    )
            (total, target) = (sum(counts.values()), counts.get(b["person_id"], 0))
            ownership.append(
                dict(
                    frame=int(f),
                    target=target,
                    total=total,
                    purity=target / max(1, total),
                    coverage=target / max(1, int((right - x) * (bottom - y))),
                )
            )
        out.append(
            dict(
                r,
                ownership=ownership,
                median_purity=float(np.median([x["purity"] for x in ownership])),
                median_coverage=float(np.median([x["coverage"] for x in ownership])),
            )
        )
        _checkpoint(checkpoint, out)
    return out


def depth_scan(o, dense, crop, checkpoint=None):
    import cv2

    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    (out, candidates) = ([], [])
    _checkpoint(checkpoint, out)
    if len(ps) < 4:
        return out
    for p in ps:
        near = []
        for f, box in p["frames"].items():
            other = [q["frames"][f] for q in ps if q is not p and f in q["frames"]]
            if len(other) < 3:
                continue
            mh = float(np.median([z[3] - z[1] for z in other]))
            mb = float(np.median([z[3] for z in other]))
            if box[3] - box[1] < 0.4 * mh and mb - box[3] > 0.25 * mh:
                near.append(int(f))
        if len(near) >= len(p["frames"]) * 0.7:
            candidates.append((p, near))
    tasks = []
    for p, fs in candidates:
        faces = []
        for r in dense["frames"]:
            box = p["frames"].get(str(r["frame"]))
            if box is None:
                continue
            (h, w) = r["shape"]
            faces.extend(
                (
                    z
                    for z in r["faces"]
                    if inter(z["box"], box) / max(1, inter(z["box"], [0, 0, w, h]))
                    > 0.6
                    and z.get("px", 0) >= 14
                    and (z.get("det", 0) >= 0.7)
                )
            )
        faces.extend(
            (
                z
                for r in crop["rows"]
                if r["pid"] == p["person_id"]
                for z in r["faces"]
                if z["px"] >= 14 and z["det"] >= 0.7
            )
        )
        if len(faces) < 2:
            tasks.append((p, _sample(fs, 3), len(faces)))
    if not tasks:
        return out
    images = read_frames(o["video"], {f for (p, fs, nf) in tasks for f in fs})

    def sharp(p, f):
        box = p["frames"].get(str(f))
        if box is None:
            return None
        im = images[f]
        (h, w) = im.shape[:2]
        (x, y, right, bottom) = np.rint(box).astype(int)
        (dx, yy) = (max(1, int((right - x) * 0.15)), y + int((bottom - y) * 0.3))
        roi = im[max(0, y + 2) : min(h, yy), max(0, x + dx) : min(w, right - dx)]
        if roi.size < 150:
            return None
        roi = cv2.resize(roi, (96, 96), interpolation=cv2.INTER_LINEAR)
        return float(
            cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        )

    for p, fs, nf in tasks:
        measured = []
        for f in fs:
            (s, bg) = (sharp(p, f), [])
            for q in ps:
                if q is p or str(f) not in q["frames"]:
                    continue
                value = sharp(q, f)
                if value is not None:
                    bg.append(value)
            if s is not None and bg:
                measured.append(
                    dict(
                        frame=f,
                        sharpness=s,
                        main_sharpness=float(np.median(bg)),
                        ratio=float(s / max(1, np.median(bg))),
                    )
                )
        out.append(
            dict(
                pid=p["person_id"], faces=nf, frames=len(p["frames"]), evidence=measured
            )
        )
        _checkpoint(checkpoint, out)
    return out


FIELDS = ("frames", "frame_sources", "observation_ids", "region_keys")


def _finish(n, actions):
    n["person_count"] = sum((p.get("role", "main") == "main" for p in n["persons"]))
    n.setdefault("baseline_actions", []).extend(actions)
    return n


def sample_frames(observations):
    n = copy.deepcopy(observations)
    actions = []
    for p in n["persons"]:
        if p.get("role") != "background_low_visual_support":
            continue
        a = next(
            (
                a
                for a in observations.get("base_actions", [])
                if a["type"] == "mask_area_background_evidence"
                and a["person"] == p["person_id"]
            ),
            None,
        )
        if not a:
            continue
        fill = float(np.median([x["fill"] for x in a["area_frames"]]))
        span = len(p["frames"]) / observations["frame_count"]
        if fill >= 0.3 and span >= 0.7 and (a["relative_pixels"] >= 0.1):
            p["role"] = "main"
            actions.append(
                dict(
                    type="persistent_non_sparse_body",
                    pid=p["person_id"],
                    fill=fill,
                    coverage=span,
                )
            )
    n["baseline_actions"] = []
    n["algorithm_version"] = "base_refined"
    return _finish(n, actions)


def _good(crop, pid, px=14, det=0.7):
    return [
        r
        for r in crop["rows"]
        if r["pid"] == pid
        and len(r["faces"]) == 1
        and (r["faces"][0]["px"] >= px)
        and (r["faces"][0]["det"] >= det)
    ]


def crop_restore(observations, crop, candidate=False):
    (n, actions) = (copy.deepcopy(observations), [])
    for p in n["persons"]:
        eligible = (
            p.get("role", "main") != "main"
            if candidate
            else p.get("role") == "background_low_visual_support"
        )
        if not eligible:
            continue
        good = _good(crop, p["person_id"])
        if len(good) >= 3:
            p["role"] = "main"
            actions.append(
                dict(
                    type="upscaled_independent_face_support",
                    pid=p["person_id"],
                    evidence=good,
                )
            )
    return _finish(n, actions)


def _split(n, p, boundary):
    selected = [f for f in p["frames"] if int(f) >= boundary]
    if min(len(selected), len(p["frames"]) - len(selected)) < 4:
        return None
    q = copy.deepcopy(p)
    pid = max((p["person_id"] for p in n["persons"])) + 1
    q["person_id"] = pid
    n.setdefault("base_2_archive", []).append(copy.deepcopy(p))
    for field in FIELDS:
        if isinstance(p.get(field), dict):
            q[field] = {f: p[field].pop(f) for f in selected if f in p[field]}
    index = n["candidate_region_index"]
    for f in selected:
        old = str(p["person_id"]) + "/" + f
        if old in index:
            index[str(pid) + "/" + f] = index.pop(old)
    n["persons"].append(q)
    return pid


def split_safe(observations, cuts):
    (n, actions) = (copy.deepcopy(observations), [])
    for cut in cuts:
        if cut["cross"] >= 0 or cut["change"] < 60 or min(cut["pre"], cut["post"]) < 4:
            continue
        p = next((p for p in n["persons"] if p["person_id"] == cut["pid"]))
        pid = _split(n, p, cut["boundary"])
        if pid is not None:
            actions.append(
                dict(
                    type="strong_cut_incompatible_faces",
                    source=p["person_id"],
                    new=pid,
                    evidence=cut,
                )
            )
    return _finish(n, actions)


def _merge(n, ps, p, q):
    (pid, qid) = (p["person_id"], q["person_id"])
    n.setdefault("base_2_archive", []).append(copy.deepcopy(p))
    for field in FIELDS:
        if isinstance(p.get(field), dict):
            q.setdefault(field, {}).update(p[field])
    index = n["candidate_region_index"]
    for f in p["frames"]:
        old = str(pid) + "/" + f
        if old in index:
            index[str(qid) + "/" + f] = index.pop(old)
    del ps[pid]


def postcut_merge(observations, dense):
    (n, actions) = (copy.deepcopy(observations), [])
    newids = {
        a["new"]
        for a in n.get("base_actions", [])
        if a["type"] == "scene_cut_identity_change_actual_mask_recovery"
    }
    ps = {p["person_id"]: p for p in n["persons"]}
    fe = owned_faces(n, dense)
    for pid in newids:
        if pid not in ps or len(fe[pid]) < 6:
            continue
        (p, candidates) = (ps[pid], [])
        for qid, q in ps.items():
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or set(p["frames"]) & set(q["frames"])
                or (len(fe[qid]) < 6)
            ):
                continue
            candidates.append((similarity(fe[pid], fe[qid]), qid))
        candidates.sort(reverse=True)
        if (
            not candidates
            or candidates[0][0] < 0.6
            or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.15)
        ):
            continue
        (sf, qid) = candidates[0]
        _merge(n, ps, p, ps[qid])
        actions.append(
            dict(
                type="post_cut_reappearance",
                source=pid,
                target=qid,
                face=sf,
                candidates=candidates,
            )
        )
    n["persons"] = list(ps.values())
    return _finish(n, actions)


def refine_geometry(observations, crop, motions, shot):
    (n, actions) = (copy.deepcopy(observations), [])
    for p in n["persons"]:
        if p.get("role") != "background":
            continue
        good = _good(crop, p["person_id"], 17, 0.85)
        motion = next((x["motion"] for x in motions if x["pid"] == p["person_id"]), 0)
        if (
            len(good) >= 3
            and motion >= 0.15
            and (len(p["frames"]) / n["frame_count"] >= 0.3)
        ):
            p["role"] = "main"
            actions.append(
                dict(
                    type="articulated_body_and_stable_face",
                    pid=p["person_id"],
                    motion=motion,
                    evidence=good,
                )
            )
    for cut in shot["cuts"]:
        rr = [
            next(
                (r for r in shot["rows"] if r["pid"] == cut["pid"] and r["frame"] == f),
                None,
            )
            for f in cut["frames"]
        ]
        if any((x is None for x in rr)):
            continue
        a = np.array([x["vector"] for x in rr[:2]])
        b = np.array([x["vector"] for x in rr[2:]])
        cross = float(np.max(a @ b.T))
        if min(float(a[0] @ a[1]), float(b[0] @ b[1])) < 0.9 or cross >= 0.35:
            continue
        p = next((p for p in n["persons"] if p["person_id"] == cut["pid"]), None)
        if p is None:
            raise ValueError("Shot owner from the restored stage absent after merging: " + str(cut["pid"]))
        pid = _split(n, p, cut["cut"])
        if pid is not None:
            actions.append(
                dict(
                    type="stable_body_shot_change",
                    source=p["person_id"],
                    new=pid,
                    cross=cross,
                    cut=cut,
                )
            )
    return _finish(n, actions)


def interleave_merge(observations, pairs):
    (n, actions) = (copy.deepcopy(observations), [])
    ps = {p["person_id"]: p for p in n["persons"]}
    for e in pairs:
        if (
            e["face"] is None
            or e["face"] < 0.35
            or e["a"] not in ps
            or (e["b"] not in ps)
        ):
            continue
        (a, b) = (ps[e["a"]], ps[e["b"]])
        if set(a["frames"]) & set(b["frames"]):
            continue
        (p, q) = sorted([a, b], key=lambda p: len(p["frames"]))
        _merge(n, ps, p, q)
        actions.append(
            dict(
                type="repeated_continuous_track_id_interleave",
                source=p["person_id"],
                target=q["person_id"],
                evidence=e,
            )
        )
    n["persons"] = list(ps.values())
    return _finish(n, actions)


class ModelEvidence:

    def __init__(self, runtime, body_encoder):
        (self.runtime, self.body_encoder) = (runtime, body_encoder)

    def dense(self, o):
        from evaluation.video import dense_faces

        models = self.runtime.video_models()
        return dense_faces(o, models["det"], models["ada"])

    def crop(self, o, checkpoint):
        return crop_faces(o, self.runtime.video_models()["det"], checkpoint=checkpoint)

    def motion(self, o, crop, actions, checkpoint):
        return mask_motion(o, crop, actions, checkpoint=checkpoint)

    def shot(self, o, dense, checkpoint):
        return shot_body(o, dense, self.body_encoder, checkpoint=checkpoint)

    def depth(self, o, dense, crop, checkpoint):
        return depth_scan(o, dense, crop, checkpoint=checkpoint)


def _input(observations, base):
    n = copy.deepcopy(observations)
    if n.get("algorithm_version") != "base" or "base_refined" not in (
        n.get("count_release"),
        n.get("candidate_revision"),
    ):
        raise ValueError(
            "Expected base_refined observations, not an intermediate or final base"
        )
    if "baseline_actions" in n:
        raise ValueError("Input already contains base_refined refinement")
    if not isinstance(n.get("frame_count"), int) or n["frame_count"] <= 0:
        raise ValueError("Invalid frame_count")
    persons = n["persons"]
    if len({p["person_id"] for p in persons}) != len(persons):
        raise ValueError("Duplicate person IDs")
    for p in persons:
        if not p["frames"] or any(
            (not 0 <= int(f) < n["frame_count"] for f in p["frames"])
        ):
            raise ValueError("Empty entity or frame out of range")

    def absolute(value):
        path = Path(value)
        return str((path if path.is_absolute() else base / path).resolve())

    n["video"] = absolute(n["video"])
    if not Path(n["video"]).is_file():
        raise FileNotFoundError(n["video"])
    n["candidate_region_bundle"] = absolute(n["candidate_region_bundle"])
    for entry in n["candidate_region_index"].values():
        if entry.get("extra_bundle"):
            entry["extra_bundle"] = absolute(entry["extra_bundle"])
    masks = PackedMasks(n)
    for key in n["candidate_region_index"]:
        masks.packed(key)
    return n


def _local_bundles(n, out):
    names = [n["candidate_region_bundle"]]
    names.extend(
        (
            e["extra_bundle"]
            for e in n["candidate_region_index"].values()
            if e.get("extra_bundle")
        )
    )
    mapping = {}
    for name in dict.fromkeys(names):
        path = out / (
            "regions.npz" if not mapping else "regions_extra_%d.npz" % len(mapping)
        )
        shutil.copyfile(name, path)
        mapping[name] = str(path)
    n["candidate_region_bundle"] = mapping[n["candidate_region_bundle"]]
    for entry in n["candidate_region_index"].values():
        if entry.get("extra_bundle"):
            entry["extra_bundle"] = mapping[entry["extra_bundle"]]
    for p in n["persons"]:
        for sources in p.get("frame_sources", {}).values():
            for source in sources:
                if source.get("fresh_mask") in mapping:
                    source["fresh_mask"] = mapping[source["fresh_mask"]]


def refine(source, provider, output):
    out = Path(output).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (stage, started) = ("input", time.monotonic())
    schedule = []

    def begin(name):
        nonlocal stage
        stage = name
        save(out / "STATUS.json", dict(state="running", stage=stage))

    def state(name, n):
        save(out / name / "observations.json", n)
        schedule.append(dict(stage=name, count=n["person_count"]))
        save(out / "SCHEDULE.json", schedule)
        return n

    def measured(name, function, *args, partial=False):
        begin(name)
        checkpoint = lambda value: save(out / (name + ".json"), value)
        value = function(*args, checkpoint=checkpoint) if partial else function(*args)
        checkpoint(value)
        return value

    try:
        begin("input")
        src = Path(source).resolve()
        if src.is_dir():
            src = src / "observations.json"
        raw = read(src)
        save(out / "INPUT.json", raw)
        input_obs = state("input_observations", _input(raw, src.parent))
        begin("sampled")
        sampled = state("sampled", sample_frames(input_obs))
        dense = measured("DENSE_FACES", provider.dense, copy.deepcopy(sampled))
        expected = set(range(0, sampled["frame_count"], 2)) | {sampled["frame_count"] - 1}
        found = [r["frame"] for r in dense["frames"]]
        if set(found) != expected or len(found) != len(expected):
            raise ValueError("Dense evidence must cover sampled frames")
        shape = PackedMasks(sampled).shape
        if any((tuple(r["shape"]) != shape for r in dense["frames"])):
            raise ValueError("Video and packed mask dimensions differ")
        crop = measured("CROP_FACES", provider.crop, copy.deepcopy(sampled), partial=True)
        cuts = measured("CUT_SCAN", cut_scan, sampled, dense)
        begin("restore_candidates")
        candidates = state("restore_candidates", crop_restore(sampled, crop, candidate=True))
        actions = candidates["baseline_actions"][len(sampled["baseline_actions"]) :]
        save(out / "restore_candidate_actions.json", actions)
        motions = measured(
            "MASK_MOTION",
            provider.motion,
            copy.deepcopy(sampled),
            crop,
            actions,
            partial=True,
        )
        begin("split_shots")
        split = state("split_shots", split_safe(sampled, cuts))
        begin("restored")
        restored = state("restored", crop_restore(split, crop))
        begin("merged")
        merged = state("merged", postcut_merge(restored, dense))
        shot = measured(
            "SHOT_BODY", provider.shot, copy.deepcopy(restored), dense, partial=True
        )
        begin("refined")
        refined = state("refined", refine_geometry(merged, crop, motions, shot))
        pairs = measured("INTERLEAVE_SCAN", interleave_scan, refined, dense)
        begin("interleaved")
        interleaved = state("interleaved", interleave_merge(refined, pairs))
        duplicates = measured("MASK_DUPLICATE_SCAN", duplicate_scan, interleaved, partial=True)
        aliases = measured(
            "ALIAS_SCAN", alias_scan, interleaved, dense, duplicates, partial=True
        )
        ownership = measured(
            "ALIAS_MASK_EVIDENCE", alias_masks, interleaved, aliases, partial=True
        )
        depth = measured(
            "DEPTH_NORMALIZED_BLUR_SCAN",
            provider.depth,
            copy.deepcopy(interleaved),
            dense,
            crop,
            partial=True,
        )
        begin("ownership_refined")
        n = state("ownership_refined", refine_ownership(interleaved, ownership, depth, shape[1]))
        begin("export")
        final = out / "final"
        final.mkdir()
        _local_bundles(n, final)
        n.update(
            algorithm_version="base_refined",
            count_release="base_refined",
            candidate_revision="base_refined_ownership",
            candidate_only_not_formal_metrics=False,
        )
        from evaluation.entities.regions import validate_source

        n = validate_source(n, final / "observations.json")
        save(final / "observations.json", n)
        keys = {
            str(p["person_id"]) + "/" + f for p in n["persons"] for f in p["frames"]
        }
        receipt = dict(
            state="complete",
            stage="base_refined_ownership",
            version="base_refined",
            source=str(src),
            output=str(final),
            count=n["person_count"],
            geometry_missing=len(keys - set(n["candidate_region_index"])),
            seconds=time.monotonic() - started,
            reference_used=False,
            labels_used=False,
            target_count_used=False,
            evidence_mode=(
                "models" if isinstance(provider, ModelEvidence) else "injected"
            ),
        )
        save(final / "COUNT_COMPLETE.json", receipt)
        save(out / "COMPLETE.json", receipt)
        save(out / "STATUS.json", dict(state="complete", stage="base_refined_ownership"))
        return final
    except Exception as error:
        save(
            out / "FAILED.json",
            dict(
                state="failed",
                stage=stage,
                error_type=type(error).__name__,
                error=str(error),
            ),
        )
        save(out / "STATUS.json", dict(state="failed", stage=stage))
        raise


def run(source, runtime, body_encoder, output) -> Path:
    return refine(source, ModelEvidence(runtime, body_encoder), output)


from evaluation.detection.late import area
from evaluation.detection.late import inter
from evaluation.detection.late import iou
from evaluation.detection.late import similarity
from evaluation import read
from evaluation import save


def refine_ownership(observations, aliases, depth, width):
    if width <= 0:
        raise ValueError("Invalid video width")
    n = copy.deepcopy(observations)
    ps = {p["person_id"]: p for p in n["persons"]}
    actions = []
    if len(ps) != len(n["persons"]):
        raise ValueError("Duplicate entity IDs")
    for e in aliases:
        if not e["shared"] or e["median_coverage"] < 0.5 or e["median_purity"] < 0.7:
            continue
        a, b = ps[e["source"]], ps[e["target"]]
        if (
            a.get("region_kind") != "legacy_ledger"
            or b.get("region_kind") != "fresh_sam31_track"
        ):
            continue
        if any(
            str(a["person_id"]) + "/" + f in n["candidate_region_index"]
            for f in a["frames"]
        ):
            continue
        n.setdefault("base_2_archive", []).append(
            dict(
                copy.deepcopy(a),
                archive_reason="legacy_bbox_explained_by_complete_mask_track",
                alias_target=b["person_id"],
            )
        )
        del ps[a["person_id"]]
        actions.append(
            dict(
                type="legacy_bbox_explained_by_complete_mask_track",
                source=a["person_id"],
                target=b["person_id"],
                evidence=e,
            )
        )
    for e in depth:
        if len(e["evidence"]) < 2 or max(x["ratio"] for x in e["evidence"]) >= 0.35:
            continue
        p = ps[e["pid"]]
        boxes = list(p["frames"].values())
        aspect = float(np.median([(b[2] - b[0]) / max(1, b[3] - b[1]) for b in boxes]))
        edge = float(np.mean([b[0] < 3 or b[2] > width - 3 for b in boxes]))
        if aspect < 0.5 and edge < 0.7:
            continue
        e = dict(
            e,
            body_aspect=aspect,
            frame_edge_fraction=edge,
            guard="retain_complete_slender_distant_participants",
        )
        p["role"] = "background_depth_blur"
        actions.append(
            dict(
                type="relative_depth_and_blur_without_reliable_face",
                pid=e["pid"],
                evidence=e,
            )
        )
    n["persons"] = list(ps.values())
    n["person_count"] = sum(p.get("role", "main") == "main" for p in n["persons"])
    n.setdefault("baseline_actions", []).extend(actions)
    return n
