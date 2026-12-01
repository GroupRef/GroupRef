from pathlib import Path
from scipy.optimize import linear_sum_assignment
import argparse
import collections
import copy
import cv2
import hashlib
import itertools
import json
import math
import numpy as np
import os
import time
import torch
import traceback
from evaluation.models import full_precision

from evaluation.ops import unit_vector as norm


def repair(o, l, net, infer, output):
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(o["video"])
    n = int(cap.get(7))
    small = []
    while True:
        (ok, im) = cap.read()
        if not ok:
            break
        small.append(cv2.resize(im, (128, 72)).astype(np.float32))
    cap.release()
    assert len(small) == n
    delta = [0.0] + [
        float(np.abs(a - b).mean()) for (a, b) in zip(small[:-1], small[1:])
    ]
    cuts = []
    evidence = []
    for ev in l["shot_boundary_evidence"]:
        peak = int(ev.get("transnet_peak", ev["boundary"]))
        f = max(range(max(1, peak - 3), min(n, peak + 4)), key=lambda i: delta[i])
        ok = delta[f] > 10
        evidence.append(
            {
                "original": ev,
                "corrected_boundary": f,
                "sequential_difference": delta[f],
                "accepted": ok,
            }
        )
        if ok and all((abs(f - g) > 3 for g in cuts)):
            cuts.append(f)
    cuts = [0] + sorted(cuts) + [n]
    requests = {}
    for si, (a, b) in enumerate(zip(cuts, cuts[1:])):
        for f in sorted(
            set(
                np.linspace(
                    a + min(2, (b - a) // 4), b - 1 - min(2, (b - a) // 4), 3
                ).astype(int)
            )
        ):
            requests[int(f)] = si
    frames = read_frames(o["video"], requests)
    rows = []
    vec = []
    for f, si in requests.items():
        cache = dest / (str(f) + ".npz")
        im = frames[f]
        (H, W) = im.shape[:2]
        (masks, scores) = infer(f, "person")
        np.savez_compressed(
            cache, packed=np.packbits(masks, axis=-1), shape=masks.shape, scores=scores
        )
        crops = []
        added = []
        for j, (mask, sc) in enumerate(zip(masks, scores)):
            (yy, xx) = np.where(mask)
            if not len(xx):
                continue
            (x, y, X, Y) = (
                int(xx.min()),
                int(yy.min()),
                int(xx.max() + 1),
                int(yy.max() + 1),
            )
            crop = im[y:Y, x:X].copy()
            crop[~mask[y:Y, x:X]] = 124
            crops.append(crop)
            added.append(
                dict(
                    frame=f,
                    shot=si,
                    mask_index=j,
                    score=float(sc),
                    box=[x, y, X, Y],
                    pixels=len(xx),
                )
            )
        if crops:
            vec.extend(net.embed(crops))
            rows.extend(added)
    E = np.asarray(vec)
    np.savez_compressed(dest / "features.npz", vectors=E)
    save(dest / "rows.json", rows)
    save(dest / "cuts.json", evidence)
    groups = [[i] for i in range(len(rows))]
    sim = E @ E.T
    while True:
        best = None
        for a, A in enumerate(groups):
            for b in range(a):
                B = groups[b]
                if {rows[i]["frame"] for i in A} & {rows[i]["frame"] for i in B}:
                    continue
                score = float(sim[np.ix_(A, B)].min())
                if score >= 0.8 and (best is None or score > best[0]):
                    best = (score, a, b)
        if best is None:
            break
        (_, a, b) = best
        groups[b] += groups.pop(a)
    result = dict(
        old_count=o["person_count"],
        shot_boundaries=cuts,
        candidate_groups=len(groups),
        groups=[[rows[i] for i in g] for g in groups],
        reference_used=False,
    )
    save(dest / "RESULT.json", result)
    return result


@full_precision
def face_probe(video, output, det, ada):
    from evaluation.measurements import face as E

    dest = Path(output)
    rows = read(dest / "rows.json")
    frames = read_frames(video, {r["frame"] for r in rows})
    aligned = []
    kp = []
    info = []
    for f, im in frames.items():
        faces = det.detect(im)
        candidates = [i for (i, r) in enumerate(rows) if r["frame"] == f]
        z = np.load(dest / (str(f) + ".npz"))
        masks = np.unpackbits(z["packed"], axis=-1)[:, :, : im.shape[1]].astype(bool)
        scores = np.zeros((len(faces), len(candidates)))
        for a, face in enumerate(faces):
            (x, y, X, Y) = np.rint(face["box"]).astype(int)
            x = max(0, x)
            y = max(0, y)
            X = min(im.shape[1], X)
            Y = min(im.shape[0], Y)
            for b, i in enumerate(candidates):
                mask = masks[rows[i]["mask_index"]]
                scores[a, b] = mask[y:Y, x:X].mean() if X > x and Y > y else 0
        if not scores.size:
            continue
        (aa, bb) = linear_sum_assignment(-scores)
        for a, b in zip(aa, bb):
            if scores[a, b] < 0.6 or faces[a]["px"] < 24:
                continue
            face = faces[a]
            (crop, k) = E.align_5pt(im, face["kps"])
            aligned.append(crop)
            kp.append(k)
            info.append(
                {
                    "row": candidates[b],
                    "frame": f,
                    "face_box": face["box"],
                    "px": face["px"],
                    "det": face["det"],
                    "mask_support": float(scores[a, b]),
                }
            )
    vectors = ada.embed(aligned, kp)
    np.savez_compressed(dest / "face_probe.npz", vectors=vectors)
    save(dest / "face_rows.json", info)
    return (info, vectors)


def link(rows, E):
    sim = E @ E.T
    parent = list(range(len(rows)))
    links = []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for shot in sorted({p["shot"] for p in rows}):
        fs = sorted({p["frame"] for p in rows if p["shot"] == shot})
        for a, b in zip(fs, fs[1:]):
            A = [i for (i, p) in enumerate(rows) if p["frame"] == a]
            B = [i for (i, p) in enumerate(rows) if p["frame"] == b]
            scores = np.full((len(A), len(B)), -100.0)
            for x, i in enumerate(A):
                for y, j in enumerate(B):
                    overlap = iou(rows[i]["box"], rows[j]["box"])
                    appearance = float(sim[i, j])
                    if overlap >= 0.25 and appearance >= 0.65:
                        scores[x, y] = overlap * 0.5 + appearance * 0.5
            (xx, yy) = linear_sum_assignment(-scores)
            for x, y in zip(xx, yy):
                if scores[x, y] < 0:
                    continue
                (i, j) = (A[x], B[y])
                parent[root(j)] = root(i)
                links.append(
                    {
                        "a": i,
                        "b": j,
                        "score": float(scores[x, y]),
                        "reason": "within-shot unique geometry and appearance assignment",
                    }
                )
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(root(i), []).append(i)
    groups = list(groups.values())
    within = len(groups)
    while True:
        best = None
        for a, A in enumerate(groups):
            for b in range(a):
                B = groups[b]
                if {rows[i]["frame"] for i in A} & {rows[i]["frame"] for i in B}:
                    continue
                score = float(sim[np.ix_(A, B)].min())
                if score >= 0.8 and (best is None or score > best[0]):
                    best = (score, a, b)
        if best is None:
            break
        (score, a, b) = best
        groups[b] += groups.pop(a)
    for g in groups:
        assert len({rows[i]["frame"] for i in g}) == len(g)
    return dict(
        candidate_groups=len(groups),
        groups=[[rows[i] for i in g] for g in groups],
        within_shot_count=within,
        geometry_links=links,
    )


def split(o, rows, E, F, fr, shape):
    old = [x for x in o["persons"] if x.get("role", "main") == "main"]
    (H, W) = shape[:2]

    def face_visible(r):
        (x, y, X, Y) = r["face_box"]
        return (
            max(0, min(W, X) - max(0, x))
            * max(0, min(H, Y) - max(0, y))
            / max(1, (X - x) * (Y - y))
            >= 0.8
        )

    fm = {r["row"]: i for (i, r) in enumerate(fr) if face_visible(r)}
    segments = {}
    matches = []
    for f in sorted({r["frame"] for r in rows}):
        A = [i for (i, r) in enumerate(rows) if r["frame"] == f]
        B = [x for x in old if str(f) in x["frames"]]
        scores = np.array(
            [[iou(rows[i]["box"], q["frames"][str(f)]) for q in B] for i in A]
        )
        if not scores.size:
            continue
        (aa, bb) = linear_sum_assignment(-scores)
        for a, b in zip(aa, bb):
            if scores[a, b] < 0.5:
                continue
            i = A[a]
            pid = B[b]["person_id"]
            segments.setdefault(pid, {}).setdefault(rows[i]["shot"], []).append(i)
            matches.append({"row": i, "old_person": pid, "iou": float(scores[a, b])})
    occupied = {(m["old_person"], rows[m["row"]]["frame"]) for m in matches}
    used = {m["row"] for m in matches}
    anchored = {m["old_person"] for m in matches}
    proposals = []
    for face in fr:
        ri = face["row"]
        row = rows[ri]
        f = str(row["frame"])
        if ri in used or not face_visible(face):
            continue
        (x, y, X, Y) = face["face_box"]
        area = max(1, (X - x) * (Y - y))
        candidates = []
        for q in old:
            pid = q["person_id"]
            if pid in anchored or f not in q["frames"] or (pid, int(f)) in occupied:
                continue
            (a, b, c, d) = q["frames"][f]
            cover = max(0, min(X, c) - max(x, a)) * max(0, min(Y, d) - max(y, b)) / area
            if cover >= 0.8 and b <= (y + Y) / 2 <= b + 0.55 * (d - b):
                candidates.append((pid, cover))
        if len(candidates) == 1:
            proposals.append((ri, candidates[0][0], candidates[0][1]))
    for ri, pid, cover in proposals:
        f = rows[ri]["frame"]
        if sum((p == pid and rows[r]["frame"] == f for (r, p, c) in proposals)) != 1:
            continue
        segments.setdefault(pid, {}).setdefault(rows[ri]["shot"], []).append(ri)
        matches.append(
            {
                "row": ri,
                "old_person": pid,
                "iou": iou(
                    rows[ri]["box"],
                    next((q for q in old if q["person_id"] == pid))["frames"][str(f)],
                ),
                "face_box_coverage": cover,
                "basis": "unique_quality_face_geometry_for_unanchored_entity",
            }
        )
    splits = []
    tests = []
    for pid, shots in segments.items():
        shotids = sorted((s for s in shots if len(shots[s]) >= 2))
        clusters = []
        for s in shotids:
            A = shots[s]
            e = norm(E[A].mean(0))
            fa = [fm[i] for i in A if i in fm]
            fv = norm(F[fa].mean(0)) if len(fa) >= 2 else None
            compatible = []
            for ci, cluster in enumerate(clusters):
                conflicts = []
                for t in cluster:
                    B = shots[t]
                    be = norm(E[B].mean(0))
                    fb = [fm[i] for i in B if i in fm]
                    bf = norm(F[fb].mean(0)) if len(fb) >= 2 else None
                    body = float(e @ be)
                    face = float(fv @ bf) if fv is not None and bf is not None else None
                    conflict = face is not None and face < 0.6 and (body < 0.75)
                    tests.append(
                        {
                            "person": pid,
                            "shots": [t, s],
                            "body": body,
                            "face": face,
                            "conflict": conflict,
                        }
                    )
                    conflicts.append(conflict)
                if not any(conflicts):
                    compatible.append(ci)
            if compatible:
                clusters[compatible[0]].append(s)
            else:
                clusters.append([s])
        if len(clusters) > 1:
            splits.append(
                {"person": pid, "shot_clusters": clusters, "extra": len(clusters) - 1}
            )
    return dict(
        old_count=o["person_count"],
        candidate_count=o["person_count"] + sum((s["extra"] for s in splits)),
        splits=splits,
        tests=tests,
        matches=matches,
    )


def stale(o, r):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    results = []
    for p in ps:
        if p.get("pose_ids") or len(p["frames"]) < 10:
            continue
        boxes = np.array(list(p["frames"].values()))
        span = np.ptp(boxes, axis=0)
        (_, counts) = np.unique(np.rint(boxes).astype(int), axis=0, return_counts=True)
        if counts.max() / len(boxes) < 0.9:
            continue
        hits = []
        unowned = []
        for i, g in enumerate(r["groups"]):
            supported = [
                x
                for x in g
                if str(x["frame"]) in p["frames"]
                and iou(x["box"], p["frames"][str(x["frame"])]) >= 0.45
            ]
            if not supported:
                continue
            owners = []
            for q in ps:
                if q is p or not q.get("pose_ids"):
                    continue
                match = [
                    x["frame"]
                    for x in g
                    if str(x["frame"]) in q["frames"]
                    and iou(x["box"], q["frames"][str(x["frame"])]) >= 0.7
                ]
                if len(match) >= 2:
                    owners.append({"person": q["person_id"], "frames": match})
            ev = {
                "group": i,
                "supported_frames": [x["frame"] for x in supported],
                "owners": owners,
            }
            if owners:
                hits.append(ev)
            else:
                unowned.append(ev)
        if hits:
            results.append(
                {
                    "person": p["person_id"],
                    "coordinate_span": span.tolist(),
                    "duplicate_groups": hits,
                    "unowned_groups": unowned,
                    "eligible": sum((len(x["supported_frames"]) for x in hits)) >= 2
                    and (not unowned),
                }
            )
    return results


def coverage(o, r, rows, face_rows):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    out = []
    if not rows:
        return out
    face_keys = {
        (rows[f["row"]]["frame"], rows[f["row"]]["mask_index"]) for f in face_rows
    }
    height = max((x["box"][3] - x["box"][1] for x in rows))
    for i, g in enumerate(r["groups"]):
        support = [
            max(
                [
                    iou(x["box"], p["frames"][str(x["frame"])])
                    for p in ps
                    if str(x["frame"]) in p["frames"]
                ]
                + [0]
            )
            for x in g
        ]
        faces = sum(((x["frame"], x["mask_index"]) in face_keys for x in g))
        if len(g) >= 2 and max(support) < 0.3:
            out.append(
                {
                    "group": i,
                    "frames": [x["frame"] for x in g],
                    "support": support,
                    "face_frames": faces,
                    "height_ratio": max((x["box"][3] - x["box"][1] for x in g))
                    / height,
                }
            )
    return out


def background(o, rows, face_rows):
    ps = [q for q in o["persons"] if q.get("role", "main") == "main"]
    result = []
    if not ps:
        return result
    facekeys = {x["row"] for x in face_rows}
    height = max((b[3] - b[1] for q in ps for b in q["frames"].values()))
    for q in ps:
        ratio = float(
            np.quantile([(b[3] - b[1]) / height for b in q["frames"].values()], 0.9)
        )
        if ratio >= 0.35:
            continue
        hits = [
            i
            for (i, x) in enumerate(rows)
            if str(x["frame"]) in q["frames"]
            and iou(x["box"], q["frames"][str(x["frame"])]) >= 0.5
        ]
        facehits = [i for i in hits if i in facekeys]
        if len(hits) >= 2 and (not facehits):
            result.append(
                {
                    "person": q["person_id"],
                    "relative_height_q90": ratio,
                    "fresh_observations": hits,
                    "face_observations": facehits,
                    "status": "background candidate; requires visual confirmation",
                }
            )
    return result


def crossshot_conflicts_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-09)


def split_face_conflicts(observations, ledger, faces):
    o = copy.deepcopy(observations)
    changes = []
    cap = cv2.VideoCapture(o["video"])
    photo = [
        p
        for p in o["persons"]
        if p.get("exclusion_reason")
        == "depiction_inside_semantically_detected_and_video_tracked_photograph_every_observation"
    ]
    layout = []
    if photo:
        for f in [o["frame_count"] // 2, o["frame_count"] - 1]:
            cap.set(1, f)
            (ok, im) = cap.read()
            assert ok
            im = cv2.resize(im, (640, 360))
            fg = (np.min(im, axis=2) < 235).astype("uint8")
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            (n, l, stats, c) = cv2.connectedComponentsWithStats(fg)
            tiles = [
                v
                for v in stats[1:]
                if v[4] > 640 * 360 * 0.02 and v[2] > 40 and (v[3] > 40)
            ]
            blank = float((fg == 0).mean())
            rows = len(set((int((v[1] + v[3] / 2) // 60) for v in tiles)))
            cols = len(set((int((v[0] + v[2] / 2) // 80) for v in tiles)))
            layout.append(
                dict(
                    frame=f,
                    tiles=len(tiles),
                    blank=blank,
                    rows=rows,
                    cols=cols,
                    passed=len(tiles) >= 4
                    and rows >= 2
                    and (cols >= 2)
                    and (blank >= 0.15),
                )
            )
        if all((x["passed"] for x in layout)):
            for p in photo:
                p["role"] = "main"
                p["exclusion_reason"] = None
                changes.append(
                    dict(
                        kind="collage_scene_not_background_photograph",
                        entity=p["person_id"],
                    )
                )
    cap.release()
    bounds = sorted(
        (
            x["boundary"]
            for x in ledger.get("shot_boundary_evidence", [])
            if x.get("accepted")
        )
    )
    evidence = []
    if faces is not None and bounds:
        for p in list(o["persons"]):
            if p.get("role", "main") != "main":
                continue
            fs = sorted(map(int, p["frames"]))
            segments = []
            for shot in range(len(bounds) + 1):
                sub = [f for f in fs if sum((f >= b for b in bounds)) == shot]
                if sub:
                    segments.append(sub)
            if len(segments) != 2 or min(map(len, segments)) < 5:
                continue
            vec = []
            for sub in segments:
                a = faces[
                    (faces[:, 0] == p["person_id"])
                    & np.isin(faces[:, 1], sub)
                    & (faces[:, 4] >= 0.8)
                    & (faces[:, 3] >= 40),
                    5:,
                ]
                vec.append(crossshot_conflicts_norm(a))
            if min(map(len, vec)) < 5:
                continue
            center = [crossshot_conflicts_norm(a.mean(0)) for a in vec]
            sim = float(center[0] @ center[1])
            stable = [float(np.quantile(a @ c, 0.1)) for (a, c) in zip(vec, center)]
            ev = dict(
                entity=p["person_id"],
                similarity=sim,
                within=stable,
                frames=[(min(x), max(x)) for x in segments],
                passed=sim < 0.1 and min(stable) > 0.8,
            )
            evidence.append(ev)
            if not ev["passed"]:
                continue
            q = copy.deepcopy(p)
            nid = max((x["person_id"] for x in o["persons"])) + 1
            q["person_id"] = nid
            for field in [
                "frames",
                "observation_ids",
                "frame_sources",
                "region_keys",
                "recovered_region_paths",
            ]:
                if field in p:
                    q[field] = {
                        f: v for (f, v) in p[field].items() if int(f) in segments[1]
                    }
                    p[field] = {
                        f: v for (f, v) in p[field].items() if int(f) in segments[0]
                    }
            for f in segments[1]:
                k = str(p["person_id"]) + "/" + str(f)
                if k in o["candidate_region_index"]:
                    o["candidate_region_index"][str(nid) + "/" + str(f)] = o[
                        "candidate_region_index"
                    ].pop(k)
            q["initial_split_from"] = p["person_id"]
            o["persons"].append(q)
            changes.append(dict(kind="crossshot_face_conflict", **ev, new_entity=nid))
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    return (o, dict(changes=changes, layout=layout, crossshot=evidence))


def split_body_conflicts(observations, l, crossshot):
    o = copy.deepcopy(observations)
    obs = {str(x["id"]): x for x in l["observations"]}
    cache = {}
    changes = []
    tests = []
    for e in crossshot:
        p = next((x for x in o["persons"] if x["person_id"] == e["entity"]))
        vs = [[], []]
        spans = e["frames"]
        covered = [[], []]
        for f, oid in p.get("observation_ids", {}).items():
            group = next(
                (i for (i, (a, b)) in enumerate(spans) if a <= int(f) <= b), None
            )
            if group is None:
                continue
            ob = obs.get(str(oid), {})
            ef = ob.get("effective_feature", {})
            if ef.get("state") != "available":
                continue
            if list(ob.get("box", [])) != list(p["frames"][f]):
                continue
            path = ef["vectors_path"]
            if path not in cache:
                with np.load(path) as z:
                    cache[path] = z["vectors"].copy()
            vs[group].append(cache[path][ef["feature_index"]])
            covered[group].append(int(f))
        if min(map(len, vs)) < 5:
            continue
        vs = [crossshot_conflicts_norm(np.array(v)) for v in vs]
        cent = [crossshot_conflicts_norm(v.mean(0)) for v in vs]
        sim = float(cent[0] @ cent[1])
        within = [float(np.quantile(v @ c, 0.1)) for (v, c) in zip(vs, cent)]
        crossmax = float(np.quantile(vs[0] @ vs[1].T, 0.9))
        passed = (
            sim < 0.8
            and crossmax < min(within) - 0.2
            and (e["similarity"] < min(e["within"]) - 0.5)
        )
        t = dict(
            **e,
            body_similarity=sim,
            body_within=within,
            body_cross_q90=crossmax,
            body_frames=covered,
            combined_pass=passed,
        )
        tests.append(t)
        if not passed:
            continue
        q = copy.deepcopy(p)
        nid = max((x["person_id"] for x in o["persons"])) + 1
        q["person_id"] = nid
        (start, end) = spans[1]
        for field in [
            "frames",
            "observation_ids",
            "frame_sources",
            "region_keys",
            "recovered_region_paths",
        ]:
            if field in p:
                q[field] = {
                    f: v for (f, v) in p[field].items() if start <= int(f) <= end
                }
                p[field] = {
                    f: v for (f, v) in p[field].items() if not start <= int(f) <= end
                }
        for f in q["frames"]:
            k = str(p["person_id"]) + "/" + f
            if k in o["candidate_region_index"]:
                o["candidate_region_index"][str(nid) + "/" + f] = o[
                    "candidate_region_index"
                ].pop(k)
        q["initial_split_from"] = p["person_id"]
        o["persons"].append(q)
        changes.append(dict(entity=p["person_id"], new_entity=nid, evidence=t))
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    return (o, dict(tests=tests, changes=changes))


def independent_head_alias(observations, ledger):
    o = copy.deepcopy(observations)
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    fresh = [p for p in ps if p.get("region_kind") == "fresh_sam31_track"]
    tests = []
    changes = []
    if fresh:
        led = {str(r["id"]): r for r in ledger["observations"]}
        with np.load(o["candidate_region_bundle"]) as z:
            packed = z["packed"].copy()
            (h, w) = map(int, z["shape"])
        for p in fresh:
            frames = []
            for f in p["frames"]:
                ix = o["candidate_region_index"].get(str(p["person_id"]) + "/" + f)
                if ix is None:
                    frames.append(dict(frame=int(f), owners=[], reason="missing_mask"))
                    continue
                src = [
                    x
                    for x in p.get("frame_sources", {}).get(f, [])
                    if x.get("fresh_mask")
                ]
                if len(src) != 1:
                    frames.append(
                        dict(frame=int(f), owners=[], reason="missing_raw_mask")
                    )
                    continue
                with np.load(src[0]["fresh_mask"]) as z:
                    mask = np.unpackbits(z["packed"][src[0]["index"]], axis=-1)[
                        :, :w
                    ].astype("uint8")
                mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
                owners = []
                heads = []
                for q in ps:
                    if q is p or f not in q["frames"]:
                        continue
                    ob = led.get(str(q.get("observation_ids", {}).get(f)), {})
                    a = np.asarray(ob.get("pose", []))
                    if a.shape != (17, 3):
                        continue
                    hh = a[:3][a[:3, 2] >= 0.3, :2]
                    sh = a[5:7][a[5:7, 2] >= 0.3, :2]

                    def support(pts):
                        if (
                            not len(pts)
                            or not np.isfinite(pts).all()
                            or (pts < 0).any()
                            or (pts[:, 0] >= w).any()
                            or (pts[:, 1] >= h).any()
                        ):
                            return 0
                        xy = np.rint(pts).astype(int)
                        return float(
                            mask[
                                xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)
                            ].mean()
                        )

                    hs = support(hh)
                    ss = support(sh)
                    if len(hh) >= 2 and hs * len(hh) >= 2 - 1e-06:
                        heads.append(q["person_id"])
                    if (
                        len(hh) >= 2
                        and hs * len(hh) >= 2 - 1e-06
                        and (len(sh) == 2)
                        and (ss == 1)
                    ):
                        owners.append(q["person_id"])
                frames.append(dict(frame=int(f), owners=owners, heads=heads))
            ids = [
                x["owners"][0]
                for x in frames
                if len(x["owners"]) == 1 and x.get("heads") == x["owners"]
            ]
            passed = (
                len(frames) >= 3 and len(ids) == len(frames) and (len(set(ids)) == 1)
            )
            test = dict(
                fresh=p["person_id"],
                passed=passed,
                owner=ids[0] if passed else None,
                frames=frames,
            )
            tests.append(test)
            if passed:
                p["role"] = "duplicate_observation"
                p["initial_owner"] = ids[0]
                p["exclusion_reason"] = (
                    "all_frame_same_independent_head_and_shoulders_in_fresh_region"
                )
                changes.append(test)
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    return (o, dict(tests=tests, changes=changes))


POLICY = dict(
    pose_conf=0.3,
    face_padding=0.2,
    raw_face_min_side=12,
    face_det=0.5,
    face_laplacian=75.0,
    face_contrast=8.0,
    consecutive_face_frames=3,
    within_window_cos=0.8,
    cross_face_quantile=0.9,
    negative_face=0.3,
    negative_head=0.65,
    clean_unique_margin=0.06,
    mask_face_fraction=0.5,
    pure_head_min_points=2,
    reference_used=False,
    labels_used=False,
    target_used=False,
    action="reject proposed union; never split existing entity",
)
crossshot_purity_read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def retained_mask(root, row, det):
    (x, y, X, Y) = row["crop_box"]
    with np.load(root / row["mask_file"]) as z:
        mask = np.unpackbits(z[f"m{row['mask_index']}"], axis=-1)[:, : X - x].astype(
            bool
        )
    kp = np.array(det["keypoints"])
    lengths = [
        np.linalg.norm(kp[s, :2] - kp[h, :2])
        for (s, h) in [(5, 11), (6, 12)]
        if min(kp[s, 2], kp[h, 2]) >= 0.3
    ]
    torso = (
        float(np.median(lengths)) if lengths else 0.45 * (det["box"][3] - det["box"][1])
    )
    pad = max(3.0, 0.1 * torso)
    hands = kp[[9, 10]]
    hands = hands[hands[:, 2] >= 0.5, :2]
    exclude = np.zeros_like(mask, np.uint8)
    if len(hands) == 2:
        cv2.rectangle(
            exclude,
            tuple(np.floor(hands.min(0) - pad - [x, y]).astype(int)),
            tuple(np.ceil(hands.max(0) + pad - [x, y]).astype(int)),
            1,
            -1,
        )
    elif len(hands) == 1:
        cv2.circle(
            exclude,
            tuple(np.round(hands[0] - [x, y]).astype(int)),
            math.ceil(pad),
            1,
            -1,
        )
    return mask & ~exclude.astype(bool)


from evaluation.ops import points_in_box as in_box


def sample_mask(points, mask, box):
    q = np.round(points - np.array(box[:2])).astype(int)
    valid = (
        (q[:, 0] >= 0)
        & (q[:, 1] >= 0)
        & (q[:, 0] < mask.shape[1])
        & (q[:, 1] < mask.shape[0])
    )
    inside = np.zeros(len(q), bool)
    inside[valid] = mask[q[valid, 1], q[valid, 0]]
    return inside


def audit(base, g, detail, src, reg, ev, merges, pairs, mask_root, face_root):
    owner = {int(i): e for (i, e) in base["body_observation_to_entity"].items()}
    anchors = {a["index"]: a for a in g["body_anchors"]}
    rr = {
        r["observation_id"]: r
        for r in reg["rows"]
        if isinstance(r["observation_id"], int)
    }
    det = src["source_observations"]
    byframe = collections.defaultdict(list)
    for i in owner:
        byframe[anchors[i]["frame"]].append(i)
    masks = {}
    getmask = lambda i: masks.setdefault(
        i, retained_mask(Path(mask_root), rr[i], det[i])
    )
    cache = Path(face_root)
    fa = crossshot_purity_read(cache / "face_assignments.json")
    raw = {int(r["frame"]): r["face_boxes"] for r in fa["assignments"]}
    meta = crossshot_purity_read(cache / "meta.json")
    qp = {
        int(x["q_index"]): int(x["tids"][0])
        for x in meta["slot_rows"]
        if x["q_index"] is not None
    }
    logs = {
        (int(pid), int(x["frame"])): x
        for (pid, rows) in fa["faces"].items()
        for x in rows
    }
    emb = {}
    faceinfo = {}
    with np.load(cache / "identity.npz") as z:
        for v in z["frames"]:
            l = logs[qp[int(v[0])], int(v[1])]
            key = (int(v[1]), tuple(l["face_box"]))
            vv = v[5:]
            emb[key] = vv / max(np.linalg.norm(vv), 1e-09)
            faceinfo[key] = l
    selected = {e for d in merges for e in [d["a"], d["b"]]}
    checks = []
    for row in ev["rows"]:
        if row["entity"] not in selected:
            continue
        i = row["observation"]
        f = row["frame"]
        mask = getmask(i)
        heads = []
        for j in byframe[f]:
            kp = np.array(det[j]["keypoints"])[:3]
            pts = kp[kp[:, 2] >= POLICY["pose_conf"], :2]
            if len(pts) < POLICY["pure_head_min_points"]:
                continue
            faces = [
                box
                for box in raw.get(f, [])
                if min(box[2] - box[0], box[3] - box[1]) >= POLICY["raw_face_min_side"]
                and in_box(pts, box, POLICY["face_padding"]).sum()
                >= POLICY["pure_head_min_points"]
            ]
            if len(faces) != 1:
                continue
            if (
                sample_mask(pts, mask, rr[i]["crop_box"]).sum()
                >= POLICY["pure_head_min_points"]
            ):
                heads.append(
                    dict(
                        observation=j,
                        entity=owner[j],
                        face=faces[0],
                        points=pts.tolist(),
                    )
                )
        distinct = {h["entity"] for h in heads}
        impure = len(distinct) > 1 or bool(distinct and row["entity"] not in distinct)
        checks.append(
            dict(
                frame=f,
                entity=row["entity"],
                observation=i,
                independent_supported_heads=heads,
                impure=impure,
            )
        )
    cap = cv2.VideoCapture(reg["video"])
    frames = {}
    nodes = collections.defaultdict(list)
    face_rows = []
    for n in detail["face_nodes"].values():
        es = base["face_node_to_entities"].get(n["node"], [])
        if len(es) != 1 or es[0] not in selected:
            continue
        eid = es[0]
        f = n["frame"]
        box = n["face_box"]
        key = (f, tuple(box))
        info = faceinfo.get(key)
        if info is None:
            continue
        compatible = []
        for i in byframe[f]:
            if i not in rr:
                continue
            kp = np.array(det[i]["keypoints"])[:3]
            pts = kp[kp[:, 2] >= POLICY["pose_conf"], :2]
            if len(pts) >= 2 and in_box(pts, box, POLICY["face_padding"]).sum() >= 2:
                compatible.append(i)
        if len({owner[i] for i in compatible}) != 1 or not any(
            (owner[i] == eid for i in compatible)
        ):
            continue
        i = next((i for i in compatible if owner[i] == eid))
        mask = getmask(i)
        cb = rr[i]["crop_box"]
        (x, y, X, Y) = [int(round(t)) for t in box]
        (mx, my, mX, mY) = (
            max(0, x - cb[0]),
            max(0, y - cb[1]),
            min(mask.shape[1], X - cb[0]),
            min(mask.shape[0], Y - cb[1]),
        )
        frac = (
            float(mask[my:mY, mx:mX].sum() / max(1, (X - x) * (Y - y)))
            if mX > mx and mY > my
            else 0.0
        )
        if f not in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            (ok, im) = cap.read()
            assert ok
            frames[f] = im
        im = frames[f]
        (h, w) = im.shape[:2]
        crop = im[max(0, y) : min(h, Y), max(0, x) : min(w, X)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        valid = (
            min(X - x, Y - y) >= POLICY["raw_face_min_side"]
            and info["det"] >= POLICY["face_det"]
            and (lap >= POLICY["face_laplacian"])
            and (contrast >= POLICY["face_contrast"])
            and (frac >= POLICY["mask_face_fraction"])
        )
        r = dict(
            entity=eid,
            node=n["node"],
            tracklet=n["tracklet"],
            frame=f,
            box=box,
            det=info["det"],
            laplacian=lap,
            contrast=contrast,
            mask_fraction=frac,
            clear=valid,
            vector=emb[key],
        )
        face_rows.append(r)
        if valid:
            nodes[eid].append(r)
    cap.release()
    stable = {}
    windows = {}
    for eid in selected:
        seq = sorted(nodes[eid], key=lambda r: r["frame"])
        use = {}
        wins = []
        for i in range(len(seq) - 2):
            w = seq[i : i + 3]
            if w[-1]["frame"] - w[0]["frame"] != 2:
                continue
            sims = [
                float(x["vector"] @ y["vector"])
                for (x, y) in itertools.combinations(w, 2)
            ]
            if min(sims) >= POLICY["within_window_cos"]:
                wins.append(dict(frames=[r["frame"] for r in w], minimum_cos=min(sims)))
                use.update({r["frame"]: r for r in w})
        stable[eid] = list(use.values())
        windows[eid] = wins
    pairmap = {tuple(sorted((p["a"], p["b"]))): p for p in pairs}
    decisions = []
    for d in merges:
        (a, b) = (d["a"], d["b"])
        cross = [float(x["vector"] @ y["vector"]) for x in stable[a] for y in stable[b]]
        heads = []
        for x, y in itertools.product(
            {r["tracklet"] for r in stable[a]}, {r["tracklet"] for r in stable[b]}
        ):
            p = pairmap.get(tuple(sorted((x, y))), {})
            h = p.get("head")
            if h is not None:
                heads.append(float(h))
        q = float(np.quantile(cross, POLICY["cross_face_quantile"])) if cross else None
        negative = (
            q is not None
            and q < POLICY["negative_face"]
            and bool(heads)
            and (max(heads) < POLICY["negative_head"])
        )
        impure = {(r["frame"], r["entity"]) for r in checks if r["impure"]}
        support = [
            p
            for p in ev["pairs"]
            if p["cut"] == d["cut"]
            and p["source_entity"] == a
            and (p["target_entity"] == b)
            and p.get("positive")
        ]
        clean = [
            p
            for p in support
            if (p["frames"][0], a) not in impure and (p["frames"][1], b) not in impure
        ]
        reasons = []
        cleanbasic = [
            p
            for p in ev["pairs"]
            if p["cut"] == d["cut"]
            and p["source_entity"] == a
            and (p["target_entity"] == b)
            and p.get("basic")
            and ((p["frames"][0], a) not in impure)
            and ((p["frames"][1], b) not in impure)
        ]
        clean_score = (
            float(np.median([p["median_inlier_cos"] for p in cleanbasic]))
            if cleanbasic
            else None
        )
        rival = d.get("competing_score")
        clean_margin = (
            clean_score - rival
            if clean_score is not None and rival is not None
            else None
        )
        if len(clean) < 2:
            reasons.append("insufficient_pure_single_person_patch_pairs")
        if clean_margin is not None and clean_margin < POLICY["clean_unique_margin"]:
            reasons.append("competing_patch_match_after_purity_filter")
        if negative:
            reasons.append("sustained_clear_face_contradicts_proposed_union")
        decisions.append(
            dict(
                cut=d["cut"],
                a=a,
                b=b,
                clean_patch_support=len(clean),
                clean_patch_score=clean_score,
                conservative_original_rival=rival,
                clean_margin=clean_margin,
                original_patch_support=len(support),
                stable_face_frames=[len(stable[a]), len(stable[b])],
                stable_face_windows=[windows[a], windows[b]],
                cross_face_median=float(np.median(cross)) if cross else None,
                cross_face_q90=q,
                head_similarities=heads,
                face_contradiction=negative,
                rejections=reasons,
                accepted=not reasons,
            )
        )
    for r in face_rows:
        r.pop("vector")
    return dict(
        policy=POLICY,
        decisions=decisions,
        purity=checks,
        face_rows=face_rows,
        source_hashes={
            str(cache / "identity.npz"): sha(cache / "identity.npz"),
            str(cache / "face_assignments.json"): sha(cache / "face_assignments.json"),
        },
    )


crossshot_POLICY = dict(
    model="dinov3-vitb16@lvd1689m",
    input_side=448,
    patch_size=16,
    mask_fraction=0.7,
    cosine_min=0.6,
    ransac_reprojection=0.06,
    ransac_seed=0,
    source_offsets=[-8, -4, -1],
    target_offsets=[0, 3, 6],
    hand_point_confidence=0.5,
    hand_padding_torso_fraction=0.1,
    minimum_inliers=8,
    minimum_inlier_cosine=0.7,
    minimum_inlier_fraction=0.3,
    minimum_hull_area=0.025,
    maximum_hull_area=0.1,
    minimum_pair_support=2,
    unique_margin=0.06,
    maximum_boundary_gap_seconds=0.5,
    reliable_face_side=64,
    reliable_face_frames=3,
    reference_used=False,
    target_used=False,
    labels_used=False,
)


def crop_mask(im, row, folder, det):
    (x, y, X, Y) = row["crop_box"]
    crop = im[y:Y, x:X].copy()
    with np.load(folder / row["mask_file"]) as z:
        mask = np.unpackbits(z[f"m{row['mask_index']}"], axis=-1)[:, : X - x].astype(
            bool
        )
    assert mask.shape == crop.shape[:2]
    kp = np.array(det["keypoints"])
    lengths = [
        np.linalg.norm(kp[s, :2] - kp[h, :2])
        for (s, h) in [(5, 11), (6, 12)]
        if min(kp[s, 2], kp[h, 2]) >= 0.3
    ]
    torso = (
        float(np.median(lengths)) if lengths else 0.45 * (det["box"][3] - det["box"][1])
    )
    pad = max(3.0, crossshot_POLICY["hand_padding_torso_fraction"] * torso)
    hands = kp[[9, 10]]
    hands = hands[hands[:, 2] >= crossshot_POLICY["hand_point_confidence"], :2]
    excluded = np.zeros_like(mask, np.uint8)
    if len(hands) == 2:
        lo = hands.min(0) - pad - [x, y]
        hi = hands.max(0) + pad - [x, y]
        cv2.rectangle(
            excluded,
            tuple(np.floor(lo).astype(int)),
            tuple(np.ceil(hi).astype(int)),
            1,
            -1,
        )
    elif len(hands) == 1:
        cv2.circle(
            excluded,
            tuple(np.round(hands[0] - [x, y]).astype(int)),
            int(math.ceil(pad)),
            1,
            -1,
        )
    lost = int((mask & excluded.astype(bool)).sum())
    mask &= ~excluded.astype(bool)
    crop[~mask] = 124
    (h, w) = crop.shape[:2]
    scale = 448 / max(h, w)
    (nw, nh) = (round(w * scale), round(h * scale))
    canvas = np.full((448, 448, 3), 124, np.uint8)
    ma = np.zeros((448, 448), np.uint8)
    px = (448 - nw) // 2
    py = (448 - nh) // 2
    canvas[py : py + nh, px : px + nw] = cv2.resize(crop, (nw, nh))
    ma[py : py + nh, px : px + nw] = cv2.resize(
        mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
    )
    valid = ma.reshape(28, 16, 28, 16).mean((1, 3)) >= crossshot_POLICY["mask_fraction"]
    return (
        canvas,
        valid,
        dict(
            crop_box=[x, y, X, Y],
            scale=scale,
            pad=[px, py],
            hand_points=hands.tolist(),
            hand_exclusion_padding=pad,
            excluded_mask_pixels=lost,
            retained_mask_pixels=int(mask.sum()),
        ),
    )


def compare(a, b):
    (av, bv) = (a["vectors"], b["vectors"])
    out = dict(
        mutual_matches=0,
        inliers=0,
        median_inlier_cos=0.0,
        source_hull_area=0.0,
        target_hull_area=0.0,
        inlier_fraction=0.0,
        basic=False,
    )
    if not len(av) or not len(bv):
        return out
    sim = av @ bv.T
    ii = sim.argmax(1)
    jj = sim.argmax(0)
    pairs = [
        (i, int(j), float(sim[i, j]))
        for (i, j) in enumerate(ii)
        if jj[j] == i and sim[i, j] >= crossshot_POLICY["cosine_min"]
    ]
    out["mutual_matches"] = len(pairs)
    if len(pairs) < 3:
        return out
    x = np.array([a["xy"][i] for (i, j, c) in pairs], np.float32)
    y = np.array([b["xy"][j] for (i, j, c) in pairs], np.float32)
    cv2.setRNGSeed(0)
    (mat, mask) = cv2.estimateAffinePartial2D(
        x,
        y,
        method=cv2.RANSAC,
        ransacReprojThreshold=crossshot_POLICY["ransac_reprojection"],
        maxIters=3000,
        confidence=0.999,
        refineIters=10,
    )
    if mat is None:
        return out
    keep = mask[:, 0].astype(bool)
    n = int(keep.sum())
    hull = lambda p: float(cv2.contourArea(cv2.convexHull(p))) if len(p) >= 3 else 0.0
    (sa, ta) = (hull(x[keep]), hull(y[keep]))
    cos = float(np.median([c for (q, (_, _, c)) in zip(keep, pairs) if q]))
    out.update(
        inliers=n,
        inlier_fraction=n / len(pairs),
        median_inlier_cos=cos,
        source_hull_area=sa,
        target_hull_area=ta,
        affine=mat.tolist(),
        inlier_source_xy=x[keep].tolist(),
        inlier_target_xy=y[keep].tolist(),
        inlier_cos=[c for (q, (_, _, c)) in zip(keep, pairs) if q],
    )
    out["basic"] = (
        n >= crossshot_POLICY["minimum_inliers"]
        and min(sa, ta) >= crossshot_POLICY["minimum_hull_area"]
        and (max(sa, ta) >= crossshot_POLICY["maximum_hull_area"])
        and (out["inlier_fraction"] >= crossshot_POLICY["minimum_inlier_fraction"])
    )
    out["positive"] = out["basic"] and cos >= crossshot_POLICY["minimum_inlier_cosine"]
    return out


def conflicts(base, detail, fp, fr, info):
    owner = base["body_observation_to_entity"]
    node_owner = {}
    tracks = collections.defaultdict(set)
    hard = set()
    negative = set()
    for n in detail.get("nodes", []):
        owners = {owner[str(i)] for i in n["observations"]}
        assert len(owners) == 1
        eid = next(iter(owners))
        node_owner[n["id"]] = eid
        tracks[eid].update(n.get("face_tracklets", []))
    for v in detail.get("vetoes", []):
        if v["reason"] == "independent_or_unresolved_cooccurrence":
            hard.add(tuple(sorted((node_owner[v["a"]], node_owner[v["b"]]))))
    large = collections.defaultdict(set)
    for r in fr:
        if (
            r.get("kind") == "video"
            and (not r.get("context"))
            and (
                min(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                >= crossshot_POLICY["reliable_face_side"]
            )
        ):
            large[int(r["tracklet"])].add(r["frame"])
    pairs = {tuple(sorted((p["a"], p["b"]))): p for p in fp.get("pairs", [])}
    for a, b in itertools.combinations(info, 2):
        if info[a] & info[b]:
            hard.add(tuple(sorted((a, b))))
        for x, y in itertools.product(tracks[a], tracks[b]):
            if (
                x == y
                or min(len(large[x]), len(large[y]))
                < crossshot_POLICY["reliable_face_frames"]
            ):
                continue
            p = pairs.get(tuple(sorted((x, y))), {})
            (f, h) = (p.get("video_face_cos"), p.get("head"))
            if f is not None and h is not None and (f < 0.3) and (h < 0.65):
                negative.add(tuple(sorted((a, b))))
    return (hard, negative)


def rematerialize(base, groups, decisions, graph):
    result = copy.deepcopy(base)
    entities = {e["id"]: e for e in base["entities"]}
    remap = {e: min(g) for g in groups.values() for e in g}
    result["entities"] = []
    for group in sorted(groups.values(), key=min):
        members = [entities[i] for i in sorted(group)]
        e = copy.deepcopy(members[0])
        e["id"] = min(group)
        for field in ["observations", "secondary_observations", "source_entity_ids"]:
            e[field] = sorted({i for q in members for i in q.get(field, [])})
        e["counted"] = any((q["counted"] for q in members))
        e["crossshot_source_entities"] = sorted(group)
        result["entities"].append(e)
    for field in [
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "entity_map",
    ]:
        result[field] = {
            str(i): remap[int(e)] for (i, e) in base.get(field, {}).items()
        }
    result["face_node_to_entities"] = {
        node: sorted({remap[e] for e in es})
        for (node, es) in base.get("face_node_to_entities", {}).items()
    }
    result["crossshot_source_annotations"] = {
        "entity_namespace": "pre_crossshot_entity_ids",
        "association_candidate": result.pop("association_candidate", None),
        "scope": result.pop("scope", None),
    }
    result["scope"] = [
        {
            "entity": e["id"],
            "counted": e["counted"],
            "status": "retained" if e["counted"] else "excluded",
            "aggregation": "any source entity retained",
        }
        for e in result["entities"]
    ]
    result.update(
        version="crossshot-patch",
        count=sum((e["counted"] for e in result["entities"])),
        N_main=sum((e["counted"] for e in result["entities"])),
        N_all=len(result["entities"]),
        crossshot_candidate={
            "policy": crossshot_POLICY,
            "entity_map": remap,
            "decisions": decisions,
            "merges": [d for d in decisions if d["accepted"]],
            "scope_policy_changed": False,
        },
        formal_replaced=False,
        reference_used=False,
        target_count_used=False,
        labels_used=False,
    )
    allobs = lambda r: collections.Counter(
        (
            i
            for e in r["entities"]
            for i in e["observations"] + e.get("secondary_observations", [])
        )
    )
    assert allobs(base) == allobs(result)
    assert result["body_observation_to_entity"] == {
        str(i): e["id"] for e in result["entities"] for i in e["observations"]
    }
    valid = {e["id"] for e in result["entities"]}
    assert all((set(es) <= valid for es in result["face_node_to_entities"].values()))
    return result


def evaluate(
    base,
    graph,
    regions,
    source,
    detail,
    pairs,
    face_rows,
    boundaries,
    mask_root,
    checkpoint,
    output,
    device="cuda:0",
):
    from transformers import AutoModel
    from transformers import AutoImageProcessor

    (g, reg) = (graph, regions)
    anchors = {a["index"]: a for a in g["body_anchors"]}
    detection = {i: d for (i, d) in enumerate(source["source_observations"])}
    owner = {int(i): e for (i, e) in base["body_observation_to_entity"].items()}
    info = {
        e["id"]: {anchors[i]["frame"] for i in e["observations"]}
        for e in base["entities"]
        if e["observations"]
    }
    groups = {e["id"]: {e["id"]} for e in base["entities"]}
    (trials, pair_rows, features) = ([], [], [])
    (hard, negative) = conflicts(base, detail, pairs, face_rows, info)
    (model, proc, totalcrops) = (None, None, 0)
    if boundaries:
        wanted = {
            f
            for c in boundaries
            for f in [
                c + i
                for i in crossshot_POLICY["source_offsets"]
                + crossshot_POLICY["target_offsets"]
            ]
            if f >= 0
        }
        byframe = collections.defaultdict(list)
        for r in reg["rows"]:
            if (
                r["frame"] in wanted
                and isinstance(r["observation_id"], int)
                and (r["observation_id"] in owner)
            ):
                byframe[r["frame"]].append(r)
        cap = cv2.VideoCapture(reg["video"])
        fps = cap.get(cv2.CAP_PROP_FPS)
        if model is None:
            model = (
                AutoModel.from_pretrained(str(checkpoint), local_files_only=True)
                .to(device)
                .eval()
            )
            proc = AutoImageProcessor.from_pretrained(
                str(checkpoint), local_files_only=True, use_fast=True
            )
        for f in sorted(byframe):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            (ok, im) = cap.read()
            assert ok
            for r in byframe[f]:
                (crop, valid, meta) = crop_mask(
                    im, r, Path(mask_root), detection[r["observation_id"]]
                )
                idx = np.flatnonzero(valid.reshape(-1))
                name = f"f{f:03d}_E{owner[r['observation_id']]}_o{r['observation_id']}"
                inp = proc(
                    images=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                ).to(device)
                with torch.no_grad():
                    v = model(**inp).last_hidden_state[0, -784:].float().cpu().numpy()
                v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-09)
                feat = dict(
                    frame=f,
                    entity=owner[r["observation_id"]],
                    observation=r["observation_id"],
                    name=name,
                    vectors=v[idx],
                    xy=np.stack([(idx % 28 + 0.5) / 28, (idx // 28 + 0.5) / 28], 1),
                    **meta,
                )
                features.append(feat)
                folder = Path(output) / "features"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    folder / (name + ".npz"), vectors=feat["vectors"], xy=feat["xy"]
                )
                cv2.imwrite(str(folder / (name + ".jpg")), crop)
                totalcrops += 1
        cap.release()
        for cut in boundaries:
            bypair = collections.defaultdict(list)
            for aoff, boff in zip(
                crossshot_POLICY["source_offsets"][::-1],
                crossshot_POLICY["target_offsets"],
            ):
                (f, h) = (cut + aoff, cut + boff)
                if any((f < c < cut or cut < c <= h for c in boundaries)):
                    continue
                aa = [r for r in features if r["frame"] == f]
                bb = [r for r in features if r["frame"] == h]
                for a in aa:
                    for b in bb:
                        q = dict(
                            cut=cut,
                            frames=[f, h],
                            source_entity=a["entity"],
                            target_entity=b["entity"],
                            source_observation=a["observation"],
                            target_observation=b["observation"],
                            **compare(a, b),
                        )
                        pair_rows.append(q)
                        bypair[a["entity"], b["entity"]].append(q)
            scores = {
                key: float(
                    np.median([q["median_inlier_cos"] for q in qs if q["basic"]])
                )
                for (key, qs) in bypair.items()
                if sum((q["basic"] for q in qs))
                >= crossshot_POLICY["minimum_pair_support"]
            }
            for (a, b), qs in bypair.items():
                if (
                    a == b
                    or a not in info
                    or b not in info
                    or (max(info[a]) >= cut)
                    or (min(info[b]) < cut)
                ):
                    continue
                t = dict(
                    cut=cut,
                    a=a,
                    b=b,
                    pair_support=sum((q.get("positive", False) for q in qs)),
                    score=scores.get((a, b)),
                    rejections=[],
                    accepted=False,
                )
                if max(info[a]) >= min(info[b]) or tuple(sorted((a, b))) in hard:
                    t["rejections"].append("physical_cooccurrence_or_hard_veto")
                if tuple(sorted((a, b))) in negative:
                    t["rejections"].append("reliable_face_conflict")
                if min(info[b]) - max(info[a]) > max(
                    3, round(crossshot_POLICY["maximum_boundary_gap_seconds"] * fps)
                ):
                    t["rejections"].append("large_boundary_gap")
                if t["pair_support"] < crossshot_POLICY["minimum_pair_support"]:
                    t["rejections"].append(
                        "insufficient_distributed_garment_patch_evidence"
                    )
                rivals = [
                    v
                    for ((x, y), v) in scores.items()
                    if (x, y) != (a, b) and (y == b or x == a)
                ]
                t["competing_score"] = max(rivals) if rivals else None
                t["margin"] = (
                    None
                    if t["score"] is None or not rivals
                    else t["score"] - max(rivals)
                )
                if (
                    t["margin"] is not None
                    and t["margin"] < crossshot_POLICY["unique_margin"]
                ):
                    t["rejections"].append("competing_patch_match")
                trials.append(t)
    for t in sorted(trials, key=lambda t: (-(t["score"] or 0), t["a"], t["b"])):
        if t["rejections"]:
            continue
        ga = next((i for (i, es) in groups.items() if t["a"] in es))
        gb = next((i for (i, es) in groups.items() if t["b"] in es))
        if ga == gb:
            continue
        if any(
            (
                x in info
                and y in info
                and info[x] & info[y]
                or tuple(sorted((x, y))) in hard
                or tuple(sorted((x, y))) in negative
                for (x, y) in itertools.product(groups[ga], groups[gb])
            )
        ):
            t["rejections"].append("whole_group_conflict")
            continue
        groups[ga] |= groups.pop(gb)
        t["accepted"] = True
    result = rematerialize(base, groups, trials, g)
    evidence = dict(
        policy=crossshot_POLICY,
        boundaries=boundaries,
        rows=[
            {k: v for (k, v) in row.items() if k not in ["vectors", "xy"]}
            for row in features
        ],
        pairs=pair_rows,
        hard_vetoes=sorted(hard),
        reliable_face_negatives=sorted(negative),
    )
    return (result, evidence)


def shot_reassociation_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-09)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-09)


def actual_region(o, l, pid, f, packed):
    (W, H) = (l["width"], l["height"])
    sf = str(f)
    ix = o["candidate_region_index"].get(str(pid) + "/" + sf)
    if ix is not None:
        return (
            np.unpackbits(packed[ix["row"]], axis=-1)[:, :W].astype(bool),
            dict(kind="candidate", index=ix),
        )
    p = next((p for p in o["persons"] if p["person_id"] == pid))
    ob = next(
        (
            r
            for r in l["observations"]
            if str(r["id"]) == str(p.get("observation_ids", {}).get(sf))
        ),
        None,
    )
    if ob is None or ob["box"] != p["frames"][sf] or ob.get("visible_region") is None:
        return (None, None)
    (sub, box) = Regions(l["source_root"]).load(ob)
    (x, y, X, Y) = box
    mask = np.zeros((H, W), bool)
    mask[y:Y, x:X] = sub
    return (
        mask,
        dict(
            kind="exact_ledger_region",
            observation=ob["id"],
            region=ob["visible_region"],
        ),
    )


def shot_features(o, l, net):
    cuts = (
        [0]
        + [x["boundary"] for x in l["shot_boundary_evidence"] if x["accepted"]]
        + [o["frame_count"]]
    )
    requests = {}
    unavailable = []
    for p in o["persons"]:
        if p.get("role", "main") != "main":
            continue
        for a, b in zip(cuts, cuts[1:]):
            fs = sorted((int(f) for f in p["frames"] if a <= int(f) < b))
            if not fs:
                continue
            selected = sorted(
                {
                    fs[i]
                    for i in np.linspace(
                        0, len(fs) - 1, max(5, int(np.ceil(len(fs) / 8))), dtype=int
                    )
                }
            )
            for f in selected:
                requests.setdefault(f, []).append((p["person_id"], [a, b]))
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
    cap = cv2.VideoCapture(o["video"])
    rows = []
    vectors = []
    images = []
    pending = []

    def flush():
        if images:
            v = net.embed(images, batch=24)
            assert np.isfinite(v).all()
            vectors.extend(v)
            rows.extend(pending)
            images.clear()
            pending.clear()

    for f in range(max(requests, default=-1) + 1):
        (ok, im) = cap.read()
        assert ok
        if f not in requests:
            continue
        for pid, span in requests[f]:
            (mask, ix) = actual_region(o, l, pid, f, packed)
            if mask is None:
                unavailable.append([pid, f])
                continue
            (yy, xx) = np.where(mask)
            assert len(xx)
            (x, y, X, Y) = (
                int(xx.min()),
                int(yy.min()),
                int(xx.max() + 1),
                int(yy.max() + 1),
            )
            crop = im[y:Y, x:X].copy()
            crop[~mask[y:Y, x:X]] = 124
            images.append(crop)
            pending.append(
                dict(
                    entity=pid,
                    frame=f,
                    shot=span,
                    region=ix,
                    box=[x, y, X, Y],
                    mask_pixels=len(xx),
                )
            )
            if len(images) >= 24:
                flush()
    flush()
    cap.release()
    return (rows, np.array(vectors), unavailable)


def scan(o, l, b, meta, face, rr, body):
    cuts = (
        [0]
        + [x["boundary"] for x in l["shot_boundary_evidence"] if x["accepted"]]
        + [o["frame_count"]]
    )
    tests = []
    groups = []
    allpieces = []
    pq = {
        r["tids"][0]: r["q_index"]
        for r in meta["slot_rows"]
        if r["q_index"] is not None
    }
    if len(cuts) <= 2:
        return dict(tests=[], conflicted=[], pieces=[])
    for p in o["persons"]:
        if p.get("role", "main") != "main":
            continue
        pieces = []
        for a, end in zip(cuts, cuts[1:]):
            fs = sorted((int(f) for f in p["frames"] if a <= int(f) < end))
            if not fs:
                continue
            fv = []
            proof = []
            for f in fs:
                sf = str(f)
                ix = o["candidate_region_index"].get(str(p["person_id"]) + "/" + sf)
                matches = [
                    q["person_id"]
                    for q in b["persons"]
                    if q["frames"].get(sf) == p["frames"][sf]
                    and b["candidate_region_index"].get(str(q["person_id"]) + "/" + sf)
                    == ix
                ]
                if len(matches) != 1 or matches[0] not in pq:
                    continue
                v = face[
                    (face[:, 0] == pq[matches[0]])
                    & (face[:, 1] == f)
                    & (face[:, 4] >= 0.8)
                    & (face[:, 3] >= 20)
                ]
                fv.extend(v[:, 5:])
                proof.extend([[f, matches[0], pq[matches[0]]]] * len(v))
            bi = [
                i
                for (i, r) in enumerate(rr)
                if r["entity"] == p["person_id"] and r["shot"] == [a, end]
            ]
            bv = shot_reassociation_norm(body[bi])
            fv = shot_reassociation_norm(np.array(fv))
            piece = dict(id=p["person_id"], span=[a, end], frames=fs, face_rows=proof)
            if len(bv) >= 3 and len(fv) >= 5:
                fc = shot_reassociation_norm(fv.mean(0))
                bc = shot_reassociation_norm(bv.mean(0))
                piece.update(
                    face=fc,
                    body=bc,
                    face_within=float(np.quantile(fv @ fc, 0.1)),
                    body_within=float(np.quantile(bv @ bc, 0.1)),
                    bv=bv,
                )
            pieces.append(piece)
        allpieces.extend(
            [
                {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for (k, v) in x.items()
                    if k != "bv"
                }
                for x in pieces
            ]
        )
        conflicts = []
        for i, a in enumerate(pieces):
            for j, bp in enumerate(pieces[:i]):
                if "face" not in a or "face" not in bp:
                    continue
                fs = float(a["face"] @ bp["face"])
                bs = float(a["body"] @ bp["body"])
                bq = float(np.quantile(a["bv"] @ bp["bv"].T, 0.9))
                passed = (
                    min(a["face_within"], bp["face_within"]) > 0.8
                    and fs < min(a["face_within"], bp["face_within"]) - 0.5
                    and (bs < 0.8)
                    and (bq < min(a["body_within"], bp["body_within"]) - 0.2)
                )
                tests.append(
                    dict(
                        entity=p["person_id"],
                        spans=[bp["span"], a["span"]],
                        face=fs,
                        body=bs,
                        body_cross_q90=bq,
                        face_within=[bp["face_within"], a["face_within"]],
                        body_within=[bp["body_within"], a["body_within"]],
                        conflict=passed,
                    )
                )
                if passed:
                    conflicts.append([j, i])
        if conflicts:
            groups.append(
                dict(
                    entity=p["person_id"],
                    pieces=[
                        {
                            k: v
                            for (k, v) in x.items()
                            if k not in ["face", "body", "bv"]
                        }
                        for x in pieces
                    ],
                    conflicts=conflicts,
                )
            )
    return dict(tests=tests, conflicted=groups, pieces=allpieces)


def relink(observations, r):
    o = copy.deepcopy(observations)
    tests = []
    moves = []
    ps = {p["person_id"]: p for p in o["persons"]}
    if r and r["conflicted"]:
        pieces = r["pieces"]
        for conflict in r["conflicted"]:
            pid = conflict["entity"]
            own = [x for x in pieces if x["id"] == pid]
            pairs = {tuple(x) for x in conflict["conflicts"]}
            compatible = []
            for n in range(1, len(own) + 1):
                for ix in itertools.combinations(range(len(own)), n):
                    if not any((a in ix and b in ix for (a, b) in pairs)):
                        compatible.append(
                            (sum((len(own[i]["frames"]) for i in ix)), ix)
                        )
            compatible.sort(reverse=True)
            if len(compatible) > 1 and compatible[0][0] == compatible[1][0]:
                continue
            core = set(compatible[0][1])
            for ix, a in enumerate(own):
                if ix in core or "face" not in a:
                    continue
                rank = []
                for b in pieces:
                    if (
                        b["id"] == pid
                        or "face" not in b
                        or set(a["frames"]) & set(map(int, ps[b["id"]]["frames"]))
                    ):
                        continue
                    fs = float(np.array(a["face"]) @ b["face"])
                    bs = float(np.array(a["body"]) @ b["body"])
                    rank.append(
                        dict(
                            target=b["id"],
                            target_span=b["span"],
                            face=fs,
                            body=bs,
                            score=0.5 * fs + 0.5 * bs,
                            face_within=b["face_within"],
                        )
                    )
                rank.sort(key=lambda x: -x["score"])
                t = dict(entity=pid, span=a["span"], rank=rank, accepted=False)
                tests.append(t)
                if not rank:
                    continue
                b = rank[0]
                rival = max(
                    [x["score"] for x in rank[1:] if x["target"] != b["target"]] or [-1]
                )
                face_rival = max(
                    [x["face"] for x in rank[1:] if x["target"] != b["target"]] or [-1]
                )
                passed = (
                    min(a["face_within"], b["face_within"]) > 0.8
                    and b["face"] >= 0.4
                    and (b["body"] >= 0.5)
                    and (b["score"] - rival >= 0.1)
                    and (b["face"] - face_rival >= 0.2)
                )
                if not passed:
                    continue
                target = ps[b["target"]]
                parent = ps[pid]
                fs = [str(f) for f in a["frames"]]
                assert not set(fs) & set(target["frames"])
                archive = {}
                for field, value in list(parent.items()):
                    if (
                        isinstance(value, dict)
                        and value
                        and set(value).issubset(set(parent["frames"]))
                    ):
                        selected = {
                            f: copy.deepcopy(value[f]) for f in fs if f in value
                        }
                        archive[field] = selected
                for field, selected in archive.items():
                    target.setdefault(field, {}).update(selected)
                    for f in selected:
                        parent[field].pop(f)
                for sf in fs:
                    old = str(pid) + "/" + sf
                    new = str(target["person_id"]) + "/" + sf
                    if old in o["candidate_region_index"]:
                        o["candidate_region_index"][new] = o[
                            "candidate_region_index"
                        ].pop(old)
                move = dict(
                    source=pid,
                    target=target["person_id"],
                    frames=list(map(int, fs)),
                    evidence=t,
                    archive=archive,
                )
                moves.append(move)
                t["accepted"] = True
        if moves:
            o.setdefault("initial_reassociation_archive", []).extend(moves)
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    assert o["person_count"] == observations["person_count"]
    return (o, dict(tests=tests, moves=moves))


def repair_contiguous_fragments(observations, l, b, meta, ff):
    o = copy.deepcopy(observations)
    byobs = {str(x["id"]): x for x in l["observations"]}
    cuts = [x["boundary"] for x in l["shot_boundary_evidence"] if x["accepted"]]
    ps = {p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"}
    source = {}
    segments = []
    tests = []
    moves = []
    for pid, p in ps.items():
        prev = None
        seg = []
        for f in sorted(map(int, p["frames"])):
            r = byobs.get(str(p.get("observation_ids", {}).get(str(f))))
            sid = r.get("source_pid") if r else None
            source[pid, f] = sid
            if (
                sid is not None
                and prev is not None
                and (f == prev + 1)
                and (sid == source.get((pid, prev)))
                and (f not in cuts)
            ):
                seg.append(f)
            else:
                if seg:
                    segments.append((pid, seg))
                seg = [f] if sid is not None else []
            prev = f
        if seg:
            segments.append((pid, seg))
    candidates = []
    for pid, fs in segments:
        p = ps[pid]
        if len(fs) < 5 or len(fs) > len(p["frames"]) / 2:
            continue
        sid = source[pid, fs[0]]
        neighbors = []
        for qid, q in ps.items():
            if pid == qid or set(map(str, fs)) & set(q["frames"]):
                continue
            near = [
                f
                for f in [fs[0] - 1, fs[-1] + 1]
                if source.get((qid, f)) == sid
                and (not any((min(f, fs[0]) < c <= max(f, fs[-1]) for c in cuts)))
            ]
            if near:
                neighbors.append(qid)
        if len(neighbors) == 1:
            candidates.append((pid, fs, neighbors[0]))
    if candidates:
        pq = {
            r["tids"][0]: r["q_index"]
            for r in meta["slot_rows"]
            if r["q_index"] is not None
        }
        routed = {}
        for pid, p in ps.items():
            for sf, box in p["frames"].items():
                matches = [
                    q["person_id"]
                    for q in b["persons"]
                    if q["frames"].get(sf) == box
                    and b["candidate_region_index"].get(str(q["person_id"]) + "/" + sf)
                    == o["candidate_region_index"].get(str(pid) + "/" + sf)
                ]
                if len(matches) == 1 and matches[0] in pq:
                    rr = ff[
                        (ff[:, 0] == pq[matches[0]])
                        & (ff[:, 1] == int(sf))
                        & (ff[:, 4] >= 0.5)
                        & (ff[:, 3] >= 20)
                    ]
                    if len(rr) == 1:
                        routed[pid, int(sf)] = rr[0]

        def center(pid, fs):
            arr = np.array([routed[pid, f] for f in fs if (pid, f) in routed])
            if len(arr) < 5:
                return None
            v = arr[:, 5:]
            c = unit((v * (arr[:, 4] * np.minimum(1, arr[:, 3] / 80))[:, None]).sum(0))
            return (c, float(np.quantile(v @ c, 0.1)), len(v))

        for pid, fs, qid in candidates:
            frag = center(pid, fs)
            own = center(pid, set(map(int, ps[pid]["frames"])) - set(fs))
            target = center(qid, list(map(int, ps[qid]["frames"])))
            if frag is None or own is None or target is None:
                continue
            ownsim = float(frag[0] @ own[0])
            sim = float(frag[0] @ target[0])
            ev = dict(
                source=pid,
                target=qid,
                frames=fs,
                face_to_source=ownsim,
                face_to_target=sim,
                within=[frag[1], own[1], target[1]],
                face_frames=[frag[2], own[2], target[2]],
                raw_source=source[pid, fs[0]],
                accepted=False,
            )
            tests.append(ev)
            passed = (
                sim >= 0.5
                and ownsim < 0.2
                and (sim - ownsim >= 0.3)
                and (min(frag[1], target[1]) >= 0.65)
            )
            if not passed:
                continue
            p = ps[pid]
            q = ps[qid]
            archive = {}
            for field, value in p.items():
                if (
                    isinstance(value, dict)
                    and value
                    and set(value).issubset(set(p["frames"]))
                ):
                    archive[field] = {
                        str(f): copy.deepcopy(value[str(f)])
                        for f in fs
                        if str(f) in value
                    }
            for field, selected in archive.items():
                q.setdefault(field, {}).update(selected)
                for f in selected:
                    p[field].pop(f)
            for f in fs:
                old = f"{pid}/{f}"
                new = f"{qid}/{f}"
                if old in o["candidate_region_index"]:
                    o["candidate_region_index"][new] = o["candidate_region_index"].pop(
                        old
                    )
            ev["accepted"] = True
            moves.append(
                dict(source=pid, target=qid, frames=fs, evidence=ev, archive=archive)
            )
    if moves:
        o.setdefault("initial_reassociation_archive", []).extend(moves)
    return (o, dict(tests=tests, moves=moves))


def color_evidence(o, l, previous, rr, vec):
    cuts = [x["boundary"] for x in l["shot_boundary_evidence"] if x["accepted"]]
    tests = []
    if not cuts:
        return dict(tests=[], frames={})
    ps = {p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"}
    old = {p["person_id"]: p for p in previous["persons"]}
    groups = {}
    for i, r in enumerate(rr):
        f = str(r["frame"])
        box = old[r["entity"]]["frames"].get(f)
        owners = [pid for (pid, p) in ps.items() if p["frames"].get(f) == box]
        if len(owners) == 1:
            groups.setdefault(owners[0], []).append(i)
    centers = {
        pid: np.mean(vec[ix], axis=0) for (pid, ix) in groups.items() if len(ix) >= 3
    }
    centers = {p: v / np.linalg.norm(v) for (p, v) in centers.items()}
    pairs = []
    for a, va in centers.items():
        for b, vb in centers.items():
            if a >= b or set(ps[a]["frames"]) & set(ps[b]["frames"]):
                continue
            if float(va @ vb) >= 0.6:
                pairs.append((a, b, float(va @ vb)))
    if not pairs:
        return dict(tests=[], frames={})
    wanted = {}
    for pid in {p for (a, b, _) in pairs for p in [a, b]}:
        ix = groups[pid]
        for i in [
            ix[j]
            for j in np.unique(np.linspace(0, len(ix) - 1, min(5, len(ix)), dtype=int))
        ]:
            wanted.setdefault(rr[i]["frame"], []).append((pid, rr[i]))
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (H, W) = map(int, z["shape"])
    cap = cv2.VideoCapture(o["video"])
    hist = {}
    proof = {}
    for f in range(max(wanted) + 1):
        (ok, im) = cap.read()
        assert ok
        if f not in wanted:
            continue
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        for pid, r in wanted[f]:
            ix = o["candidate_region_index"].get(str(pid) + "/" + str(f))
            if ix is None:
                continue
            mask = np.unpackbits(packed[ix["row"]], axis=-1)[:, :W] > 0
            pix = hsv[mask]
            chrom = (pix[:, 1] >= 80) & (pix[:, 2] >= 40)
            fraction = float(chrom.mean())
            h = np.histogramdd(
                pix, bins=[18, 4, 4], range=[(0, 180), (0, 256), (0, 256)]
            )[0].ravel()
            h = h / max(1, h.sum())
            hist.setdefault(pid, []).append(h)
            proof.setdefault(pid, []).append(dict(frame=f, color_fraction=fraction))
    cap.release()
    for a, b, body in pairs:
        if min(len(hist.get(a, [])), len(hist.get(b, []))) < 3:
            continue
        ha = np.mean(hist[a], 0)
        hb = np.mean(hist[b], 0)
        sim = float(np.sqrt(ha * hb).sum())
        ca = min((x["color_fraction"] for x in proof[a]))
        cb = min((x["color_fraction"] for x in proof[b]))
        tests.append(
            dict(
                a=a,
                b=b,
                body=body,
                color=sim,
                min_colored=[ca, cb],
                proposed=body >= 0.65 and sim >= 0.95 and (min(ca, cb) >= 0.15),
            )
        )
    return dict(tests=tests, frames=proof)


from evaluation import save
from evaluation import read
from evaluation.detection.dense import read_frames
from evaluation.detection.fragments import iou
from evaluation.detection.observations import Regions
