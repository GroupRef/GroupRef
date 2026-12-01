from collections import defaultdict
from pathlib import Path
import argparse
import collections
import copy
import cv2
import hashlib
import itertools
import json
import numpy as np
import shutil
import sys

CONFIG = dict(
    frames_per_entity=8,
    erosion_kernel=3,
    min_pixels=64,
    pose_confidence=0.3,
    patch_width_fraction=0.5,
    patch_height_fraction=0.3,
    min_patch_side=8,
    patch_grid=3,
    minimum_mask_fraction=0.6,
    chromatic_saturation=40,
    chromatic_value=40,
    histogram_bins=170,
    pooling="symmetric_median_nearest_bhattacharyya",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def color_hist(image, mask):
    pixels = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[mask]
    if len(pixels) < 64:
        return None
    (h, s, v) = pixels.T.astype(np.int32)
    chromatic = (s >= 40) & (v >= 40)
    indices = np.where(
        chromatic,
        h // 10 * 9 + np.minimum(s // 86, 2) * 3 + np.minimum(v // 86, 2),
        162 + np.minimum(v // 32, 7),
    )
    hist = np.bincount(indices, minlength=170).astype(np.float32)
    return hist / hist.sum()


def descriptors(image, mask, keypoints, crop_box):
    (h, w) = mask.shape
    interior = cv2.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
    if interior.sum() < 64:
        interior = mask
    torso = np.zeros((h, w), np.uint8)
    k = np.asarray(keypoints) if keypoints is not None else None
    if k is not None and k.shape == (17, 3) and (np.min(k[[5, 6, 11, 12], 2]) >= 0.3):
        pts = k[[5, 6, 12, 11], :2] - np.asarray(crop_box[:2])
        cv2.fillConvexPoly(torso, np.rint(pts).astype(np.int32), 1)
    torso = torso.astype(bool) & interior
    torso_hist = color_hist(image, torso)
    (patches, patch_boxes) = ([], [])
    (pw, ph) = (max(8, round(w * 0.5)), max(8, round(h * 0.3)))
    for y in sorted(set(np.linspace(0, max(0, h - ph), 3).round().astype(int))):
        for x in sorted(set(np.linspace(0, max(0, w - pw), 3).round().astype(int))):
            m = interior[y : y + ph, x : x + pw]
            if not m.size or m.mean() < 0.6:
                continue
            hist = color_hist(image[y : y + ph, x : x + pw], m)
            if hist is not None:
                patches.append(hist)
                patch_boxes.append([int(x), int(y), int(x + pw), int(y + ph)])
    return (torso_hist, patches, patch_boxes, torso)


def pair_score(a, b):
    if not a or not b:
        return None
    similarity = np.sqrt(np.asarray(a)) @ np.sqrt(np.asarray(b)).T
    return float(
        min(np.median(similarity.max(axis=1)), np.median(similarity.max(axis=0)))
    )


def selected_rows(rows, per_entity_frames):
    frames = sorted(set((r["frame"] for r in rows)))
    chosen = (
        {
            frames[i]
            for i in np.linspace(
                0, len(frames) - 1, min(per_entity_frames, len(frames))
            )
            .round()
            .astype(int)
        }
        if frames
        else set()
    )
    return [r for r in rows if r["frame"] in chosen]


def entity_for(row, final):
    key = str(row["observation_id"])
    return final["body_observation_to_entity"].get(
        key, final.get("secondary_observation_to_entity", {}).get(key)
    )


def compute(final, region, ledger, mask_root):
    max_frames = CONFIG["frames_per_entity"]
    lookup = {}
    for o in ledger["observation_ledger"]:
        oid = o["body_observation_index"]
        oid = oid if oid is not None else f"S:{o['frame']}:{o['source_index']}"
        lookup[str(oid)] = o
    byentity = defaultdict(list)
    for row in region["rows"]:
        entity = entity_for(row, final)
        if entity is not None:
            byentity[int(entity)].append(row)
    ids = sorted((int(e["id"]) for e in final["entities"]))
    picked = {e: selected_rows(byentity[e], max_frames) for e in ids}
    required = {r["frame"] for rows in picked.values() for r in rows}
    frames = {}
    cap = cv2.VideoCapture(region["video"])
    try:
        for f in range(max(required, default=-1) + 1):
            (ok, im) = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {f}: {region['video']}")
            if f in required:
                frames[f] = im
    finally:
        cap.release()
    (masks, hs, ps, samples) = ({}, defaultdict(list), defaultdict(list), [])
    for e in ids:
        for row in picked[e]:
            mp = Path(mask_root) / row["mask_file"]
            if str(mp) not in masks:
                with np.load(mp) as z:
                    masks[str(mp)] = {k: z[k] for k in z.files}
            (x, y, X, Y) = row["crop_box"]
            im = frames[row["frame"]][y:Y, x:X]
            packed = masks[str(mp)][f"m{row['mask_index']}"]
            mask = np.unpackbits(packed, axis=-1)[:, : row["mask_shape"][1]].astype(
                bool
            )
            if im.shape[:2] != mask.shape:
                raise ValueError("Mask/pixel alignment mismatch")
            original = lookup[str(row["observation_id"])]
            (th, patches, boxes, torso) = descriptors(
                im, mask, original["detection"].get("keypoints"), row["crop_box"]
            )
            if th is not None:
                hs[e].append(th)
            ps[e].extend(patches)
            entry = dict(
                entity=e,
                frame=row["frame"],
                observation_id=row["observation_id"],
                crop_box=row["crop_box"],
                mask_source=row["mask_source"],
                mask_sha256=digest(mp),
                local_patch_boxes=boxes,
                torso_pixels=int(torso.sum()),
                torso_available=th is not None,
                local_patch_count=len(patches),
            )
            samples.append(entry)
    allframes = {e: {r["frame"] for r in byentity[e]} for e in ids}
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            pairs.append(
                dict(
                    a=a,
                    b=b,
                    torso_similarity=pair_score(hs[a], hs[b]),
                    local_patch_similarity=pair_score(ps[a], ps[b]),
                    same_frame_region_observations=len(allframes[a] & allframes[b]),
                )
            )
    matrices = {}
    for metric in ["torso_similarity", "local_patch_similarity"]:
        matrix = [[None for _ in ids] for _ in ids]
        for i, a in enumerate(ids):
            matrix[i][i] = (
                1.0 if (hs[a] if metric == "torso_similarity" else ps[a]) else None
            )
        for row in pairs:
            (i, j) = (ids.index(row["a"]), ids.index(row["b"]))
            matrix[i][j] = matrix[j][i] = row[metric]
        matrices[metric] = matrix
    rankings = {}
    for metric in matrices:
        per_entity = {}
        for e in ids:
            ranked = sorted(
                (
                    dict(
                        other=p["b"] if p["a"] == e else p["a"],
                        score=p[metric],
                        shared_frames=p["same_frame_region_observations"],
                    )
                    for p in pairs
                    if e in [p["a"], p["b"]] and p[metric] is not None
                ),
                key=lambda r: (-r["score"], r["other"]),
            )
            eligible = [r for r in ranked if r["shared_frames"] == 0]
            per_entity[e] = dict(all=ranked, no_same_frame_regions=eligible)
        for e, ranks in per_entity.items():
            for domain in ["all", "no_same_frame_regions"]:
                r = ranks[domain]
                if r:
                    other = per_entity[r[0]["other"]][domain]
                    ranks[domain + "_mutual_top1"] = bool(
                        other and other[0]["other"] == e
                    )
                    ranks[domain + "_margin"] = (
                        r[0]["score"] - r[1]["score"] if len(r) > 1 else None
                    )
        rankings[metric] = per_entity
    result = dict(
        entity_ids=ids,
        source_video=region["video"],
        entity_coverage=[
            dict(
                entity=e,
                region_rows=len(byentity[e]),
                selected_rows=len(picked[e]),
                torso_histograms=len(hs[e]),
                local_patch_histograms=len(ps[e]),
            )
            for e in ids
        ],
        matrices=matrices,
        pairs=pairs,
        rankings=rankings,
        samples=samples,
        target_count_used=False,
        reference_used=False,
        labels_used=False,
        entities_modified=False,
        limitation="Color-only diagnostic. Same-frame masks may be duplicate observations; no automatic merge or cannot-link is inferred.",
    )
    return result


read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    with np.load(p) as z:
        (h, w) = map(int, z["shape"])
        return np.unpackbits(z["packed"], axis=-1)[:, :w].reshape(h, w).astype(bool)


def save(p, x):
    Path(p).write_text(json.dumps(x, indent=2) + "\n")


def packed(p, m):
    np.savez_compressed(p, packed=np.packbits(m, axis=-1), shape=np.array(m.shape))


def labels_at(lab, points, radius=3):
    out = {}
    (H, W) = lab.shape
    for j, x, y in points:
        (x, y) = (round(x), round(y))
        (a, b) = (max(0, x - radius), max(0, y - radius))
        (A, C) = (min(W, x + radius + 1), min(H, y + radius + 1))
        if a >= A or b >= C:
            continue
        (yy, xx) = np.ogrid[b:C, a:A]
        values = np.unique(lab[b:C, a:A][(xx - x) ** 2 + (yy - y) ** 2 <= radius**2])
        for v in values:
            if v:
                out.setdefault(int(v), []).append(j)
    return out


def select_spatial(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    l = read(a.ledger)
    obs = {o["id"]: o for o in l["observations"]}
    plans = read(a.plan)
    plan = next(
        (
            p
            for p in plans["plans"]
            if p["model"] == l["model"] and p["sample_id"] == l["sample_id"]
        )
    )
    tasks = {str(t["observation_id"]): t for t in plan["tasks"]}
    priority = read(a.priority_runs)
    candidates = []
    mm = {}
    inputs = {
        a.ledger: sha(a.ledger),
        a.plan: sha(a.plan),
        a.priority_runs: sha(a.priority_runs),
    }
    for pi, arm in enumerate(priority):
        for rp in arm["runs"]:
            select_spatial = Path(rp)
            rows = read(select_spatial / "rows.json")
            receipt = read(select_spatial / "RUN.json")
            assert receipt["video_sha256"] == l["video_sha256"]
            assert not receipt["SAM21_loaded"] and (not receipt["SAM21_fallback"])
            inputs[str(select_spatial / "rows.json")] = sha(
                select_spatial / "rows.json"
            )
            inputs[str(select_spatial / "RUN.json")] = sha(select_spatial / "RUN.json")
            for rr in rows:
                if rr.get("state") != "complete":
                    continue
                oid = str(rr["observation_id"])
                o = obs[oid]
                t = tasks[oid]
                assert rr["original_task"] == t and rr["frame"] == o["frame"]
                assert sha(rr["mask_file"]) == rr["mask_sha256"]
                m = load(rr["mask_file"])
                (n, lab, stats, _) = cv2.connectedComponentsWithStats(
                    m.astype(np.uint8), 8
                )
                kp = np.asarray(o["pose"])
                points = [
                    (j, float(x), float(y))
                    for (j, (x, y, c)) in enumerate(kp)
                    if c >= 0.5 and 0 <= x < m.shape[1] and (0 <= y < m.shape[0])
                ]
                jh = labels_at(lab, points)
                facepts = [
                    ("face:" + str(j), x, y)
                    for (j, (x, y)) in enumerate(t["own_face_points"])
                ]
                fh = labels_at(lab, facepts)
                kept = set(jh) | set(fh)
                filtered = np.isin(lab, list(kept))
                residual = m & ~filtered
                ci = len(candidates)
                file = out / f"mask_{ci:03d}.npz"
                rpix = out / f"residual_{ci:03d}.npz"
                packed(file, filtered)
                packed(rpix, residual)
                comps = []
                for i in range(1, n):
                    comps.append(
                        dict(
                            component=i,
                            pixels=int(stats[i, 4]),
                            box=[
                                int(stats[i, 0]),
                                int(stats[i, 1]),
                                int(stats[i, 0] + stats[i, 2]),
                                int(stats[i, 1] + stats[i, 3]),
                            ],
                            owned_joint_indices=jh.get(i, []),
                            owned_face_points=fh.get(i, []),
                            kept=i in kept,
                        )
                    )
                body = G.supports(filtered, t["body_points"])
                owned = [
                    dict(
                        face_index=f["face_index"],
                        core=G.core_coverage(filtered, f["box"]),
                    )
                    for f in t["owned_faces"]
                ]
                foreign = [
                    dict(
                        face_index=f["face_index"],
                        owner_observation=f["owner_observation"],
                        core=G.core_coverage(filtered, f["box"]),
                    )
                    for f in t["foreign_faces"]
                ]
                neg = G.supports(filtered, t["negative_points"], radius=0)
                reasons = []
                if not filtered.any():
                    reasons.append("no_owned_visible_component")
                if body is None or body < G.QUALITY["min_body_support"]:
                    reasons.append("insufficient_body_anatomical_support")
                if any(
                    (
                        v["core"] is None
                        or v["core"] < G.QUALITY["min_owned_face_core_support"]
                        for v in owned
                    )
                ):
                    reasons.append("owned_face_not_supported")
                if any(
                    (
                        v["core"] is None
                        or v["core"] > G.QUALITY["max_foreign_face_core_capture"]
                        for v in foreign
                    )
                ):
                    reasons.append("foreign_face_contamination")
                if neg is not None and neg > 0:
                    reasons.append("foreign_face_positive_point_captured")
                heads = []
                for otherid, ot in tasks.items():
                    if otherid == oid or ot["frame"] != o["frame"]:
                        continue
                    ko = np.asarray(obs[otherid]["pose"])
                    ps = [
                        (j, float(x), float(y))
                        for (j, (x, y, c)) in enumerate(ko[:5])
                        if c >= 0.5 and 0 <= x < m.shape[1] and (0 <= y < m.shape[0])
                    ]
                    hits = [j for (j, x, y) in ps if captured(filtered, [x, y], 3)]
                    rawhits = [j for (j, x, y) in ps if captured(m, [x, y], 3)]
                    row = dict(
                        other_observation=otherid,
                        confident_head_joint_indices=[p[0] for p in ps],
                        captured_in_selected=hits,
                        captured_in_raw=rawhits,
                        independent_current_body=obs[otherid]["current_assignment"][
                            "entity"
                        ]
                        != o["current_assignment"]["entity"],
                    )
                    heads.append(row)
                    if row["independent_current_body"] and len(hits) >= 2:
                        reasons.append("kept_component_contains_independent_other_head")
                (ys, xs) = np.where(filtered)
                box = (
                    [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
                    if len(xs)
                    else None
                )
                cand = dict(
                    **copy.deepcopy(t),
                    candidate_index=ci,
                    prompt_priority=pi,
                    prompt_variant=arm["name"],
                    source_run=str(select_spatial),
                    source_row=rr,
                    mask_file=str(file),
                    mask_sha256=sha(file),
                    mask_bbox=box,
                    raw_mask_file=rr["mask_file"],
                    raw_mask_sha256=rr["mask_sha256"],
                    residual_file=str(rpix),
                    residual_sha256=sha(rpix),
                    residual_pixels=int(residual.sum()),
                    residual_semantics="Unassigned raw predicted pixels; not background and not removed detections.",
                    components=comps,
                    body_support=body,
                    owned_face_coverage=owned,
                    foreign_face_coverage=foreign,
                    negative_point_capture=neg,
                    head_competition=heads,
                    rejections=sorted(set(reasons)),
                    accepted_for_association=False,
                )
                candidates.append(cand)
                mm[ci] = filtered
    pairs = []
    selected = []
    for frame in sorted({t["frame"] for t in tasks.values()}):
        ids = sorted([k for (k, t) in tasks.items() if t["frame"] == frame])
        assert len(ids) == 2
        arms = [
            [r for r in candidates if str(r["observation_id"]) == oid] for oid in ids
        ]
        possible = []
        for x, y in itertools.product(*arms):
            (ma, mb) = (mm[x["candidate_index"]], mm[y["candidate_index"]])
            ios = float((ma & mb).sum() / max(1, min(ma.sum(), mb.sum())))
            reject = [
                dict(observation_id=r["observation_id"], reasons=r["rejections"])
                for r in [x, y]
                if r["rejections"]
            ]
            if ios > G.QUALITY["max_competing_mask_intersection_over_smaller"]:
                reject.append(dict(reason="sameframe_candidate_mask_overlap"))
            pair = dict(
                frame=frame,
                candidates=[x["candidate_index"], y["candidate_index"]],
                observations=ids,
                intersection_over_smaller=ios,
                accepted=not reject,
                rejections=reject,
                priority=[
                    max(x["prompt_priority"], y["prompt_priority"]),
                    x["prompt_priority"] + y["prompt_priority"],
                    x["prompt_priority"],
                    y["prompt_priority"],
                    x["candidate_index"],
                    y["candidate_index"],
                ],
            )
            pairs.append(pair)
            if pair["accepted"]:
                possible.append(pair)
        if possible:
            chosen = sorted(possible, key=lambda r: r["priority"])[0]
            for idx in chosen["candidates"]:
                r = copy.deepcopy(candidates[idx])
                r["accepted_for_association"] = True
                r["sameframe_mask_competition"] = [
                    dict(
                        other_observation=candidates[j]["observation_id"],
                        intersection_over_smaller=chosen["intersection_over_smaller"],
                    )
                    for j in chosen["candidates"]
                    if j != idx
                ]
                r["selected_pair"] = chosen
                selected.append(r)
        else:
            selected.append(
                dict(
                    frame=frame,
                    accepted_for_association=False,
                    reason="no_complete_two_person_candidate_pair",
                )
            )
    save(
        out / "AUDIT.json",
        dict(
            policy="Real connected components supported by current valid pose confidence>=.5 or independently owned face; circular radius3. All discarded mask pixels remain residual. Connected multi-head components rejected. Fixed prompt priority and complete two-person per-frame pairing.",
            source_hashes=inputs,
            candidates=candidates,
            pairs=pairs,
            selected=[
                {
                    k: r.get(k)
                    for k in [
                        "observation_id",
                        "frame",
                        "candidate_index",
                        "prompt_priority",
                        "accepted_for_association",
                        "reason",
                    ]
                }
                for r in selected
            ],
            models_inferred=False,
            old_cache_modified=False,
            reference_used=False,
            target_used=False,
            labels_used=False,
            code_sha256=sha(__file__),
        ),
    )
    save(out / "rows.json", [r for r in selected if r["accepted_for_association"]])
    save(
        out / "STATUS.json",
        dict(
            state="complete",
            candidate_masks=len(candidates),
            frames=len({t["frame"] for t in tasks.values()}),
            accepted_frames=len([r for r in selected if r["accepted_for_association"]])
            // 2,
            accepted_masks=sum((r["accepted_for_association"] for r in selected)),
            expected_masks=len(tasks),
        ),
    )
    cap = cv2.VideoCapture(l["video"])
    for i, r in enumerate(selected):
        if not r["accepted_for_association"]:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
        (ok, im) = cap.read()
        assert ok
        m = load(r["mask_file"])
        im[m] = (im[m] * 0.55 + np.array([255, 160, 0]) * 0.45).astype(np.uint8)
        cv2.imwrite(str(out / f"overlay_{i:03d}.jpg"), im)
    cap.release()
    print(json.dumps(read(out / "STATUS.json")))


def select_routes(a):
    s = Path(a.spatial)
    t = Path(a.temporal)
    out = Path(a.out)
    out.mkdir(exist_ok=False)
    sr = read(s / "rows.json")
    tr = read(t / "rows.json")
    ta = read(t / "AUDIT.json")
    rows = []
    route = []
    for f in sorted({r["frame"] for r in sr}):
        old = [r for r in sr if r["frame"] == f]
        new = [r for r in tr if r["frame"] == f]
        assert len(old) == 2
        if len(new) == 2:
            selected = new
            source = t
            kind = "static_intersect_nonconditioning_video_predictions"
            why = []
        else:
            selected = old
            source = s
            kind = "verified_spatial_sam31_fallback"
            why = [
                dict(
                    observation_id=r["observation_id"],
                    candidate_index=r["candidate_index"],
                    rejections=r["rejections"],
                )
                for r in ta["candidates"]
                if r["frame"] == f and r["rejections"]
            ]
        for r in selected:
            assert r["accepted_for_association"] and (not r["rejections"])
            assert sha(r["mask_file"]) == r["mask_sha256"]
            q = copy.deepcopy(r)
            q["selection_route"] = dict(
                kind=kind,
                source_rows=str(source / "rows.json"),
                source_rows_sha256=sha(source / "rows.json"),
                source_audit=str(source / "AUDIT.json"),
                source_audit_sha256=sha(source / "AUDIT.json"),
                temporal_unavailable_reasons=why,
            )
            rows.append(q)
        route.append(
            dict(
                frame=f,
                route=kind,
                observations=[r["observation_id"] for r in selected],
                temporal_failed_proposals=why,
            )
        )
    (out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    manifest = dict(
        policy="Prefer complete-frame passing actual temporal intersections. If none passes, preserve a passing complete-frame SAM3.1 spatial component pair, recording rejected temporal gates. No SAM2 fallback, no changed threshold.",
        input_sha256={
            str(d / f): sha(d / f)
            for d in [s, t]
            for f in ["rows.json", "AUDIT.json", "STATUS.json"]
        },
        frames=route,
        rows=len(rows),
        code_sha256=sha(__file__),
        adoption_ready=False,
        patch_and_closure_pending=True,
    )
    (out / "SELECTION.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for i, r in enumerate(rows):
        source = (
            s
            if r["selection_route"]["kind"] == "verified_spatial_sam31_fallback"
            else t
        )
        rr = read(source / "rows.json")
        j = next(
            (
                j
                for (j, v) in enumerate(rr)
                if str(v["observation_id"]) == str(r["observation_id"])
            )
        )
        shutil.copy2(source / f"overlay_{j:03d}.jpg", out / f"overlay_{i:03d}.jpg")
    print(
        json.dumps(
            dict(rows=len(rows), routes=[(x["frame"], x["route"]) for x in route])
        )
    )


def filter_and_check(m, o, t, tasks, obs):
    (n, lab, stats, _) = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    kp = np.asarray(o["pose"])
    pts = [
        (j, float(x), float(y))
        for (j, (x, y, c)) in enumerate(kp)
        if c >= 0.5 and 0 <= x < m.shape[1] and (0 <= y < m.shape[0])
    ]
    jh = labels_at(lab, pts)
    fh = labels_at(
        lab,
        [("face:" + str(j), x, y) for (j, (x, y)) in enumerate(t["own_face_points"])],
    )
    kept = set(jh) | set(fh)
    z = np.isin(lab, list(kept))
    comps = [
        dict(
            component=i,
            pixels=int(stats[i, 4]),
            owned_joint_indices=jh.get(i, []),
            owned_face_points=fh.get(i, []),
            kept=i in kept,
        )
        for i in range(1, n)
    ]
    body = G.supports(z, t["body_points"])
    owned = [
        dict(face_index=f["face_index"], core=G.core_coverage(z, f["box"]))
        for f in t["owned_faces"]
    ]
    foreign = [
        dict(
            face_index=f["face_index"],
            owner_observation=f["owner_observation"],
            core=G.core_coverage(z, f["box"]),
        )
        for f in t["foreign_faces"]
    ]
    neg = G.supports(z, t["negative_points"], radius=0)
    reasons = []
    if not z.any():
        reasons.append("no_owned_visible_component")
    if body is None or body < G.QUALITY["min_body_support"]:
        reasons.append("insufficient_body_anatomical_support")
    if any(
        (
            f["core"] is None or f["core"] < G.QUALITY["min_owned_face_core_support"]
            for f in owned
        )
    ):
        reasons.append("owned_face_not_supported")
    if any(
        (
            f["core"] is None or f["core"] > G.QUALITY["max_foreign_face_core_capture"]
            for f in foreign
        )
    ):
        reasons.append("foreign_face_contamination")
    if neg is not None and neg > 0:
        reasons.append("foreign_face_positive_point_captured")
    heads = []
    for oid, ot in tasks.items():
        if oid == str(t["observation_id"]) or ot["frame"] != o["frame"]:
            continue
        ps = [
            (j, float(x), float(y))
            for (j, (x, y, c)) in enumerate(np.asarray(obs[oid]["pose"])[:5])
            if c >= 0.5 and 0 <= x < m.shape[1] and (0 <= y < m.shape[0])
        ]
        hits = [j for (j, x, y) in ps if captured(z, [x, y], 3)]
        rr = dict(
            other_observation=oid,
            confident_head_joint_indices=[p[0] for p in ps],
            captured_in_selected=hits,
            independent_current_body=obs[oid]["current_assignment"]["entity"]
            != o["current_assignment"]["entity"],
        )
        heads.append(rr)
        if rr["independent_current_body"] and len(hits) >= 2:
            reasons.append("kept_component_contains_independent_other_head")
    supported = [
        j for (j, (x, y, c)) in enumerate(kp) if c >= 0.5 and captured(z, [x, y], 3)
    ]
    unsupported = [
        j
        for (j, (x, y, c)) in enumerate(kp)
        if c >= 0.5 and (not captured(z, [x, y], 3))
    ]
    return (
        z,
        dict(
            components=comps,
            body_support=body,
            owned_face_coverage=owned,
            foreign_face_coverage=foreign,
            negative_point_capture=neg,
            head_competition=heads,
            supported_confident_joint_indices=supported,
            unsupported_confident_joint_indices=unsupported,
            rejections=sorted(set(reasons)),
        ),
    )


def intersect_temporal(a, owner_hypotheses):
    out = Path(a.out)
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    l = read(a.ledger)
    obs = {str(o["id"]): o for o in l["observations"]}
    plan = next(
        (
            p
            for p in read(a.plan)["plans"]
            if p["model"] == l["model"] and p["sample_id"] == l["sample_id"]
        )
    )
    tasks = {str(t["observation_id"]): t for t in plan["tasks"]}
    audit = read(a.static_audit)
    patch = read(a.patch)
    assert patch["input_ledger_sha256"] == sha(a.ledger)
    assert patch["video_sha256"] == l["video_sha256"]
    assert sha(l["video"]) == l["video_sha256"]
    hashes = {p: sha(p) for p in [a.ledger, a.plan, a.static_audit, a.patch]}
    arms = []
    for p in a.temporal_runs:
        d = Path(p)
        intersect_temporal = read(d / "RUN.json")
        assert (
            intersect_temporal["state"] == "complete"
            and intersect_temporal["model_family"] == "SAM3.1-multiplex"
        )
        assert intersect_temporal["video_sha256"] == l["video_sha256"]
        assert (
            sha(intersect_temporal["checkpoint"]["path"])
            == intersect_temporal["checkpoint"]["sha256"]
        )
        rr = read(d / "ALL_RUNS.json")
        assert len(rr) == 2
        hashes[str(d / "RUN.json")] = sha(d / "RUN.json")
        hashes[str(d / "ALL_RUNS.json")] = sha(d / "ALL_RUNS.json")
        arms.append(dict(path=str(d), run=intersect_temporal, runs=rr))
    candidates = []
    masks = {}
    prediction_cache = {}
    for static in audit["candidates"]:
        oid = str(static["observation_id"])
        t = tasks[oid]
        o = obs[oid]
        assert static["frame"] == o["frame"]
        rawfile = static["raw_mask_file"]
        assert sha(rawfile) == static["raw_mask_sha256"]
        raw = load(rawfile)
        for ti, arm in enumerate(arms):
            preds = []
            proof = []
            seed_eligibility = []
            for rr in arm["runs"]:
                seed_matches = [
                    j
                    for (j, sid) in enumerate(rr["seed_observations"])
                    if owner_hypotheses.get(str(sid)) == owner_hypotheses.get(o["id"])
                ]
                assert len(seed_matches) == 1
                oi = seed_matches[0]
                sid = str(rr["seed_observations"][oi])
                sq = next(
                    (q for q in patch["results"] if str(q["observation_id"]) == sid),
                    None,
                )
                seed_eligibility.append(
                    dict(
                        seed_observation=sid,
                        object_index=oi,
                        patch_gate_passed=bool(sq and sq["patch_gate_passed"]),
                        canonical_face_validation_deferred=not bool(
                            sq and sq["patch_gate_passed"]
                        ),
                    )
                )
                pred = next(
                    (
                        r
                        for r in rr["outputs"]
                        if r["source_frame"] == o["frame"]
                        and r["is_conditioning_frame"] is False
                    ),
                    None,
                )
                if pred is None:
                    continue
                pp = pred["mask_file"]
                assert sha(pp) == pred["mask_sha256"]
                assert pred["actual_model_prediction"]
                key = (pp, oi)
                if key not in prediction_cache:
                    with np.load(pp) as z:
                        sh = list(z["shape"])
                        mm = (
                            np.unpackbits(z["packed"], axis=-1)[..., : sh[-1]]
                            .reshape(sh)
                            .astype(bool)
                        )
                    assert mm.shape[1:] == raw.shape
                    prediction_cache[key] = mm[oi]
                preds.append(prediction_cache[key])
                proof.append(
                    dict(
                        direction=rr["direction"],
                        seed_observation=sid,
                        object_index=oi,
                        mask_file=pp,
                        mask_sha256=pred["mask_sha256"],
                        source_frame=o["frame"],
                        source_bgr_sha256=pred["source_bgr_sha256"],
                        is_conditioning_frame=False,
                        actual_model_prediction=True,
                    )
                )
            if not preds:
                continue
            inter = raw.copy()
            for m in preds:
                inter &= m
            (selected, check) = filter_and_check(inter, o, t, tasks, obs)
            residual = raw & ~selected
            ci = len(candidates)
            mf = out / f"mask_{ci:03d}.npz"
            rf = out / f"residual_{ci:03d}.npz"
            packed(mf, selected)
            packed(rf, residual)
            (ys, xs) = np.where(selected)
            box = (
                [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
                if len(xs)
                else None
            )
            r = copy.deepcopy(t)
            r.update(check)
            r.update(
                candidate_index=ci,
                static_candidate_index=static["candidate_index"],
                prompt_priority=static["prompt_priority"],
                prompt_variant=static["prompt_variant"],
                temporal_priority=ti,
                temporal_run=arm["path"],
                source_run=static["source_run"],
                source_row=static["source_row"],
                raw_mask_file=rawfile,
                raw_mask_sha256=static["raw_mask_sha256"],
                mask_file=str(mf),
                mask_sha256=sha(mf),
                mask_bbox=box,
                residual_file=str(rf),
                residual_sha256=sha(rf),
                residual_pixels=int(residual.sum()),
                raw_static_pixels=int(raw.sum()),
                intersection_pixels=int(inter.sum()),
                selected_pixels=int(selected.sum()),
                residual_semantics="Unassigned original prediction pixels, including temporally unsupported visible parts; not background, no detections discarded.",
                temporal_predictions=proof,
                seed_eligibility=seed_eligibility,
                accepted_for_association=False,
            )
            candidates.append(r)
            masks[ci] = selected
    pairs = []
    selected = []
    for frame in sorted({t["frame"] for t in tasks.values()}):
        ids = sorted([k for (k, t) in tasks.items() if t["frame"] == frame])
        assert len(ids) == 2
        possible = []
        for x, y in itertools.product(
            *[[r for r in candidates if str(r["observation_id"]) == oid] for oid in ids]
        ):
            (ma, mb) = (masks[x["candidate_index"]], masks[y["candidate_index"]])
            ios = float((ma & mb).sum() / max(1, min(ma.sum(), mb.sum())))
            reject = [
                dict(observation=r["observation_id"], reasons=r["rejections"])
                for r in [x, y]
                if r["rejections"]
            ]
            if ios > G.QUALITY["max_competing_mask_intersection_over_smaller"]:
                reject.append(dict(reason="sameframe_candidate_mask_overlap"))
            priority = [
                max(x["prompt_priority"], y["prompt_priority"]),
                x["prompt_priority"] + y["prompt_priority"],
                max(x["temporal_priority"], y["temporal_priority"]),
                x["temporal_priority"] + y["temporal_priority"],
                x["prompt_priority"],
                y["prompt_priority"],
                x["temporal_priority"],
                y["temporal_priority"],
                x["candidate_index"],
                y["candidate_index"],
            ]
            pp = dict(
                frame=frame,
                candidates=[x["candidate_index"], y["candidate_index"]],
                observations=ids,
                intersection_over_smaller=ios,
                accepted=not reject,
                rejections=reject,
                priority=priority,
            )
            pairs.append(pp)
            if pp["accepted"]:
                possible.append(pp)
        if possible:
            p = min(possible, key=lambda r: r["priority"])
            for ci in p["candidates"]:
                r = copy.deepcopy(candidates[ci])
                r["accepted_for_association"] = True
                r["selected_pair"] = p
                r["sameframe_mask_competition"] = [
                    dict(
                        other_observation=candidates[j]["observation_id"],
                        intersection_over_smaller=p["intersection_over_smaller"],
                    )
                    for j in p["candidates"]
                    if j != ci
                ]
                selected.append(r)
    save(
        out / "AUDIT.json",
        dict(
            policy="Actual static mask intersected with all available non-conditioning forward/reverse predictions of the same video object within each temporal arm, then frozen component/geometry checks. Complete-frame pair and fixed prompt then temporal-arm priority.",
            source_hashes=hashes,
            candidates=candidates,
            pairs=pairs,
            selected=[
                {
                    k: r[k]
                    for k in [
                        "observation_id",
                        "frame",
                        "candidate_index",
                        "prompt_priority",
                        "temporal_priority",
                        "accepted_for_association",
                    ]
                }
                for r in selected
            ],
            code_sha256=sha(__file__),
            geometry_code_sha256=sha(G.__file__),
            component_code_sha256=sha(__file__),
            models_inferred=False,
            identity_changes_applied=False,
            owner_used_only_as_hypothesis=True,
            independent_ownership_revalidation_required=True,
            reference_used=False,
            target_count_used=False,
            labels_used=False,
        ),
    )
    save(out / "rows.json", selected)
    save(
        out / "STATUS.json",
        dict(
            state="complete",
            candidates=len(candidates),
            accepted_masks=len(selected),
            expected_masks=len(tasks),
            accepted_frames=len(selected) // 2,
            adoption_ready=False,
            closure_and_visual_review_pending=True,
        ),
    )
    cap = cv2.VideoCapture(l["video"])
    for i, r in enumerate(selected):
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
        (ok, im) = cap.read()
        assert ok
        m = masks[r["candidate_index"]]
        im[m] = (im[m] * 0.55 + np.array([255, 160, 0]) * 0.45).astype(np.uint8)
        cv2.imwrite(str(out / f"overlay_{i:03d}.jpg"), im)
    cap.release()
    print(json.dumps(read(out / "STATUS.json")))


def validate_regions(a):
    root = Path(a.regions)
    rs = read(root / "rows.json")
    l = read(a.ledger)
    plan = next(
        (
            p
            for p in read(a.plan)["plans"]
            if p["model"] == l["model"] and p["sample_id"] == l["sample_id"]
        )
    )
    ts = {str(t["observation_id"]): t for t in plan["tasks"]}
    obs = {str(o["id"]): o for o in l["observations"]}
    rows = []
    masks = {}
    for r in rs:
        t = ts[str(r["observation_id"])]
        assert r["frame"] == t["frame"]
        assert sha(r["mask_file"]) == r["mask_sha256"]
        m = load(r["mask_file"])
        masks[str(r["observation_id"])] = m
        body = G.supports(m, t["body_points"])
        own = [
            dict(face_index=f["face_index"], core=G.core_coverage(m, f["box"]))
            for f in t["owned_faces"]
        ]
        foreign = [
            dict(face_index=f["face_index"], core=G.core_coverage(m, f["box"]))
            for f in t["foreign_faces"]
        ]
        neg = G.supports(m, t["negative_points"], radius=0)
        gates = dict(
            mask_nonempty=bool(m.any()),
            body_support=body is not None and body >= G.QUALITY["min_body_support"],
            owned_faces=all(
                (
                    x["core"] is not None
                    and x["core"] >= G.QUALITY["min_owned_face_core_support"]
                    for x in own
                )
            ),
            foreign_faces=all(
                (
                    x["core"] is not None
                    and x["core"] <= G.QUALITY["max_foreign_face_core_capture"]
                    for x in foreign
                )
            ),
            negative_points=not t["negative_points"]
            and neg is None
            or (neg is not None and neg == 0),
        )
        kp = np.asarray(obs[str(r["observation_id"])]["pose"])
        unsupported = [
            j
            for (j, (x, y, c)) in enumerate(kp)
            if c >= 0.5 and (not captured(m, [x, y], 3))
        ]
        rows.append(
            dict(
                model=l["model"],
                sample_id=l["sample_id"],
                observation_id=r["observation_id"],
                frame=r["frame"],
                video_sha256=l["video_sha256"],
                mask_sha256=r["mask_sha256"],
                mask_digest=hashlib.sha256(
                    np.packbits(m, axis=-1).tobytes()
                ).hexdigest(),
                body_support=body,
                owned_face_coverage=own,
                foreign_face_coverage=foreign,
                negative_point_capture=neg,
                negative_point_source=dict(path=a.plan, sha256=sha(a.plan)),
                gates=gates,
                unsupported_confident_joint_indices=unsupported,
                selection_route=r["selection_route"],
                visual_review="Automatic geometry validation; no human pixel annotation.",
                visual_purity_unresolved=False,
                reasons=[],
            )
        )
    for row in rows:
        oid = str(row["observation_id"])
        rivals = [
            q
            for q in rows
            if q["frame"] == row["frame"] and str(q["observation_id"]) != oid
        ]
        ios = []
        for r in rivals:
            (x, y) = (masks[oid], masks[str(r["observation_id"])])
            ios.append(
                dict(
                    other_observation=r["observation_id"],
                    intersection_over_smaller=float(
                        (x & y).sum() / max(1, min(x.sum(), y.sum()))
                    ),
                )
            )
        row["sameframe_mask_competition"] = ios
        row["gates"]["sameframe_competition"] = all(
            (
                r["intersection_over_smaller"]
                <= G.QUALITY["max_competing_mask_intersection_over_smaller"]
                for r in ios
            )
        )
        row["accepted"] = all(row["gates"].values())
        row["accepted_for_installation"] = row["accepted"]
    out = Path(a.out)
    out.mkdir(exist_ok=False)
    v = dict(
        adoption_ready=all((r["accepted"] for r in rows)) and len(rows) == len(ts),
        scope="Spatial visible-region acceptance only. Independent patch and temporal ownership receipts remain mandatory.",
        rows=rows,
        quality=G.QUALITY,
        input_sha256={
            str(root / "rows.json"): sha(root / "rows.json"),
            str(root / "SELECTION.json"): sha(root / "SELECTION.json"),
            a.ledger: sha(a.ledger),
            a.plan: sha(a.plan),
        },
        code_sha256=sha(__file__),
        geometry_code_sha256=sha(G.__file__),
        no_raw_detections_removed=True,
        limits=["Mask boundaries are model estimates, not human pixel truth."],
    )
    (out / "VALIDATION.json").write_text(json.dumps(v, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                accepted=sum((r["accepted"] for r in rows)),
                total=len(rows),
                adoption_ready=v["adoption_ready"],
            )
        )
    )


proposals_read = lambda p: json.loads(Path(p).read_text())
proposals_sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def propose_ownership(a, basepath, graphpath, anchorpath, model, sample_id):
    spec = dict(model=model, sample_id=sample_id)
    basepath = Path(basepath)
    base = proposals_read(basepath)
    regionpath = Path(a.regions) / "rows.json"
    regions = proposals_read(regionpath)
    patchpath = Path(a.patch) / "RESULT.json"
    patch = proposals_read(patchpath)
    selection = proposals_read(Path(a.patch) / "SELECTION.json")
    assert patch["model"] == spec["model"] and patch["sample_id"] == spec["sample_id"]
    assert selection["base_sha256"] == proposals_sha(basepath)
    assert selection["regions_sha256"] == proposals_sha(regionpath)
    recpath = Path(a.recovered_faces) / "RESULT.json"
    recovered = proposals_read(recpath)
    control = proposals_read(a.encoder_control)
    graph = proposals_read(graphpath)
    g = proposals_read(anchorpath)
    frames = {str(r["index"]): r["frame"] for r in g["body_anchors"]}
    owner = {str(k): v for (k, v) in base["body_observation_to_entity"].items()}
    owner.update(base.get("secondary_observation_to_entity", {}))
    frames.update({str(r["observation_id"]): r["frame"] for r in regions})
    for k in owner:
        if k.startswith("S:"):
            frames[k] = int(k.split(":")[1])
    sources = {
        str(basepath): proposals_sha(basepath),
        str(regionpath): proposals_sha(regionpath),
        str(patchpath): proposals_sha(patchpath),
        str(graphpath): proposals_sha(graphpath),
        str(recpath): proposals_sha(recpath),
        str(a.encoder_control): proposals_sha(a.encoder_control),
    }
    transfers = []
    decisions = []
    unresolved = []
    proposed = {}
    regionmap = {str(r["observation_id"]): r for r in regions}

    def evidence(r):
        return dict(
            frame=r["frame"],
            region_path=str(regionpath),
            region_sha256=proposals_sha(regionpath),
            mask_file=r["mask_file"],
            mask_sha256=r["mask_sha256"],
            body_support=r["body_support"],
            owned_face_coverage=r["owned_face_coverage"],
            foreign_face_coverage=r["foreign_face_coverage"],
            sameframe_mask_competition=r["sameframe_mask_competition"],
        )

    for q in patch["results"]:
        rid = str(q["observation_id"])
        rr = regionmap[rid]
        valid = [
            s for s in q["scores"] if s["legal"] and s["positive_score"] is not None
        ]
        valid.sort(key=lambda s: -s["positive_score"])
        winner = valid[0] if valid else None
        accepted = bool(
            rr["accepted_for_association"]
            and winner
            and (
                winner["positive_prototypes"] >= patch["policy"]["minimum_pair_support"]
            )
            and (winner["positive_score"] >= patch["policy"]["minimum_inlier_cosine"])
            and (q["margin"] is None or q["margin"] >= patch["policy"]["unique_margin"])
        )
        ev = dict(
            **evidence(rr),
            patch_result=str(patchpath),
            patch_sha256=proposals_sha(patchpath),
            scores=q["scores"],
            absolute_score=winner["positive_score"] if winner else None,
            margin=q["margin"],
            rule="pure_mask_distributed_local_patches_multiple_full_history_prototypes",
            policy=patch["policy"],
        )
        decisions.append(
            dict(
                observation_id=q["observation_id"],
                accepted=accepted,
                to_entity=winner["entity"] if accepted else None,
                evidence=ev,
            )
        )
        if accepted:
            proposed[rid] = (winner["entity"], "distributed_garment_patch_evidence", ev)
    overrides = {}
    attachments = {}
    for rr in regions:
        if not rr["accepted_for_association"]:
            continue
        for f in rr["owned_faces"]:
            candidates = [
                node
                for (node, n) in graph["face_nodes"].items()
                if n["frame"] == rr["frame"]
                and max((abs(x - y) for (x, y) in zip(n["face_box"], f["box"]))) < 0.1
            ]
            if len(candidates) != 1:
                continue
            node = candidates[0]
            es = base.get("face_node_to_entities", {}).get(node, [])
            if len(es) != 1:
                continue
            e = es[0]
            rid = str(rr["observation_id"])
            core = next(
                (
                    z["core"]
                    for z in rr["owned_face_coverage"]
                    if z["face_index"] == f["face_index"]
                ),
                0,
            )
            if core < 0.9 or any(
                (z["core"] > 0.1 for z in rr["foreign_face_coverage"])
            ):
                continue
            if rid in proposed and proposed[rid][0] != e:
                unresolved.append(
                    dict(
                        observation_id=rr["observation_id"],
                        reason="independent_face_patch_disagreement",
                        face_entity=e,
                        patch_entity=proposed[rid][0],
                    )
                )
                proposed.pop(rid)
                continue
            ev = dict(
                **evidence(rr),
                canonical_face=node,
                existing_face_entity=e,
                face_geometry=f,
                graph_sha256=proposals_sha(graphpath),
            )
            proposed[rid] = (
                e,
                "existing_video_face_identity_with_corrected_body_attachment",
                ev,
            )
            overrides[node] = dict(
                entity=e,
                reason="preserve_existing_face_identity_when_body_region_owner_changes",
                evidence=ev,
            )
            attachments[node] = dict(
                entity=e,
                observation_id=rr["observation_id"],
                frame=rr["frame"],
                status="attached",
                evidence=ev,
            )
    effective = dict(owner)
    effective.update({rid: v[0] for (rid, v) in proposed.items()})
    occupancy = collections.defaultdict(list)
    for rid, e in effective.items():
        occupancy[e, frames[rid]].append(rid)
    for rid, (e, reason, ev) in proposed.items():
        duplicate = occupancy[e, frames[rid]]
        if len(duplicate) > 1:
            unresolved.append(
                dict(
                    observation_id=rid,
                    reason="destination_already_has_body_same_frame",
                    competing_observations=duplicate,
                )
            )
            continue
        if owner.get(rid) != e:
            transfers.append(
                dict(
                    observation_id=regionmap[rid]["observation_id"],
                    from_entity=owner.get(rid),
                    to_entity=e,
                    reason=reason,
                    evidence=ev,
                )
            )
    transfer_ids = {str(t["observation_id"]) for t in transfers}
    accepted_owner = dict(owner)
    accepted_owner.update({str(t["observation_id"]): t["to_entity"] for t in transfers})
    attachments = {
        n: v
        for (n, v) in attachments.items()
        if accepted_owner.get(str(v["observation_id"])) == v["entity"]
    }
    overrides = {n: v for (n, v) in overrides.items() if n in attachments}
    additions = {}
    vectorpath = Path(a.recovered_faces) / "vectors.npz"
    if recovered["rows"] and (not control.get("passed")):
        raise ValueError("Recovered face encoder parity is unverified")
    encoder_sha = control.get("actual_pretrained_model_sha256")
    for r in recovered["rows"]:
        node = r["raw_face_id"]
        rid = next(
            (
                str(rr["observation_id"])
                for rr in regions
                if rr["frame"] == r["frame"]
                and any(
                    (f["face_index"] == r["raw_face_index"] for f in rr["owned_faces"])
                )
            ),
            None,
        )
        additions[node] = dict(
            frame=r["frame"],
            face_box=r["raw_face_box"],
            source=dict(
                kind="raw_face_detection",
                path=recovered["raw_face_source"],
                sha256=recovered["raw_face_source_sha256"],
                face_index=r["raw_face_index"],
                video_sha256=recovered["video_sha256"],
                decoded_pixel_sha256=r["decoded_bgr_sha256"],
            ),
            embedding=dict(
                available=True,
                path=str(vectorpath),
                sha256=proposals_sha(vectorpath),
                feature_index=r["feature_index"],
                model=recovered["encoder_key"],
                encoder_sha256=encoder_sha,
                aligned_pixel_sha256=r["alignment_bgr_sha256"],
            ),
            detection_confidence=r["detector_confidence"],
            identity_evidence_source="body_patch_association_not_weak_face_cosine",
            device="cpu",
        )
        if rid is not None and rid in transfer_ids:
            e = accepted_owner[rid]
            ev = dict(
                association=next(
                    (
                        t["evidence"]
                        for t in transfers
                        if str(t["observation_id"]) == rid
                    )
                ),
                actual_pose_candidates=r["actual_pose_candidates"],
                face_embedding_not_used_to_force_identity=True,
            )
            overrides[node] = dict(
                entity=e,
                reason="actual_face_attached_to_body_with_independent_video_garment_identity",
                evidence=ev,
            )
            attachments[node] = dict(
                entity=e,
                observation_id=regionmap[rid]["observation_id"],
                frame=r["frame"],
                status="attached",
                evidence=ev,
            )
    for rr in regions:
        if str(rr["observation_id"]) not in proposed:
            unresolved.append(
                dict(
                    observation_id=rr["observation_id"],
                    frame=rr["frame"],
                    reason="no_accepted_long_history_patch_or_canonical_face_evidence",
                    observations_preserved=True,
                )
            )
    result = dict(
        version="ownership-followup-association",
        rows=[
            dict(
                model=spec["model"],
                sample_id=spec["sample_id"],
                base_sha256=proposals_sha(basepath),
                transfers=transfers,
                additional_face_observations=additions,
                face_owner_overrides=overrides,
                face_body_attachments=attachments,
                decisions=decisions,
                unresolved=unresolved,
                sources=sources,
            )
        ],
        reference_used=False,
        target_count_used=False,
        human_labels_used=False,
        formal_replaced=False,
        code_sha256=proposals_sha(__file__),
    )
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                transfers=[
                    {
                        k: t[k]
                        for k in [
                            "observation_id",
                            "from_entity",
                            "to_entity",
                            "reason",
                        ]
                    }
                    for t in transfers
                ],
                faces=list(overrides),
                unresolved=unresolved,
            )
        )
    )


def propose_bridges(a, basepath, anchorpath, model, sample_id):
    p = proposals_read(a.association)
    b = proposals_read(a.bridge)
    spec = dict(model=model, sample_id=sample_id)
    basepath = Path(basepath)
    base = proposals_read(basepath)
    rows = proposals_read(Path(a.regions) / "rows.json")
    region = {str(r["observation_id"]): r for r in rows}
    assert all(
        (
            q["model"] == spec["model"] and q["sample_id"] == spec["sample_id"]
            for q in b["bridges"]
        )
    )
    rec = next(
        (
            r
            for r in p["rows"]
            if r["model"] == spec["model"] and r["sample_id"] == spec["sample_id"]
        )
    )
    assert rec["base_sha256"] == proposals_sha(basepath)
    g = proposals_read(anchorpath)
    frames = {str(r["index"]): r["frame"] for r in g["body_anchors"]}
    frames.update({str(r["observation_id"]): r["frame"] for r in rows})
    owner = {str(k): v for (k, v) in base["body_observation_to_entity"].items()}
    owner.update(base.get("secondary_observation_to_entity", {}))
    owner.update({str(t["observation_id"]): t["to_entity"] for t in rec["transfers"]})
    for oid in owner:
        if oid.startswith("S:"):
            frames[oid] = int(oid.split(":")[1])
    decisions = []
    for q in b["bridges"]:
        (left, right, mid) = map(
            str,
            [
                q["left_observation_id"],
                q["right_observation_id"],
                q["candidate_observation_id"],
            ],
        )
        reject = []
        e = owner.get(left)
        if not q.get("accepted", False):
            reject.append("video_bridge_not_accepted")
        if e is None or owner.get(right) != e:
            reject.append("endpoints_not_independently_same_entity")
        if mid not in region or not region[mid]["accepted_for_association"]:
            reject.append("candidate_region_not_accepted")
        if not (
            frames[left] < frames[mid] < frames[right]
            and frames[right] - frames[left] == 2
        ):
            reject.append("not_single_actual_frame_gap")
        existing = [
            oid
            for (oid, entity) in owner.items()
            if entity == e and frames[oid] == frames[mid] and (oid != mid)
        ]
        if existing:
            reject.append("entity_already_has_other_body_at_gap_frame")
        if owner.get(mid) not in [None, e]:
            reject.append("candidate_already_owned_by_another_entity")
        ev = {
            "bridge_path": a.bridge,
            "bridge_sha256": proposals_sha(a.bridge),
            "bridge": q,
            "left_entity": owner.get(left),
            "right_entity": owner.get(right),
            "endpoint_sources": [
                t for t in rec["transfers"] if str(t["observation_id"]) in [left, right]
            ],
            "sameframe_conflicting_bodies": existing,
        }
        decisions.append(
            {
                "observation_id": q["candidate_observation_id"],
                "accepted": not reject,
                "rejections": reject,
                "evidence": ev,
            }
        )
        if not reject and owner.get(mid) != e:
            rec["transfers"].append(
                {
                    "observation_id": q["candidate_observation_id"],
                    "from_entity": owner.get(mid),
                    "to_entity": e,
                    "reason": "independent_video_memory_single_frame_bridge_between_confirmed_owners",
                    "evidence": ev,
                }
            )
            owner[mid] = e
            rec["unresolved"] = [
                u for u in rec["unresolved"] if str(u["observation_id"]) != mid
            ]
    rec["short_bridge_decisions"] = decisions
    p["version"] = "ownership-followup-association-applied"
    p["finalization"] = {
        "source_association": a.association,
        "source_sha256": proposals_sha(a.association),
        "bridge": a.bridge,
        "bridge_sha256": proposals_sha(a.bridge),
        "code_sha256": proposals_sha(__file__),
        "new_face_observations": 0,
    }
    dest = Path(a.out)
    assert not dest.exists()
    dest.write_text(json.dumps(p, indent=2) + "\n")
    print(
        json.dumps(
            {
                "transfers": [
                    {k: t[k] for k in ["observation_id", "from_entity", "to_entity"]}
                    for t in rec["transfers"]
                ],
                "bridges": [
                    {k: d[k] for k in ["observation_id", "accepted", "rejections"]}
                    for d in decisions
                ],
                "unresolved": rec["unresolved"],
            }
        )
    )


from evaluation.detection.local_ownership_ops import evidence as G
from evaluation.detection.local_ownership_ops.evidence import captured
