from collections import Counter
from collections import defaultdict
from pathlib import Path
import collections
import copy
import cv2
import itertools
import json
import math
import numpy as np


def propose(o):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    out = []
    for p in ps:
        if p.get("pose_ids") or len(p["frames"]) < 5:
            continue
        best = None
        for q in ps:
            if p is q or not q.get("pose_ids"):
                continue
            common = set(p["frames"]) & set(q["frames"])
            good = 0
            for f in common:
                (a, b) = (p["frames"][f], q["frames"][f])
                w = a[2] - a[0]
                h = a[3] - a[1]
                area = w * h
                ba = (b[2] - b[0]) * (b[3] - b[1])
                inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                    0, min(a[3], b[3]) - max(a[1], b[1])
                )
                if (
                    area > 0
                    and ba > 0
                    and (inter / area >= 0.55)
                    and (area / ba <= 0.4)
                    and (w / max(h, 1) >= 1.25)
                    and (a[1] > b[1] + 0.25 * (b[3] - b[1]))
                ):
                    good += 1
            rate = good / len(p["frames"])
            if rate >= 0.8 and (best is None or rate > best["support"]):
                best = {
                    "id": p["person_id"],
                    "owner": q["person_id"],
                    "support": rate,
                    "frames": len(p["frames"]),
                    "reason": "wide lower-body partial region without independent pose",
                }
        if best:
            out.append(best)
    return out


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(
        1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def bridge(o):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    out = []
    for p in ps:
        fs = sorted(map(int, p["frames"]))
        if not fs or len(fs) > 5 or fs[-1] - fs[0] > 4:
            continue
        candidates = []
        for q in ps:
            if p is q or len(q["frames"]) < 20 or set(p["frames"]) & set(q["frames"]):
                continue
            if not set(p.get("pose_ids") or []) & set(q.get("pose_ids") or []):
                continue
            qs = sorted(map(int, q["frames"]))
            left = [f for f in qs if f < fs[0]]
            right = [f for f in qs if f > fs[-1]]
            if not left or not right:
                continue
            (l, r) = (left[-1], right[0])
            if fs[0] - l > 2 or r - fs[-1] > 2:
                continue
            vals = []
            for f in fs:
                a = q["frames"][str(l)]
                b = q["frames"][str(r)]
                t = (f - l) / (r - l)
                pred = [x * (1 - t) + y * t for (x, y) in zip(a, b)]
                vals.append(iou(p["frames"][str(f)], pred))
            if min(vals) >= 0.65:
                candidates.append(
                    {
                        "id": p["person_id"],
                        "owner": q["person_id"],
                        "min_interpolated_iou": min(vals),
                        "boundary": [l, r],
                        "reason": "same video pose segment, no cooccurrence, two-sided geometric continuity",
                    }
                )
        if len(candidates) == 1:
            out.extend(candidates)
    return out


def pose_pairs(o, l, person):
    obs = {str(x["id"]): x for x in l["observations"]}
    p = next((p for p in o["persons"] if p["person_id"] == person))
    pair = []

    def pose(p, f):
        a = np.asarray(
            obs.get(str(p.get("observation_ids", {}).get(str(f))), {}).get("pose", [])
        )
        return a if a.shape == (17, 3) else None

    for q in o["persons"]:
        if p is q or q.get("role", "main") != "main":
            continue
        errors = [[], []]
        count = 0
        for f in set(p["frames"]) & set(q["frames"]):
            a = pose(p, f)
            b = pose(q, f)
            if a is None or b is None:
                continue
            valid = (a[:, 2] >= 0.5) & (b[:, 2] >= 0.5)
            if valid.sum() < 6:
                continue
            A = a[valid, :2]
            B = b[valid, :2]
            A = A - A.mean(0)
            B = B - B.mean(0)
            A = A / max(1, np.linalg.norm(A))
            B = B / max(1, np.linalg.norm(B))
            errors[0].append(float(np.linalg.norm(A - B)))
            errors[1].append(float(np.linalg.norm(A - B * np.array([-1, 1]))))
            count += 1
        if count >= 5:
            pair.append(
                {
                    "owner": q["person_id"],
                    "n": count,
                    "direct": float(np.median(errors[0])),
                    "mirror": float(np.median(errors[1])),
                }
            )
    return pair


def short_ownership(o, person, frames, infer):
    p = next((p for p in o["persons"] if p["person_id"] == person))
    evidence = []
    for f in frames:
        (masks, _) = infer(f, "person")
        (N, H, W) = masks.shape
        b = p["frames"][str(f)]
        (x, y, X, Y) = map(int, np.rint(b))
        x = max(0, x)
        y = max(0, y)
        X = min(W, X)
        Y = min(H, Y)
        area = max(1, (X - x) * (Y - y))
        hits = []
        explained = np.zeros((Y - y, X - x), bool)
        union = np.zeros_like(explained)
        for i, mask in enumerate(masks):
            (yy, xx) = np.where(mask)
            if not len(xx):
                continue
            inter = int(mask[y:Y, x:X].sum())
            fraction = inter / area
            part = inter / len(xx)
            if fraction < 0.1:
                continue
            box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            owners = []
            for q in o["persons"]:
                if (
                    q["person_id"] == p["person_id"]
                    or q.get("role", "main") != "main"
                    or len(q["frames"]) <= 20
                    or (str(f) not in q["frames"])
                ):
                    continue
                score = iou(box, q["frames"][str(f)])
                if score >= 0.55:
                    owners.append({"person": q["person_id"], "iou": score})
            union |= mask[y:Y, x:X]
            if owners:
                explained |= mask[y:Y, x:X]
            hits.append(
                {
                    "mask": i,
                    "box": box,
                    "fraction_of_candidate": fraction,
                    "fraction_of_mask": part,
                    "owners": owners,
                }
            )
        coverage = float(union.mean())
        explain = float(explained.sum() / max(1, union.sum()))
        evidence.append(
            {
                "frame": f,
                "coverage": coverage,
                "explained_fraction": explain,
                "masks": hits,
                "all_explained": coverage >= 0.3
                and explain >= 0.95
                and all((h["owners"] for h in hits)),
            }
        )
    return dict(
        person=person,
        evidence=evidence,
        eligible=bool(evidence) and all((e["all_explained"] for e in evidence)),
    )


def reflection(o, l, person, frames, infer):
    p = next((p for p in o["persons"] if p["person_id"] == person))
    ev = []
    surface = True
    for f in frames:
        box = p["frames"][str(f)]
        coverage = {}
        for word in ["glass pane", "mirror"]:
            (masks, _) = infer(f, word)
            (_, H, W) = masks.shape
            (x, y, X, Y) = np.rint(box).astype(int)
            x = max(0, x)
            y = max(0, y)
            X = min(W, X)
            Y = min(H, Y)
            coverage[word] = (
                float(np.any(masks[:, y:Y, x:X], axis=0).mean())
                if len(masks) and X > x and (Y > y)
                else 0.0
            )
        ev.append(
            dict(frame=f, box=[int(x), int(y), int(X), int(Y)], coverage=coverage)
        )
        if max(coverage.values()) <= 0.8:
            surface = False
            break
    refl = []
    pixel = []
    if surface:
        for e in ev:
            f = e["frame"]
            (x, y, X, Y) = e["box"]
            (rm, _) = infer(f, "reflection of a person")
            (pm, _) = infer(f, "person")
            r = (
                np.any(rm[:, y:Y, x:X], axis=0)
                if len(rm)
                else np.zeros((Y - y, X - x), bool)
            )
            b = np.any(pm[:, y:Y, x:X], axis=0) if len(pm) else np.zeros_like(r)
            refl.append(float(r.mean()))
            pixel.append(float((b & r).sum() / max(1, b.sum())))
    pairs = pose_pairs(o, l, person)
    candidates = [
        q
        for q in pairs
        if q["n"] >= 20 and q["mirror"] < 0.25 and (q["direct"] - q["mirror"] > 0.3)
    ]
    reflected = bool(surface and min(refl) > 0.5) or (
        len(pixel) == 3 and min(pixel) >= 0.8
    )
    return dict(
        person=person,
        eligible=bool(surface and (reflected or len(candidates) == 1)),
        surface_coverage=[e["coverage"] for e in ev],
        reflection_semantic=reflected,
        visible_person_reflection_support=pixel,
        mirrored_pose_owners=candidates,
        basis="surface plus independent reflection evidence; preserve original observations",
    )


CONFIG = dict(
    window_frames=8,
    min_frames=3,
    short_gap=3,
    endpoint_iou=0.85,
    window_iou=0.6,
    pose_conf=0.3,
    pose_distance=0.12,
    minimum_common_joints=3,
    cross_shot_gap=32,
    body_positive=0.7,
    face_positive=0.45,
    face_with_head=0.3,
    head_positive=0.75,
    unique_margin=0.08,
    appearance_window="fixed_endpoint",
    reference_used=False,
    target_count_used=False,
)
COLOR_CONFIG = dict(
    color_body_positive=0.6,
    color_positive=0.6,
    body_only_color_positive=0.75,
    color_unique_margin=0.08,
    internal_window_iou=0.3,
    large_face_min_side=64,
    large_face_min_frames=3,
    color_min_frames=3,
)


def fragment_repair_iou(a, b):
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(1.0, aa + bb - intersection)


def refine(
    graph,
    regions,
    vectors,
    rows,
    base_result,
    *,
    graph_details=None,
    face_pairs=None,
    cuts=None,
    ledger=None,
    face_rows=None,
    color_evidence=None,
    variant="default",
):
    (detail, face_pairs, ledger) = (graph_details or {}, face_pairs or {}, ledger or {})
    if variant not in ["default", "color", "inherited"]:
        raise ValueError("Unknown fragment variant")
    color_variant = variant in ["color", "inherited"]
    cuts = sorted(cuts or [])
    if isinstance(rows, dict):
        rows = rows["rows"]
    if isinstance(vectors, dict):
        vectors = vectors["vectors"]
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected finite real feature matrix")
    vector = {r["observation_id"]: vectors[r["feature_index"]] for r in rows}
    obs = {o["observation_id"]: o for o in regions["observations"]}
    owner = {
        str(i): int(e) for (i, e) in base_result["body_observation_to_entity"].items()
    }
    entities = {int(e["id"]): e for e in base_result["entities"]}
    groups = {e: {e} for e in entities}
    detection = {
        o["body_observation_index"]: o["detection"]
        for o in ledger.get("observation_ledger", [])
        if o["role"] == "primary"
    }
    canonical_pid = {a["index"]: a["pid"] for a in graph.get("body_anchors", [])}
    info = {}
    for eid, entity in entities.items():
        ids = sorted(entity["observations"], key=lambda i: (obs[i]["frame"], i))
        if not ids:
            continue
        fs = {obs[i]["frame"] for i in ids}
        info[eid] = dict(
            ids=ids,
            frames=fs,
            start=min(fs),
            end=max(fs),
            pids={obs[i]["source_physical_id"] for i in ids},
        )
    (node_owner, face_tracks) = ({}, defaultdict(set))
    for node in detail.get("nodes", []):
        owners = {owner[str(i)] for i in node["observations"]}
        if len(owners) != 1:
            raise ValueError("Base result splits a frozen graph node")
        eid = next(iter(owners))
        node_owner[node["id"]] = eid
        face_tracks[eid].update(node.get("face_tracklets", []))
    pair_face = {
        tuple(sorted((p["a"], p["b"]))): p for p in face_pairs.get("pairs", [])
    }
    face_support = {
        int(k): len({int(n.split("/")[0]) for n in ns})
        for (k, ns) in face_pairs.get("groups", {}).items()
    }
    large_face_frames = defaultdict(set)
    for row in face_rows or []:
        if row.get("kind") != "video" or row.get("context"):
            continue
        box = row["box"]
        if min(box[2] - box[0], box[3] - box[1]) >= COLOR_CONFIG["large_face_min_side"]:
            large_face_frames[int(row["tracklet"])].add(int(row["frame"]))
    color_pairs = {
        tuple(sorted((p["a"], p["b"]))): p
        for p in (color_evidence or {}).get("pairs", [])
    }
    color_frames = defaultdict(set)
    for row in (color_evidence or {}).get("samples", []):
        if row.get("local_patch_count", 0):
            color_frames[int(row["entity"])].add(int(row["frame"]))

    def color_support(a, b):
        pair = color_pairs.get(tuple(sorted((a, b))), {})
        evidence = dict(
            score=pair.get("local_patch_similarity"),
            margins=[],
            actual_frames=[len(color_frames[a]), len(color_frames[b])],
        )
        score = evidence["score"]
        if (
            score is None
            or score < COLOR_CONFIG["color_positive"]
            or min(evidence["actual_frames"]) < COLOR_CONFIG["color_min_frames"]
        ):
            evidence["passed"] = False
            return evidence
        for e, other in [(a, b), (b, a)]:
            rivals = []
            for key, candidate in color_pairs.items():
                if e not in key:
                    continue
                r = key[1] if key[0] == e else key[0]
                if r == other or r not in info or info[e]["frames"] & info[r]["frames"]:
                    continue
                value = candidate.get("local_patch_similarity")
                if value is not None:
                    rivals.append(value)
            evidence["margins"].append(score - max(rivals) if rivals else None)
        evidence["passed"] = all(
            (
                m is None or m >= COLOR_CONFIG["color_unique_margin"]
                for m in evidence["margins"]
            )
        )
        return evidence

    (hard, soft) = (defaultdict(list), defaultdict(list))
    for v in detail.get("vetoes", []):
        (a, b) = (node_owner[v["a"]], node_owner[v["b"]])
        if a == b:
            continue
        key = tuple(sorted((a, b)))
        (hard if v["reason"] == "independent_or_unresolved_cooccurrence" else soft)[
            key
        ].append(v)
    reliable_negative = defaultdict(list)
    for a, b in itertools.combinations(sorted(info), 2):
        for x, y in itertools.product(face_tracks[a], face_tracks[b]):
            if (
                x == y
                or min(len(large_face_frames[x]), len(large_face_frames[y]))
                < COLOR_CONFIG["large_face_min_frames"]
            ):
                continue
            fp = pair_face.get(tuple(sorted((x, y))))
            if fp is None:
                continue
            (f, h) = (fp.get("video_face_cos"), fp.get("head"))
            if f is not None and f < 0.3 and (h is not None) and (h < 0.65):
                reliable_negative[a, b].append(
                    dict(
                        tracklets=[x, y],
                        face=f,
                        head=h,
                        large_face_frames=[
                            len(large_face_frames[x]),
                            len(large_face_frames[y]),
                        ],
                    )
                )

    def endpoint_vectors(eid, early):
        ids = [i for i in info[eid]["ids"] if i in vector]
        unique = {}
        for i in ids:
            unique.setdefault(obs[i]["frame"], i)
        ids = [unique[f] for f in sorted(unique)]
        return (
            ids[-CONFIG["window_frames"] :] if early else ids[: CONFIG["window_frames"]]
        )

    decisions = []
    for a, b in itertools.combinations(sorted(info), 2):
        (ia, ib) = (info[a], info[b])
        if ia["end"] < ib["start"]:
            (earlier, later) = (a, b)
        elif ib["end"] < ia["start"]:
            (earlier, later) = (b, a)
        else:
            continue
        gap = info[later]["start"] - info[earlier]["end"]
        if gap > CONFIG["cross_shot_gap"]:
            continue
        crossing = [c for c in cuts if info[earlier]["end"] <= c < info[later]["start"]]
        if len(crossing) > 1 or (not crossing and gap > CONFIG["short_gap"]):
            continue
        key = (a, b)
        trial = dict(
            a=a,
            b=b,
            earlier=earlier,
            later=later,
            gap=gap,
            cut_boundaries=crossing,
            shared_source_physical_ids=sorted(ia["pids"] & ib["pids"]),
            original_hard_veto_count=len(hard[key]),
            original_soft_appearance_veto_count=len(soft[key]),
            rejections=[],
            accepted=False,
        )
        if hard[key]:
            trial["rejections"].append("original_cooccurrence_veto")
        (before, after) = (info[earlier]["ids"], info[later]["ids"])
        (p, q) = (before[-1], after[0])
        boundary_iou = fragment_repair_iou(obs[p]["source_box"], obs[q]["source_box"])
        trial.update(endpoint_observations=[p, q], endpoint_iou=boundary_iou)
        if not crossing:
            trial["route"] = "short_gap_geometry"
            if soft[key]:
                trial["rejections"].append("original_appearance_conflict")
            (kp, kq) = (
                np.asarray(detection.get(p, {}).get("keypoints", [])),
                np.asarray(detection.get(q, {}).get("keypoints", [])),
            )
            (common, jd) = ([], None)
            if kp.shape == (17, 3) and kq.shape == (17, 3):
                common = np.where(
                    (kp[:, 2] >= CONFIG["pose_conf"])
                    & (kq[:, 2] >= CONFIG["pose_conf"])
                )[0].tolist()
                height = max(
                    1.0,
                    min(
                        obs[p]["source_box"][3] - obs[p]["source_box"][1],
                        obs[q]["source_box"][3] - obs[q]["source_box"][1],
                    ),
                )
                if common:
                    jd = float(
                        np.median(
                            np.linalg.norm(kp[common, :2] - kq[common, :2], axis=1)
                        )
                        / height
                    )
            near_a = [i for i in before if obs[i]["frame"] >= info[earlier]["end"] - 3]
            near_b = [i for i in after if obs[i]["frame"] <= info[later]["start"] + 3]
            wi = (
                float(
                    np.median(
                        [
                            fragment_repair_iou(
                                obs[i]["source_box"], obs[j]["source_box"]
                            )
                            for (i, j) in itertools.product(near_a, near_b)
                        ]
                    )
                )
                if near_a and near_b
                else 0.0
            )
            support_counts = [
                len({obs[i]["frame"] for i in z}) for z in [near_a, near_b]
            ]
            trial.update(
                common_joints=common,
                joint_distance=jd,
                endpoint_window_iou=wi,
                actual_geometry_frames=support_counts,
            )
            internal = []
            for ids in [near_a, near_b]:
                unique = {obs[i]["frame"]: i for i in ids}
                ordered = [unique[f] for f in sorted(unique)]
                internal.append(
                    min(
                        [
                            fragment_repair_iou(
                                obs[i]["source_box"], obs[j]["source_box"]
                            )
                            for (i, j) in zip(ordered, ordered[1:])
                        ]
                        or [0.0]
                    )
                )
            trial["internal_window_min_iou"] = internal
            window_ok = (
                wi >= CONFIG["window_iou"]
                if variant == "default"
                else min(internal) >= COLOR_CONFIG["internal_window_iou"]
            )
            if boundary_iou < CONFIG["endpoint_iou"] or not window_ok:
                trial["rejections"].append("weak_bbox_continuity")
            if (
                len(common) < CONFIG["minimum_common_joints"]
                or not {5, 6, 11, 12} & set(common)
                or jd is None
                or (jd > CONFIG["pose_distance"])
            ):
                trial["rejections"].append("weak_observed_skeleton_continuity")
            if min(support_counts) < CONFIG["min_frames"]:
                trial["rejections"].append("insufficient_real_geometry_frames")
            trial["score"] = boundary_iou
        else:
            trial["route"] = "cross_shot_body_face"
            (va, vb) = (endpoint_vectors(earlier, True), endpoint_vectors(later, False))
            score = None
            if min(len(va), len(vb)) >= CONFIG["min_frames"]:
                similarity = np.einsum(
                    "ik,jk->ij",
                    np.stack([vector[i] for i in va]),
                    np.stack([vector[i] for i in vb]),
                    optimize=False,
                )
                score = float(np.median(similarity))
            (face_evidence, reliable_conflicts) = ([], [])
            for x, y in itertools.product(face_tracks[a], face_tracks[b]):
                if (
                    x == y
                    or min(face_support.get(x, 0), face_support.get(y, 0))
                    < CONFIG["min_frames"]
                ):
                    continue
                fp = pair_face.get(tuple(sorted((x, y))))
                if fp is None or fp.get("cooccur", 0) > 0:
                    continue
                (f, h) = (fp.get("video_face_cos"), fp.get("head"))
                if (
                    f is not None
                    and f < 0.3
                    and (h is not None)
                    and (h < 0.65)
                    and (
                        min(len(large_face_frames[x]), len(large_face_frames[y]))
                        >= COLOR_CONFIG["large_face_min_frames"]
                    )
                ):
                    reliable_conflicts.append(
                        dict(
                            tracklets=[x, y],
                            face=f,
                            head=h,
                            large_face_frames=[
                                len(large_face_frames[x]),
                                len(large_face_frames[y]),
                            ],
                        )
                    )
                if f is not None and (
                    f >= CONFIG["face_positive"]
                    or (
                        f >= CONFIG["face_with_head"]
                        and h is not None
                        and (h >= CONFIG["head_positive"])
                    )
                ):
                    face_evidence.append(
                        dict(
                            tracklets=[x, y],
                            face=f,
                            head=h,
                            actual_face_frames=[face_support[x], face_support[y]],
                        )
                    )
            trial.update(
                body_score=score,
                body_observations=[va, vb],
                actual_body_frames=[len(va), len(vb)],
                face_evidence=face_evidence,
                large_face_conflicts=reliable_conflicts,
            )
            color = color_support(a, b)
            trial["color_support"] = color
            if color_variant and reliable_conflicts:
                trial["rejections"].append("repeated_large_face_appearance_conflict")
            standard = (
                score is not None
                and score >= CONFIG["body_positive"]
                and bool(face_evidence)
            )
            colored_face = (
                color_variant
                and score is not None
                and (score >= COLOR_CONFIG["color_body_positive"])
                and bool(face_evidence)
                and color["passed"]
            )
            source_chain = (
                gap == 1
                and obs[p]["source_physical_id"] == obs[q]["source_physical_id"]
            )
            (before3, after3) = (before[-3:], after[:3])
            prior_ids = [canonical_pid.get(i) for i in before3 + after3]
            consecutive = len(before3) == len(after3) == 3 and all(
                (
                    obs[v]["frame"] == obs[u]["frame"] + 1
                    for ids in [before3, after3]
                    for (u, v) in zip(ids, ids[1:])
                )
            )
            inherited_chain = (
                variant == "inherited"
                and gap == 1
                and consecutive
                and (None not in prior_ids)
                and (len(set(prior_ids)) == 1)
            )
            colored_body = (
                color_variant
                and (source_chain or inherited_chain)
                and (score is not None)
                and (score >= CONFIG["body_positive"])
                and color["passed"]
                and (color["score"] >= COLOR_CONFIG["body_only_color_positive"])
                and (not reliable_conflicts)
            )
            trial["positive_routes"] = dict(
                standard_body_face=standard,
                color_body_face=colored_face,
                color_body_source_chain=colored_body and source_chain,
                color_body_inherited_track_prior=colored_body and inherited_chain,
            )
            trial["track_prior"] = dict(
                raw_source_physical_chain=source_chain,
                inherited_canonical_chain=inherited_chain,
                canonical_endpoint_pids=prior_ids,
                independent_raw_tracking_evidence=source_chain,
            )
            if not (standard or colored_face or colored_body):
                trial["rejections"].append("no_joint_cross_shot_evidence")
            if colored_body and (not (standard or colored_face)):
                trial["route"] = (
                    "cross_shot_body_color_source_chain"
                    if source_chain
                    else "cross_shot_body_color_inherited_track_prior"
                )
            trial["score"] = score if score is not None else -1.0
        decisions.append(trial)
    eligible = [d for d in decisions if not d["rejections"]]
    for d in eligible:
        rivals = [
            [z["score"] for z in eligible if z is not d and e in [z["a"], z["b"]]]
            for e in [d["a"], d["b"]]
        ]
        margins = [d["score"] - max(r) if r else None for r in rivals]
        d["unique_margins"] = margins
        if any((m is not None and m < CONFIG["unique_margin"] for m in margins)):
            d["rejections"].append("ambiguous_successor_or_predecessor")
    merges = []
    for d in sorted(decisions, key=lambda z: -z["score"]):
        if d["rejections"]:
            continue
        ga = next((e for (e, g) in groups.items() if d["a"] in g))
        gb = next((e for (e, g) in groups.items() if d["b"] in g))
        if ga == gb:
            continue
        cross = list(itertools.product(groups[ga], groups[gb]))
        if any(
            (
                hard[tuple(sorted((a, b)))] or info[a]["frames"] & info[b]["frames"]
                for (a, b) in cross
            )
        ):
            d["rejections"].append("whole_group_cooccurrence_veto")
            continue
        if color_variant and any(
            (reliable_negative[tuple(sorted((a, b)))] for (a, b) in cross)
        ):
            d["rejections"].append("whole_group_large_face_conflict")
            continue
        d["accepted"] = True
        merges.append(
            dict(
                source_entities=sorted(groups[ga] | groups[gb]),
                candidate=[d["a"], d["b"]],
                route=d["route"],
            )
        )
        groups[ga] |= groups.pop(gb)
    remap = {old: min(group) for group in groups.values() for old in group}
    output = copy.deepcopy(base_result)
    output["entities"] = []
    for group in sorted(groups.values(), key=min):
        members = [entities[e] for e in sorted(group)]
        entity = copy.deepcopy(members[0])
        entity["id"] = min(group)
        for field in ["observations", "secondary_observations", "source_entity_ids"]:
            entity[field] = sorted({v for e in members for v in e.get(field, [])})
        entity["counted"] = any((e.get("counted", True) for e in members))
        output["entities"].append(entity)
    for field in ["body_observation_to_entity", "secondary_observation_to_entity"]:
        output[field] = {
            i: remap[int(e)] for (i, e) in base_result.get(field, {}).items()
        }
    output["entity_map"] = {
        str(i): remap[int(e)]
        for (i, e) in base_result.get(
            "entity_map", {str(e): e for e in entities}
        ).items()
    }
    output.update(
        version="fragment_candidate_" + variant,
        count=sum((e["counted"] for e in output["entities"])),
        N_main=sum((e["counted"] for e in output["entities"])),
        N_all=len(output["entities"]),
        fragment_entity_map={str(k): v for (k, v) in remap.items()},
        fragment_decisions=decisions,
        fragment_merges=merges,
        fragment_config=dict(
            CONFIG,
            **COLOR_CONFIG,
            variant=variant,
            cuts_semantics="last_old_shot_frame_or_raw_TransNet_peak",
            missing_color_does_not_pass=True,
        ),
        formal_replaced=False,
    )
    assert set(output["body_observation_to_entity"]) == set(
        base_result["body_observation_to_entity"]
    )
    assert Counter(
        (i for e in output["entities"] for i in e["observations"])
    ) == Counter((i for e in base_result["entities"] for i in e["observations"]))
    return output


def support(mask, points):
    if points is None or not len(points):
        return 0.0
    indices = np.asarray(points).round().astype(int)
    indices[:, 0] = indices[:, 0].clip(0, mask.shape[1] - 1)
    indices[:, 1] = indices[:, 1].clip(0, mask.shape[0] - 1)
    return float(mask[indices[:, 1], indices[:, 0]].mean())


def pairs(observations, ledger, region_reader):
    rows_by_id = {r["id"]: r for r in ledger["observations"]}
    result = []
    for a, b in itertools.combinations(observations["persons"], 2):
        common = sorted(set(a["frames"]) & set(b["frames"]), key=int)
        rows = []
        for fs in common:
            f = int(fs)
            aa = rows_by_id.get(a.get("observation_ids", {}).get(fs))
            bb = rows_by_id.get(b.get("observation_ids", {}).get(fs))
            if aa is None or bb is None:
                continue
            (ap, bp) = (np.asarray(aa["raw_pose"]), np.asarray(bb["raw_pose"]))
            valid = (ap[:, 2] >= 0.3) & (bp[:, 2] >= 0.3)
            (ah, bh) = (ap[:3], bp[:3])
            hv = (ah[:, 2] >= 0.5) & (bh[:, 2] >= 0.5)
            (boxa, boxb) = (np.asarray(a["frames"][fs]), np.asarray(b["frames"][fs]))
            scale = max(1, min(boxa[3] - boxa[1], boxb[3] - boxb[1]))
            distance = np.linalg.norm(ap[valid, :2] - bp[valid, :2], axis=1) / scale
            head = (
                float(
                    np.median(np.linalg.norm(ah[hv, :2] - bh[hv, :2], axis=1)) / scale
                )
                if hv.sum() >= 2
                else None
            )
            (ar, br) = (
                region_reader.get(a["person_id"], f),
                region_reader.get(b["person_id"], f),
            )
            mi = contain = None
            if ar is not None and br is not None:
                (am, ab) = ar
                (bm, bbx) = br
                (ax, ay, ax1, ay1) = map(int, ab)
                (bx, by, bx1, by1) = map(int, bbx)
                (l, t, r, d) = (max(ax, bx), max(ay, by), min(ax1, bx1), min(ay1, by1))
                inter = (
                    int(
                        (
                            am[t - ay : d - ay, l - ax : r - ax]
                            & bm[t - by : d - by, l - bx : r - bx]
                        ).sum()
                    )
                    if l < r and t < d
                    else 0
                )
                mi = inter / max(1, int(am.sum() + bm.sum()) - inter)
                contain = inter / max(1, min(int(am.sum()), int(bm.sum())))
            rows.append(
                dict(
                    frame=f,
                    pose_n=int(valid.sum()),
                    pose_median=float(np.median(distance)) if len(distance) else None,
                    head_distance=head,
                    mask_iou=mi,
                    mask_containment=contain,
                )
            )
        for row in rows:
            f = str(row["frame"])
            ap = np.asarray(rows_by_id[a["observation_ids"][f]]["raw_pose"])
            bp = np.asarray(rows_by_id[b["observation_ids"][f]]["raw_pose"])
            valid = (ap[:, 2] >= 0.3) & (bp[:, 2] >= 0.3)
            scale = max(
                1,
                min(
                    a["frames"][f][3] - a["frames"][f][1],
                    b["frames"][f][3] - b["frames"][f][1],
                ),
            )
            dd = np.linalg.norm(ap[:, :2] - bp[:, :2], axis=1) / scale
            row["matched_head_anchors"] = int(
                sum((valid[i] and dd[i] <= 0.035 for i in range(5)))
            )
            row["matched_torso_anchors"] = int(
                sum((valid[i] and dd[i] <= 0.035 for i in [5, 6, 11, 12]))
            )
            row["matched_other_anchors"] = int(
                sum(
                    (valid[i] and dd[i] <= 0.035 for i in [7, 8, 9, 10, 13, 14, 15, 16])
                )
            )
        if rows:
            result.append(
                dict(
                    a=a["person_id"],
                    b=b["person_id"],
                    lengths=[len(a["frames"]), len(b["frames"])],
                    common=len(common),
                    rows=rows,
                )
            )
    return result


def native_aliases(observations, ledger, pair_evidence, native):
    obs = {r["id"]: r for r in ledger["observations"]}
    persons = {p["person_id"]: p for p in observations["persons"]}
    result = []
    for pair in pair_evidence:
        if pair["common"] != min(pair["lengths"]) or min(pair["lengths"]) == max(
            pair["lengths"]
        ):
            continue
        (target, source) = sorted(
            (pair["a"], pair["b"]), key=lambda x: (-len(persons[x]["frames"]), x)
        )
        rows = []
        for row in pair["rows"]:
            frame = row["frame"]
            points = {}
            for pid, person in persons.items():
                oid = person.get("observation_ids", {}).get(str(frame))
                if oid not in obs:
                    continue
                pose = np.asarray(obs[oid]["raw_pose"])
                points[pid] = pose[pose[:, 2] >= 0.3, :2]
            matches = []
            for direction in ["forward", "backward"]:
                for mid, mask in native.load(direction, frame).items():
                    if (
                        min(len(points.get(source, [])), len(points.get(target, [])))
                        < 5
                    ):
                        continue
                    (a, b) = (
                        support(mask, points[source]),
                        support(mask, points[target]),
                    )
                    if min(a, b) < 0.75:
                        continue
                    rivals = [
                        pid
                        for (pid, p) in points.items()
                        if pid not in [source, target]
                        and len(p) >= 5
                        and (support(mask, p) >= 0.75)
                    ]
                    matches.append(
                        dict(
                            direction=direction,
                            mask_id=mid,
                            source_support=a,
                            target_support=b,
                            rivals=rivals,
                        )
                    )
            rows.append(dict(frame=frame, matches=matches))
        result.append(dict(source=source, target=target, rows=rows))
    return result


def skeleton_duplicate(pair):
    rows = pair["rows"]
    n = min(pair["lengths"])
    if pair["common"] != n or len(rows) != n:
        return False
    if any(
        (
            r["pose_median"] is not None
            and r["pose_n"] >= 5
            and (r["pose_median"] > 0.07)
            for r in rows
        )
    ):
        return False
    if any(
        (r["head_distance"] is not None and r["head_distance"] > 0.035 for r in rows)
    ):
        return False
    usable = [
        r
        for r in rows
        if r["pose_n"] >= 8
        and r["pose_median"] is not None
        and (r["head_distance"] is not None)
    ]
    return (
        len(usable) >= max(1, int(np.ceil(0.8 * n)))
        and np.median([r["pose_median"] for r in usable]) <= 0.035
        and (max((r["head_distance"] for r in usable)) <= 0.035)
    )


def duplicate(pair):
    if skeleton_duplicate(pair):
        return True
    rows = pair["rows"]
    n = min(pair["lengths"])
    native = pair.get("native_alias", [])
    if n < 3 or pair["common"] != n or len(rows) != n or (len(native) != n):
        return False
    if any(
        (
            r["pose_n"] < 5 or r["pose_median"] is None or r["pose_median"] > 0.07
            for r in rows
        )
    ):
        return False
    if any(
        (r["head_distance"] is not None and r["head_distance"] > 0.035 for r in rows)
    ):
        return False
    identities = None
    for r in native:
        now = {(m["direction"], m["mask_id"]) for m in r["matches"] if not m["rivals"]}
        identities = now if identities is None else identities & now
    return bool(identities)


def fragment_pipeline_refine(observations, pairs):
    out = copy.deepcopy(observations)
    people = {p["person_id"]: p for p in out["persons"]}
    accepted = []
    for pair in sorted(pairs, key=lambda q: (-max(q["lengths"]), q["a"], q["b"])):
        (a, b) = (pair["a"], pair["b"])
        if a not in people or b not in people or (not duplicate(pair)):
            continue
        (target, source) = sorted((a, b), key=lambda x: (-len(people[x]["frames"]), x))
        if not set(people[source]["frames"]).issubset(people[target]["frames"]):
            continue
        removed = people.pop(source)
        people[target].setdefault("duplicate_observations", []).append(removed)
        accepted.append(
            dict(
                source=source,
                target=target,
                reason=(
                    "same_frame_skeleton_duplicate"
                    if skeleton_duplicate(pair)
                    else "unique_native_mask_and_pose_duplicate"
                ),
                coobserved_frames=pair["common"],
                geometry_unchanged=True,
            )
        )
    out["persons"] = list(people.values())
    out["candidate_version"] = "track-duplicate-observation-candidate2"
    return (out, accepted)


def export_regions(observations, cores, native, shape, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    packed = []
    index = {}
    polys = {}
    stats = collections.Counter()
    core_by_id = {int(v): k for (k, v) in cores.items()}
    for frame in sorted(
        {int(f) for person in observations["persons"] for f in person["frames"]}
    ):
        masks = {(b["direction"], b["mask_id"]): a for (a, b) in native.at(frame)}
        regions = {}
        for person in observations["persons"]:
            pid = person["person_id"]
            if str(frame) not in person["frames"] or pid not in core_by_id:
                continue
            (a, b) = map(int, core_by_id[pid].split(":"))
            aa = masks.get(("forward", a))
            bb = masks.get(("backward", b))
            if aa is None or bb is None:
                stats["missing_pair"] += 1
                continue
            if (aa & bb).sum() / max(1, (aa | bb).sum()) < 0.8:
                stats["pair_disagreement"] += 1
                continue
            regions[pid] = aa & bb
        overlap = np.zeros(shape, np.uint8)
        for mask in regions.values():
            overlap += mask.astype(np.uint8)
        for pid, mask in regions.items():
            dispute = int((mask & (overlap > 1)).sum())
            mask = mask & (overlap == 1)
            (yy, xx) = np.where(mask)
            if not len(xx):
                stats["empty_after_exclusion"] += 1
                continue
            box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            row = len(packed)
            packed.append(np.packbits(mask, axis=1))
            key = f"{pid}/{frame}"
            index[key] = dict(
                row=row, box=box, disputed_pixels=dispute, source_core=core_by_id[pid]
            )
            (contours, _) = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            polys[key] = [
                cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist()
                for c in contours
                if cv2.contourArea(c) >= 4
            ]
            stats["exported"] += 1
            stats["disputed_pixels"] += dispute
        native.reader.cache.clear()
    np.savez_compressed(
        out / "regions.npz",
        packed=np.stack(packed) if packed else np.empty((0, 0, 0), np.uint8),
        shape=np.array(shape),
    )
    result = copy.deepcopy(observations)
    result["candidate_region_bundle"] = str(out / "regions.npz")
    result["candidate_region_index"] = index
    result["region_contract"] = (
        "exclusive pixels of agreeing forward/backward native masks; disputed pixels retained in diagnostics; original boxes preserved separately"
    )
    meta = dict(stats=dict(stats), index=index, contours=polys)
    save(out / "observations.json", result)
    save(out / "REGIONS.json", meta)
    return (result, meta)


def run(observations, ledger, source, native_root, checkpoint_sha256, cuts, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    native = NativeCandidates(native_root, ledger["video_sha256"], checkpoint_sha256)
    pair_rows = pairs(observations, ledger, source)
    aliases = native_aliases(observations, ledger, pair_rows, native.reader)
    lookup = {frozenset((r["source"], r["target"])): r["rows"] for r in aliases}
    for pair in pair_rows:
        pair["native_alias"] = lookup.get(frozenset((pair["a"], pair["b"])), [])
    (duplicate, links) = fragment_pipeline_refine(observations, pair_rows)
    evidence = collect(observations, ledger, native)
    (owned, routing) = ownership_refine(duplicate, evidence, pair_rows, cuts)
    (anatomical, changes) = anatomical_refine(owned, pair_rows, routing["cores"], cuts)
    (regional, metadata) = export_regions(
        owned,
        routing["cores"],
        native,
        (ledger["height"], ledger["width"]),
        out / "core_regions",
    )
    for key in ("candidate_region_bundle", "candidate_region_index", "region_contract"):
        anatomical[key] = regional[key]
    anatomical["person_count"] = len(anatomical["persons"])
    save(out / "observations.json", anatomical)
    save(out / "REGIONS.json", metadata)
    save(out / "ROUTING.json", routing)
    save(out / "PAIRS.json", pair_rows)
    save(out / "NATIVE_OWNERSHIP.json", evidence)
    save(out / "CHANGES.json", dict(duplicate_links=links, anatomical_aliases=changes))
    return (anatomical, routing, metadata)


from evaluation import save
from evaluation.detection.native import refine as ownership_refine
from evaluation.detection.native import refine_anatomical as anatomical_refine
from evaluation.detection.native import collect
from evaluation.detection.continuity import NativeCandidates
