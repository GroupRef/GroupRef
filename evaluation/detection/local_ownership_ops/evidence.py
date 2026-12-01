from collections import defaultdict
from pathlib import Path
import collections
import copy
import cv2
import itertools
import math
import numpy as np


def core(mask, box):
    (x, y, X, Y) = box
    xs = np.linspace(x + 0.35 * (X - x), x + 0.65 * (X - x), 3)
    ys = np.linspace(y + 0.35 * (Y - y), y + 0.65 * (Y - y), 3)
    xy = np.array(list(itertools.product(xs, ys))).round().astype(int)
    valid = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < mask.shape[1])
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < mask.shape[0])
    )
    return float(mask[xy[valid, 1], xy[valid, 0]].mean()) if valid.any() else 0.0


def inside(points, box):
    (x, y, X, Y) = box
    w = X - x
    h = Y - y
    return (
        (points[:, 0] >= x - 0.2 * w)
        & (points[:, 0] <= X + 0.2 * w)
        & (points[:, 1] >= y - 0.2 * h)
        & (points[:, 1] <= Y + 0.2 * h)
    )


def pack(im, mask, det):
    mask = mask.copy()
    kp = np.array(det["keypoints"])
    length = [
        np.linalg.norm(kp[s, :2] - kp[h, :2])
        for (s, h) in [(5, 11), (6, 12)]
        if min(kp[s, 2], kp[h, 2]) >= 0.3
    ]
    torso = (
        float(np.median(length)) if length else 0.45 * (det["box"][3] - det["box"][1])
    )
    pad = max(3, 0.1 * torso)
    hands = kp[[9, 10]]
    hands = hands[hands[:, 2] >= 0.5, :2]
    ex = np.zeros_like(mask, np.uint8)
    if len(hands) == 2:
        cv2.rectangle(
            ex,
            tuple(np.floor(hands.min(0) - pad).astype(int)),
            tuple(np.ceil(hands.max(0) + pad).astype(int)),
            1,
            -1,
        )
    elif len(hands) == 1:
        cv2.circle(ex, tuple(np.round(hands[0]).astype(int)), math.ceil(pad), 1, -1)
    mask &= ~ex.astype(bool)
    (ys, xs) = np.where(mask)
    assert len(xs)
    (x, y, X, Y) = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
    crop = im[y:Y, x:X].copy()
    mc = mask[y:Y, x:X]
    crop[~mc] = 124
    (h, w) = crop.shape[:2]
    scale = 448 / max(h, w)
    (nw, nh) = (round(w * scale), round(h * scale))
    (px, py) = ((448 - nw) // 2, (448 - nh) // 2)
    canvas = np.full((448, 448, 3), 124, np.uint8)
    ma = np.zeros((448, 448), np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(crop, (nw, nh))
    ma[py : py + nh, px : px + nw] = cv2.resize(
        mc.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST
    )
    valid = ma.reshape(28, 16, 28, 16).mean((1, 3)) >= 0.7
    return (
        canvas,
        valid,
        dict(
            crop_box=[x, y, X, Y],
            hands=hands.tolist(),
            hand_padding=pad,
            pixels=int(mask.sum()),
        ),
    )


QUALITY = dict(
    min_model_mask_score=0.25,
    min_body_support=0.8,
    min_owned_face_core_support=0.7,
    max_foreign_face_core_capture=0.05,
    max_foreign_positive_point_capture=0.0,
    max_competing_mask_intersection_over_smaller=0.1,
)


def core_coverage(mask, box):
    (x, y, u, v) = box
    (xa, ya) = (int(np.ceil(x + (u - x) * 0.35)), int(np.ceil(y + (v - y) * 0.35)))
    (xb, yb) = (int(np.floor(x + (u - x) * 0.65)), int(np.floor(y + (v - y) * 0.65)))
    roi = mask[
        max(0, ya) : min(mask.shape[0], yb + 1), max(0, xa) : min(mask.shape[1], xb + 1)
    ]
    return float(roi.mean()) if roi.size else None


def supports(mask, points, radius=2):
    vals = []
    for x, y in points:
        (x, y) = (round(x), round(y))
        roi = mask[
            max(0, y - radius) : min(mask.shape[0], y + radius + 1),
            max(0, x - radius) : min(mask.shape[1], x + radius + 1),
        ]
        vals.append(bool(roi.any()))
    return float(np.mean(vals)) if vals else None


from evaluation.ops import covers_point as captured


from evaluation.ops import points_in_box


def face_evidence_inside(points, box, pad=0.2):
    return points_in_box(points, box, pad)


def norm(v):
    return v / max(np.linalg.norm(v), 1e-09)


def analyze(base, graph, detail, regions, raw_ledger, face_root):
    cache = Path(face_root)
    g = graph
    ledger = raw_ledger
    reg = regions
    fa = read(cache / "face_assignments.json")
    meta = read(cache / "meta.json")
    qp = {
        int(x["q_index"]): int(x["tids"][0])
        for x in meta["slot_rows"]
        if x["q_index"] is not None
    }
    logs = {
        (int(pid), int(r["frame"])): r
        for (pid, rows) in fa["faces"].items()
        for r in rows
    }
    emb = {}
    logmap = {}
    primary_detections = {
        r["body_observation_index"]: r["detection"]
        for r in ledger["observation_ledger"]
        if r["role"] == "primary"
    }
    with np.load(cache / "identity.npz") as z:
        for v in z["frames"]:
            log = logs[qp[int(v[0])], int(v[1])]
            key = (int(v[1]), tuple(log["face_box"]))
            emb[key] = norm(v[5:])
            logmap[key] = log
    byframe = collections.defaultdict(list)
    for a in g["body_anchors"]:
        i = a["index"]
        byframe[a["frame"]].append(
            dict(
                observation_id=i,
                entity=base["body_observation_to_entity"][str(i)],
                detection=primary_detections[i],
            )
        )
    for r in ledger["observation_ledger"]:
        if r["role"] == "primary":
            continue
        oid = f"S:{r['frame']}:{r['source_index']}"
        byframe[r["frame"]].append(
            dict(
                observation_id=oid,
                entity=base.get("secondary_observation_to_entity", {}).get(oid),
                detection=r["detection"],
            )
        )
    cap = cv2.VideoCapture(reg["video"])
    images = {}
    rows = []
    per = collections.defaultdict(list)
    for n in detail["face_nodes"].values():
        es = base["face_node_to_entities"].get(n["node"], [])
        f = n["frame"]
        key = (f, tuple(n["face_box"]))
        if len(es) != 1 or key not in emb:
            continue
        e = es[0]
        box = n["face_box"]
        log = logmap[key]
        matches = []
        for d in byframe[f]:
            kp = np.array(d["detection"]["keypoints"])[:3]
            pts = kp[kp[:, 2] >= 0.3, :2]
            if len(pts) >= 2 and face_evidence_inside(pts, box).sum() >= 2:
                matches.append(d)
        matchedowners = {d["entity"] for d in matches}
        pure = bool(matches) and matchedowners == {e}
        if f not in images:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            (ok, im) = cap.read()
            assert ok
            images[f] = im
        im = images[f]
        (x, y, X, Y) = np.round(box).astype(int)
        crop = im[max(0, y) : min(im.shape[0], Y), max(0, x) : min(im.shape[1], X)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        clear = (
            log["det"] >= 0.5
            and min(X - x, Y - y) >= 12
            and (lap >= 75)
            and (contrast >= 8)
        )
        r = dict(
            node=n["node"],
            entity=e,
            tracklet=n["tracklet"],
            frame=f,
            box=box,
            det=log["det"],
            laplacian=lap,
            contrast=contrast,
            face_body_consistent=pure,
            compatible_observations=[d["observation_id"] for d in matches],
            clear=clear,
            vector=emb[key],
        )
        rows.append(r)
        if pure and clear:
            per[e].append(r)
    cap.release()
    prototypes = {}
    proto_meta = []
    for e in [q["id"] for q in base["entities"]]:
        seq = sorted(per[e], key=lambda r: r["frame"])
        pp = []
        for i in range(len(seq) - 2):
            w = seq[i : i + 3]
            if (
                w[-1]["frame"] - w[0]["frame"] != 2
                or len({r["tracklet"] for r in w}) != 1
            ):
                continue
            sims = [
                float(x["vector"] @ y["vector"])
                for (x, y) in itertools.combinations(w, 2)
            ]
            if min(sims) < 0.8:
                continue
            pp.append(
                dict(
                    entity=e,
                    frames=[r["frame"] for r in w],
                    nodes=[r["node"] for r in w],
                    minimum_within_cos=min(sims),
                    vector=norm(np.mean([r["vector"] for r in w], 0)),
                )
            )
        prototypes[e] = pp
    for row in rows:
        row.pop("vector")
    for group in prototypes.values():
        for prototype in group:
            prototype.pop("vector")
            proto_meta.append(prototype)
    return dict(
        face_rows=rows,
        prototypes=proto_meta,
        reference_used=False,
        target_used=False,
        applied_assignments=[],
    )


def select(face_quality, ledger, raw_faces):
    observations = {o["id"]: o for o in ledger["observations"]}
    regions = Regions(ledger["source_root"])
    faces = {r["frame"]: r["face_boxes"] for r in raw_faces["assignments"]}
    by = {}
    for face in face_quality["face_rows"]:
        if not (face["clear"] and face["face_body_consistent"]):
            continue
        choices = [
            str(i)
            for i in face["compatible_observations"]
            if isinstance(i, int)
            and str(i) in observations
            and (observations[str(i)]["current_assignment"]["entity"] == face["entity"])
            and (observations[str(i)]["visible_region"] is not None)
        ]
        if len(choices) != 1:
            continue
        oid = choices[0]
        (mask, (x, y, X, Y)) = regions.load(observations[oid])
        full = np.zeros((ledger["height"], ledger["width"]), bool)
        full[y:Y, x:X] = mask
        if core(full, face["box"]) < 0.5:
            continue
        if any(
            (
                max((abs(x - y) for (x, y) in zip(box, face["box"]))) > 0.1
                and core(full, box) >= 0.5
                for box in faces[face["frame"]]
            )
        ):
            continue
        by.setdefault(face["entity"], {})[face["frame"]] = dict(
            role="prototype",
            observation_id=int(oid),
            frame=face["frame"],
            entity=face["entity"],
            face_box=face["box"],
        )
    selected = []
    for entity, frames in by.items():
        rows = [frames[f] for f in sorted(frames)]
        selected.extend(
            (rows[i] for i in sorted({round(t * (len(rows) - 1)) for t in [0, 0.5, 1]}))
        )
    return dict(
        model=ledger["model"],
        sample_id=ledger["sample_id"],
        video_sha256=ledger["video_sha256"],
        features=selected,
        selection_policy="pure face/body-consistent observations, temporal quantiles 0,.5,1, all entities",
        labels_used=False,
        target_count_used=False,
        reference_used=False,
    )


POLICY = dict(
    shoulder_conf=0.5,
    body_conf=0.5,
    min_body_joints=4,
    head_conf=0.5,
    max_face_neck_distance_body_height=0.4,
    fallback_face_neck_distance_face_height=0.75,
    competitor_margin_face_height=0.5,
    positive_body_conf=0.7,
    foreign_face_core_range=[0.35, 0.65],
    foreign_face_core_grid=3,
    min_face_short_side=12.0,
    negative_prompt_scope="foreign_face_core_points_inside_real_body_or_owned_face_union",
)


def compete_faces(faces, bodies):
    out = []
    for face in faces:
        bb = np.array(face["box"], float)
        center = (bb[:2] + bb[2:]) / 2
        fh = bb[3] - bb[1]
        if min(bb[2:] - bb[:2]) < POLICY["min_face_short_side"]:
            continue
        contenders = []
        for body in bodies:
            k = np.asarray(body["detection"]["keypoints"])
            box = body["detection"]["box"]
            h = box[3] - box[1]
            if (
                k.shape != (17, 3)
                or min(k[5, 2], k[6, 2]) < POLICY["shoulder_conf"]
                or sum(k[5:, 2] >= POLICY["body_conf"]) < POLICY["min_body_joints"]
            ):
                continue
            neck = (k[5, :2] + k[6, :2]) / 2
            dist = float(np.linalg.norm(center - neck))
            heads = [
                j
                for j in range(5)
                if k[j, 2] >= POLICY["head_conf"]
                and bb[0] <= k[j, 0] <= bb[2]
                and (bb[1] <= k[j, 1] <= bb[3])
            ]
            contenders.append(
                dict(
                    observation_id=body["observation_id"],
                    neck=neck.tolist(),
                    distance_pixels=dist,
                    distance_body_height=dist / max(h, 1),
                    distance_face_height=dist / max(fh, 1),
                    head_joints_in_face=heads,
                    anatomically_eligible=dist / max(h, 1)
                    <= POLICY["max_face_neck_distance_body_height"],
                )
            )
        eligible = [c for c in contenders if c["anatomically_eligible"]]
        strong = [
            c
            for c in eligible
            if len(c["head_joints_in_face"]) >= 2 or 0 in c["head_joints_in_face"]
        ]
        selected = None
        reason = "ambiguous"
        margin = None
        if len(strong) == 1:
            selected = strong[0]
            reason = "unique_anatomically_consistent_pose_head"
        elif len(strong) > 1:
            ordered = sorted(strong, key=lambda c: c["distance_face_height"])
            margin = (
                ordered[1]["distance_face_height"] - ordered[0]["distance_face_height"]
            )
            if margin >= POLICY["competitor_margin_face_height"]:
                selected = ordered[0]
                reason = "pose_head_neck_competition"
        elif eligible:
            ordered = sorted(eligible, key=lambda c: c["distance_face_height"])
            margin = (
                ordered[1]["distance_face_height"] - ordered[0]["distance_face_height"]
                if len(ordered) > 1
                else None
            )
            if ordered[0]["distance_face_height"] <= POLICY[
                "fallback_face_neck_distance_face_height"
            ] and (margin is None or margin >= POLICY["competitor_margin_face_height"]):
                selected = ordered[0]
                reason = "independent_body_neck_competition"
        out.append(
            dict(
                **face,
                owner_observation=selected["observation_id"] if selected else None,
                route=reason,
                margin=margin,
                contenders=contenders,
            )
        )
    return out


def corepoints(box):
    (x, y, u, v) = box
    return [
        [x + (u - x) * a, y + (v - y) * b]
        for a in np.linspace(0.35, 0.65, 3)
        for b in np.linspace(0.35, 0.65, 3)
    ]


def make_tasks(base, regions, ledger, rawfaces):
    obs = {o["observation_id"]: o for o in regions["observations"]}
    bodies = []
    for r in ledger["observation_ledger"]:
        if r["role"] not in ["primary", "unconfirmed_secondary"]:
            continue
        oid = (
            r["body_observation_index"]
            if r["role"] == "primary"
            else f"S:{r['frame']}:{r['source_index']}"
        )
        if oid not in obs:
            continue
        bodies.append(dict(observation_id=oid, **r))
    byframe = defaultdict(list)
    for r in bodies:
        byframe[r["frame"]].append(r)
    frames = set()
    primary = set()
    for t in base.get("ownership_repair", {}).get("transfers", []):
        frames.update(t["frames"])
        frames.add(min(t["frames"]) - 1)
        primary.update(t["observations"])
        primary.update(
            (
                i
                for e in base["entities"]
                if e["id"] == t["donor"]
                for i in e["observations"]
                if obs[i]["frame"] == min(t["frames"]) - 1
            )
        )
    targets = sorted(
        [
            i
            for i in base.get("secondary_unresolved", [])
            if i in obs and obs[i]["frame"] in frames
        ]
        + list(primary),
        key=lambda i: (obs[i]["frame"], str(i)),
    )
    facedict = {
        r["frame"]: [
            dict(
                face_index=j,
                frame=r["frame"],
                box=bb,
                raw_source="face_assignments.assignments.face_boxes",
            )
            for (j, bb) in enumerate(r["face_boxes"])
        ]
        for r in rawfaces["assignments"]
    }
    competitions = {f: compete_faces(facedict.get(f, []), byframe[f]) for f in frames}
    tasks = []
    for oid in targets:
        ob = obs[oid]
        f = ob["frame"]
        r = next((r for r in byframe[f] if r["observation_id"] == oid))
        kp = np.asarray(r["detection"]["keypoints"])
        box = list(ob["source_box"])
        bodypts = [
            k[:2].tolist()
            for (j, k) in enumerate(kp)
            if j >= 5 and k[2] >= POLICY["positive_body_conf"]
        ]
        owned = [x for x in competitions[f] if x["owner_observation"] == oid]
        foreign = [
            x
            for x in competitions[f]
            if x["owner_observation"] is not None and x["owner_observation"] != oid
        ]
        ownpts = [p for ff in owned for p in corepoints(ff["box"])]
        neg = []
        union = list(box)
        for ff in owned:
            bb = ff["box"]
            union = [
                min(union[0], bb[0]),
                min(union[1], bb[1]),
                max(union[2], bb[2]),
                max(union[3], bb[3]),
            ]
        neg = [
            p
            for ff in foreign
            for p in corepoints(ff["box"])
            if union[0] <= p[0] <= union[2] and union[1] <= p[1] <= union[3]
        ]
        tasks.append(
            dict(
                observation_id=oid,
                frame=f,
                hypothesis="body_with_competed_face",
                source_box=box,
                prompt_box=union,
                body_points=bodypts,
                own_face_points=ownpts,
                negative_points=neg,
                owned_faces=owned,
                foreign_faces=foreign,
                source_role=ob["role"],
                input_ids=[oid],
                positive_points=bodypts + ownpts,
            )
        )
    return dict(
        frames=sorted(frames),
        target_observations=targets,
        face_competition=competitions,
        tasks=tasks,
    )


def prepare(plan, source_ledger):
    ledger = copy.deepcopy(source_ledger)
    observations = {o["id"]: o for o in ledger["observations"]}
    poses = {}
    for task in plan["tasks"]:
        oid = str(task["observation_id"])
        keypoints = np.asarray(observations[oid]["pose"])
        conflicts = []
        for face in task["foreign_faces"]:
            (x, y, X, Y) = face["box"]
            joints = [
                j
                for j in range(5)
                if keypoints[j, 2] >= 0.5
                and x <= keypoints[j, 0] <= X
                and (y <= keypoints[j, 1] <= Y)
            ]
            if len(joints) >= 2:
                conflicts.append(
                    dict(
                        foreign_face_index=face["face_index"],
                        foreign_body_observation=face["owner_observation"],
                        supported_conflicting_joints=joints,
                    )
                )
        if conflicts:
            effective = keypoints.copy()
            effective[:5, 2] = 0
            poses[oid] = dict(
                observation_id=task["observation_id"],
                invalid_joint_indices=list(range(5)),
                original_keypoints=keypoints.tolist(),
                effective_keypoints=effective.tolist(),
                reason="head_component_supported_by_face_geometrically_owned_by_an_independent_body",
                evidence=conflicts,
                raw_pose_preserved=True,
            )
            observations[oid]["pose"] = effective.tolist()
    for task in plan["tasks"]:
        for face in task["owned_faces"]:
            candidates = [
                f
                for f in ledger["faces"].values()
                if f["frame"] == task["frame"]
                and max((abs(x - y) for (x, y) in zip(f["face_box"], face["box"])))
                < 0.1
            ]
            if len(candidates) == 1:
                candidates[0]["geometric_body_candidate"] = str(task["observation_id"])
    ledger["hypothesis_context"] = dict(
        pose_hypotheses=list(poses),
        face_body_candidates_only=True,
        not_final_ownership=True,
    )
    return (ledger, poses)


from evaluation.detection.crossshot import compare
from evaluation.detection.crossshot import crossshot_POLICY as C1_POLICY
from evaluation import read
from evaluation.detection.observations import Regions
