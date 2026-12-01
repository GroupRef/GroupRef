from collections import Counter
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import argparse
import collections
import copy
import hashlib
import itertools
import json
import math
import numpy as np
import sys
import time
import traceback

POLICY = dict(
    max_gap_seconds=0.25,
    max_gap_frames_floor=3,
    window_frames=8,
    real_frames=3,
    pose_conf=0.3,
    source_pid_window=3,
    projected_pose_distance=0.2,
    shape_change=0.25,
    occlusion_fraction=0.75,
    occluder_height_ratio=1.25,
    target_occlusion_fraction=0.5,
    masked_body_occluded=0.55,
    torso_color=0.7,
    local_color=0.55,
    nested_face=0.75,
    nested_head=0.75,
    nested_context_body=0.7,
    nested_masked_body=0.6,
    face_min_side=12,
    positive_face_frames=3,
    identity_margin=0.15,
    candidate_margin=0.08,
    negative_face=0.3,
    negative_head=0.65,
    negative_face_min_side=64,
    negative_face_frames=3,
)
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _cos(a, b):
    return float(a @ b / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def _intersection_fraction(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def refine(graph, regions, vectors, rows, base, evidence, color, *, fps):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Actual fps required")
    rows = rows["rows"] if isinstance(rows, dict) else rows
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid cached vectors")
    vd = {r["observation_id"]: vectors[r["feature_index"]] for r in rows}
    obs = {o["observation_id"]: o for o in regions["observations"]}
    anchors = {a["index"]: a for a in graph["body_anchors"]}
    entities = {int(e["id"]): e for e in base["entities"]}
    owners = {i: eid for (eid, e) in entities.items() for i in e["observations"]}
    info = {}
    for eid, e in entities.items():
        unique = {}
        for i in sorted(e["observations"]):
            unique.setdefault(obs[i]["frame"], i)
        ids = [unique[f] for f in sorted(unique)]
        if ids:
            info[eid] = dict(
                ids=ids, frames=set(unique), start=min(unique), end=max(unique)
            )
    det = {
        o["body_observation_index"]: o["detection"]
        for o in evidence["ledger"].get("observation_ledger", [])
        if o["role"] == "primary"
    }
    detail = evidence["graph_details"]
    nodes = detail.get("nodes", [])
    (node_owner, tracks) = ({}, defaultdict(set))
    for node in nodes:
        own = {owners[i] for i in node["observations"] if i in owners}
        if len(own) != 1:
            raise ValueError("Base splits graph node")
        eid = next(iter(own))
        node_owner[node["id"]] = eid
        tracks[eid].update(node.get("face_tracklets", []))
    (hard, soft) = (defaultdict(list), defaultdict(list))
    for veto in detail.get("vetoes", []):
        (a, b) = (node_owner[veto["a"]], node_owner[veto["b"]])
        if a == b:
            continue
        (hard if veto["reason"] == "independent_or_unresolved_cooccurrence" else soft)[
            tuple(sorted((a, b)))
        ].append(veto)
    (face_frames, large_frames) = (defaultdict(set), defaultdict(set))
    for row in evidence.get("face_rows", []):
        if row.get("kind") != "video" or row.get("context"):
            continue
        b = row["box"]
        size = min(b[2] - b[0], b[3] - b[1])
        t = int(row["tracklet"])
        if size >= POLICY["face_min_side"]:
            face_frames[t].add(int(row["frame"]))
        if size >= POLICY["negative_face_min_side"]:
            large_frames[t].add(int(row["frame"]))
    facepairs = {
        tuple(sorted((p["a"], p["b"]))): p
        for p in evidence["face_pairs"].get("pairs", [])
    }
    colpairs = {tuple(sorted((p["a"], p["b"]))): p for p in color.get("pairs", [])}
    cuts = sorted(base.get("scope_candidate", {}).get("cuts", evidence.get("cuts", [])))
    max_gap = max(
        POLICY["max_gap_frames_floor"], math.ceil(POLICY["max_gap_seconds"] * fps)
    )

    def pair_face(a, b):
        out = []
        negatives = []
        for x, y in itertools.product(tracks[a], tracks[b]):
            if x == y:
                continue
            p = facepairs.get(tuple(sorted((x, y))))
            if not p:
                continue
            (f, h, body) = (
                p.get("video_face_cos"),
                p.get("head"),
                p.get("video_body_cos"),
            )
            if (
                f is not None
                and h is not None
                and (f < POLICY["negative_face"])
                and (h < POLICY["negative_head"])
                and (
                    min(len(large_frames[x]), len(large_frames[y]))
                    >= POLICY["negative_face_frames"]
                )
            ):
                negatives.append(dict(tracklets=[x, y], face=f, head=h))
            if p.get("cooccur", 0) or f is None or h is None or (body is None):
                continue
            if (
                min(len(face_frames[x]), len(face_frames[y]))
                < POLICY["positive_face_frames"]
            ):
                continue
            if (
                f < POLICY["nested_face"]
                or h < POLICY["nested_head"]
                or body < POLICY["nested_context_body"]
            ):
                continue
            margins = []
            for t, other_e in [(x, b), (y, a)]:
                rivals = []
                for eid in info:
                    if eid in [a, b]:
                        continue
                    for other_t in tracks[eid]:
                        if other_t == t:
                            continue
                        rp = facepairs.get(tuple(sorted((t, other_t))))
                        if (
                            rp
                            and rp.get("video_face_cos") is not None
                            and (
                                len(face_frames[other_t])
                                >= POLICY["positive_face_frames"]
                            )
                        ):
                            rivals.append(rp["video_face_cos"])
                margins.append(f - max(rivals) if rivals else None)
            out.append(
                dict(
                    tracklets=[x, y],
                    face=f,
                    head=h,
                    context_body=body,
                    frames=[len(face_frames[x]), len(face_frames[y])],
                    margins=margins,
                    unique=all(
                        (z is None or z >= POLICY["identity_margin"] for z in margins)
                    ),
                )
            )
        return (out, negatives)

    def body_window(ids, f, before):
        seq = [
            i for i in ids if (obs[i]["frame"] <= f if before else obs[i]["frame"] >= f)
        ]
        seq = (
            seq[-POLICY["window_frames"] :]
            if before
            else seq[: POLICY["window_frames"]]
        )
        if before:
            start = len(seq) - 1
            while (
                start > 0
                and obs[seq[start]]["frame"] == obs[seq[start - 1]]["frame"] + 1
            ):
                start -= 1
            seq = seq[start:]
        else:
            end = 1
            while (
                end < len(seq)
                and obs[seq[end]]["frame"] == obs[seq[end - 1]]["frame"] + 1
            ):
                end += 1
            seq = seq[:end]
        return [i for i in seq if i in vd]

    def movement(pre, post):
        (p, q) = (pre[-1], post[0])
        (fa, fb) = (obs[p]["frame"], obs[q]["frame"])
        kp = np.asarray(det.get(p, {}).get("keypoints", []))
        kq = np.asarray(det.get(q, {}).get("keypoints", []))
        if kp.shape != (17, 3) or kq.shape != (17, 3):
            return dict(passed=False, reason="missing_pose")
        good = np.where(
            (kp[:, 2] >= POLICY["pose_conf"]) & (kq[:, 2] >= POLICY["pose_conf"])
        )[0]
        height = max(
            1.0,
            min(
                obs[p]["source_box"][3] - obs[p]["source_box"][1],
                obs[q]["source_box"][3] - obs[q]["source_box"][1],
            ),
        )
        residuals = []
        joint_evidence = []
        for j in good:
            history = []
            for i in pre[-3:]:
                k = np.asarray(det.get(i, {}).get("keypoints", []))
                if k.shape == (17, 3) and k[j, 2] >= POLICY["pose_conf"]:
                    history.append((obs[i]["frame"], k[j, :2]))
            if len(history) < 3:
                continue
            ts = np.array([x[0] - fa for x in history], float)
            ys = np.stack([x[1] for x in history])
            coef = np.linalg.lstsq(
                np.stack([ts, np.ones(len(ts))], axis=1), ys, rcond=None
            )[0]
            predicted = np.array([fb - fa, 1.0]) @ coef
            error = float(np.linalg.norm(predicted - kq[j, :2]) / height)
            residuals.append(error)
            joint_evidence.append(
                dict(
                    joint=int(j),
                    prediction=predicted.tolist(),
                    actual=kq[j, :2].tolist(),
                    error=error,
                )
            )
        shift = (
            np.median(kq[good, :2] - kp[good, :2], axis=0) if len(good) else np.zeros(2)
        )
        shape = (
            float(
                np.median(np.linalg.norm(kq[good, :2] - kp[good, :2] - shift, axis=1))
                / height
            )
            if len(good)
            else None
        )
        error = float(np.median(residuals)) if residuals else None
        passed = (
            len(residuals) >= 3
            and bool({5, 6, 11, 12} & set((int(j["joint"]) for j in joint_evidence)))
            and (error <= POLICY["projected_pose_distance"])
            and (shape <= POLICY["shape_change"])
        )
        return dict(
            passed=passed,
            projected_distance=error,
            shape_change=shape,
            joints=joint_evidence,
            normalizing_height=height,
        )

    def occlusion(a, b, p, q):
        (fa, fb) = (obs[p]["frame"], obs[q]["frame"])
        ba = np.array(obs[p]["source_box"])
        bb = np.array(obs[q]["source_box"])
        support = []
        for frame in range(fa + 1, fb):
            t = (frame - fa) / (fb - fa)
            pred = (1 - t) * ba + t * bb
            ph = max(1.0, pred[3] - pred[1])
            occluders = []
            for eid in info:
                if eid in [a, b]:
                    continue
                for i in info[eid]["ids"]:
                    if obs[i]["frame"] != frame:
                        continue
                    box = obs[i]["source_box"]
                    ratio = (box[3] - box[1]) / ph
                    covered = _intersection_fraction(pred, box)
                    if (
                        ratio >= POLICY["occluder_height_ratio"]
                        and covered >= POLICY["target_occlusion_fraction"]
                    ):
                        occluders.append(
                            dict(
                                entity=eid,
                                observation=i,
                                height_ratio=ratio,
                                covered_fraction=covered,
                            )
                        )
            support.append(
                dict(
                    frame=frame,
                    interpolated_box_for_occlusion_test=pred.tolist(),
                    occluders=occluders,
                )
            )
        ratio = (
            sum((bool(x["occluders"]) for x in support)) / len(support)
            if support
            else 0.0
        )
        return dict(
            passed=bool(support) and ratio >= POLICY["occlusion_fraction"],
            support_fraction=ratio,
            frames=support,
            interpolation_is_not_an_output_observation=True,
        )

    trials = []
    for a, b in itertools.combinations(sorted(info), 2):
        (ia, ib) = (info[a], info[b])
        key = (a, b)
        if ia["frames"] & ib["frames"]:
            continue
        seq = sorted(
            [(obs[i]["frame"], a, i) for i in ia["ids"]]
            + [(obs[i]["frame"], b, i) for i in ib["ids"]]
        )
        transitions = [
            (x, y)
            for (x, y) in zip(seq, seq[1:])
            if x[1] != y[1] and 1 < y[0] - x[0] <= max_gap
        ]
        if not transitions:
            continue
        (face, negative) = pair_face(a, b)
        nested = (
            ia["start"] <= ib["start"]
            and ia["end"] >= ib["end"]
            or (ib["start"] <= ia["start"] and ib["end"] >= ia["end"])
        )
        for x, y in transitions:
            (fa, early, p) = x
            (fb, late, q) = y
            if any((fa < c <= fb for c in cuts)):
                continue
            pre = body_window(info[early]["ids"], fa, True)
            post = body_window(info[late]["ids"], fb, False)
            trial = dict(
                a=a,
                b=b,
                earlier=early,
                later=late,
                endpoint_observations=[p, q],
                endpoint_frames=[fa, fb],
                gap=fb - fa,
                nested_hole=nested,
                original_hard_veto_count=len(hard[key]),
                original_soft_veto_count=len(soft[key]),
                rejections=[],
                accepted=False,
            )
            if hard[key]:
                trial["rejections"].append("hard_physical_cooccurrence")
            if negative:
                trial["rejections"].append("repeated_large_face_conflict")
            trial["large_face_conflicts"] = negative
            trial["face_evidence"] = face
            if min(len(pre), len(post)) < POLICY["real_frames"]:
                trial["rejections"].append("insufficient_local_body_frames")
                trial["score"] = -1.0
                trials.append(trial)
                continue
            body = float(
                np.median(
                    np.stack([vd[i] for i in pre]) @ np.stack([vd[i] for i in post]).T
                )
            )
            trial.update(body_score=body, body_windows=[pre, post])
            motion = movement(pre, post)
            occ = occlusion(a, b, p, q)
            pids = [anchors[i].get("pid") for i in pre[-3:] + post[:3]]
            inherited = len(pids) == 6 and None not in pids and (len(set(pids)) == 1)
            colorrows = []
            for aa, bb in itertools.product(
                entities[a].get("source_entity_ids", [a]),
                entities[b].get("source_entity_ids", [b]),
            ):
                cp = colpairs.get(tuple(sorted((aa, bb))))
                if (
                    cp
                    and cp.get("torso_similarity") is not None
                    and (cp.get("local_patch_similarity") is not None)
                ):
                    colorrows.append(cp)
            torso = (
                float(np.median([c["torso_similarity"] for c in colorrows]))
                if colorrows
                else None
            )
            local = (
                float(np.median([c["local_patch_similarity"] for c in colorrows]))
                if colorrows
                else None
            )
            color_ok = (
                torso is not None
                and torso >= POLICY["torso_color"]
                and (local >= POLICY["local_color"])
            )
            short = (
                inherited
                and occ["passed"]
                and motion["passed"]
                and (body >= POLICY["masked_body_occluded"])
                and color_ok
            )
            face_ok = any((f["unique"] for f in face))
            nested_ok = nested and face_ok and (body >= POLICY["nested_masked_body"])
            trial.update(
                movement=motion,
                occlusion=occ,
                canonical_pids=pids,
                consistent_inherited_pid=inherited,
                color=dict(torso=torso, local=local, passed=color_ok),
                positive_routes=dict(
                    occluded_continuation=short, nested_hole_identity=nested_ok
                ),
            )
            if not (short or nested_ok):
                trial["rejections"].append("no_multicue_positive_route")
            trial["score"] = max(
                body,
                (
                    max((f["face"] for f in face if f["unique"]), default=-1.0)
                    if nested_ok
                    else -1.0
                ),
            )
            trial["route"] = (
                "nested_hole_identity" if nested_ok else "occluded_continuation"
            )
            trials.append(trial)
    best = {}
    for t in trials:
        if t["rejections"]:
            continue
        key = (t["a"], t["b"])
        if key not in best or t["score"] > best[key]["score"]:
            best[key] = t
    for t in best.values():
        margins = []
        for eid in [t["a"], t["b"]]:
            rivals = [
                x["score"]
                for (k, x) in best.items()
                if k != (t["a"], t["b"]) and eid in k
            ]
            margins.append(t["score"] - max(rivals) if rivals else None)
        t["candidate_margins"] = margins
        if any((v is not None and v < POLICY["candidate_margin"] for v in margins)):
            t["rejections"].append("ambiguous_competing_association")
    groups = {eid: {eid} for eid in entities}
    merges = []
    for t in sorted(best.values(), key=lambda x: (-x["score"], x["a"], x["b"])):
        if t["rejections"]:
            continue
        ga = next((e for (e, g) in groups.items() if t["a"] in g))
        gb = next((e for (e, g) in groups.items() if t["b"] in g))
        if ga == gb:
            continue
        bad = False
        for x, y in itertools.product(groups[ga], groups[gb]):
            if (
                x in info
                and y in info
                and (
                    info[x]["frames"] & info[y]["frames"] or hard[tuple(sorted((x, y)))]
                )
            ):
                bad = True
                break
            (_, negative) = pair_face(x, y)
            if negative:
                bad = True
                break
        if bad:
            t["rejections"].append("whole_group_physical_or_reliable_face_conflict")
            continue
        t["accepted"] = True
        groups[ga] |= groups.pop(gb)
        merges.append(
            dict(
                source_entities=sorted(groups[ga]),
                candidate=[t["a"], t["b"]],
                route=t["route"],
            )
        )
    result = copy.deepcopy(base)
    result["entities"] = []
    remap = {e: min(g) for g in groups.values() for e in g}
    for group in sorted(groups.values(), key=min):
        members = [entities[e] for e in sorted(group)]
        e = copy.deepcopy(members[0])
        e["id"] = min(group)
        for field in ["observations", "secondary_observations", "source_entity_ids"]:
            e[field] = sorted({i for q in members for i in q.get(field, [])})
        e["counted"] = any((q.get("counted", True) for q in members))
        e["association_source_scope"] = [
            dict(id=q["id"], counted=q.get("counted", True)) for q in members
        ]
        result["entities"].append(e)
    for field in [
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "entity_map",
    ]:
        result[field] = {
            str(i): remap[int(e)] for (i, e) in base.get(field, {}).items()
        }
    result.update(
        version="association-candidates",
        count=sum((e["counted"] for e in result["entities"])),
        N_main=sum((e["counted"] for e in result["entities"])),
        N_all=len(result["entities"]),
        association_candidate=dict(
            policy=POLICY,
            base_version=base["version"],
            entity_map=remap,
            decisions=trials,
            merges=merges,
            scope_policy_changed=False,
            decision_entity_namespace="pre_association_entity_ids",
        ),
        formal_replaced=False,
        target_count_used=False,
        reference_used=False,
        labels_used=False,
    )
    history = {}
    for field in [
        "scope",
        "endpoint_candidates",
        "endpoint_merges",
        "additional_repairs",
        "fragment_entity_map",
        "fragment_decisions",
        "fragment_merges",
        "fragment_config",
        "scope_candidate",
        "scope_candidate_base_version",
        "face_scope",
    ]:
        if field in result:
            history[field] = result.pop(field)
    result["association_source_annotations"] = dict(
        entity_namespace="pre_association_entity_ids", annotations=history
    )
    result["scope"] = [
        dict(
            entity=e["id"],
            counted=e["counted"],
            status="retained" if e["counted"] else "excluded",
            source_scope=e["association_source_scope"],
            aggregation="any source entity retained; scope evidence not recomputed",
        )
        for e in result["entities"]
    ]
    final_faces = defaultdict(set)
    for i, eid in result["body_observation_to_entity"].items():
        node = anchors[int(i)].get("face_node")
        if node is not None:
            final_faces[node].add(eid)
    result["face_node_to_entities"] = {
        node: sorted(eids) for (node, eids) in final_faces.items()
    }
    valid_ids = {e["id"] for e in result["entities"]}
    for field in [
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "entity_map",
    ]:
        assert set(result[field].values()) <= valid_ids, (field, "retired entity id")
    assert all(
        (set(eids) <= valid_ids for eids in result["face_node_to_entities"].values())
    )
    expected = {str(i): e["id"] for e in result["entities"] for i in e["observations"]}
    assert result["body_observation_to_entity"] == expected
    expected_secondary = {
        str(i): e["id"]
        for e in result["entities"]
        for i in e.get("secondary_observations", [])
    }
    assert result["secondary_observation_to_entity"] == expected_secondary
    if "secondary_input_ids" in base:
        assert result["secondary_input_ids"] == base["secondary_input_ids"]
    allobs = lambda r: Counter(
        (
            i
            for e in r["entities"]
            for i in e["observations"] + e.get("secondary_observations", [])
        )
    )
    assert allobs(result) == allobs(base)
    assert set(result["body_observation_to_entity"]) == set(
        base["body_observation_to_entity"]
    )
    return result


ownership_repair_POLICY = dict(
    min_tail_frames=3,
    max_tail_seconds=0.5,
    window_frames=8,
    min_history_frames=6,
    history_seconds=0.75,
    max_gap_seconds=0.25,
    same_pid_fraction=0.75,
    masked_body_positive=0.7,
    body_margin=0.1,
    donor_body_max=0.6,
    pose_conf=0.3,
    min_common_joints=3,
    max_pose_distance=0.35,
    min_box_iou=0.3,
    max_center_distance=0.5,
    min_donor_remaining_frames=8,
)
BOX_POLICY = dict(
    pose_conf=0.5,
    dominant_component_fraction=0.95,
    mask_pose_support=0.8,
    min_supported_joints=3,
    point_radius=3,
    point_margin=3,
    minimum_area_reduction=0.1,
)
ownership_repair_sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(
        1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def _body_score(left, right, vd):
    a = [vd[i] for i in left if i in vd]
    b = [vd[i] for i in right if i in vd]
    if not a or not b:
        return None
    return float(np.median(np.stack(a) @ np.stack(b).T))


def _pose_geometry(p, q, obs, det):
    (a, b) = (obs[p]["source_box"], obs[q]["source_box"])
    h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    ka = np.asarray(det.get(p, {}).get("keypoints", []))
    kb = np.asarray(det.get(q, {}).get("keypoints", []))
    if ka.shape != (17, 3) or kb.shape != (17, 3):
        return dict(passed=False, reason="missing_pose")
    common = np.where(
        (ka[:, 2] >= ownership_repair_POLICY["pose_conf"])
        & (kb[:, 2] >= ownership_repair_POLICY["pose_conf"])
    )[0]
    distance = (
        float(np.median(np.linalg.norm(ka[common, :2] - kb[common, :2], axis=1)) / h)
        if len(common)
        else None
    )
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    center = float(np.linalg.norm(ca - cb) / h)
    overlap = iou(a, b)
    passed = (
        len(common) >= ownership_repair_POLICY["min_common_joints"]
        and bool({5, 6, 11, 12} & set(common))
        and (distance <= ownership_repair_POLICY["max_pose_distance"])
        and (overlap >= ownership_repair_POLICY["min_box_iou"])
        and (center <= ownership_repair_POLICY["max_center_distance"])
    )
    return dict(
        passed=passed,
        common_joints=common.tolist(),
        pose_distance=distance,
        box_iou=overlap,
        center_distance=center,
        observations=[p, q],
    )


def repair(base, graph, regions, vectors, rows, ledger, *, fps, source_owner_map=None):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Actual fps required")
    rows = rows["rows"] if isinstance(rows, dict) else rows
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid body features")
    vd = {r["observation_id"]: vectors[r["feature_index"]] for r in rows}
    obs = {o["observation_id"]: o for o in regions["observations"]}
    anchors = {a["index"]: a for a in graph["body_anchors"]}
    det = {
        x["body_observation_index"]: x["detection"]
        for x in ledger.get("observation_ledger", [])
        if x["role"] == "primary"
    }
    entities = {int(e["id"]): e for e in base["entities"]}
    seq = {
        eid: sorted(e["observations"], key=lambda i: (obs[i]["frame"], i))
        for (eid, e) in entities.items()
    }
    cuts = (
        base.get("association_source_annotations", {})
        .get("annotations", {})
        .get("scope_candidate", {})
        .get("cuts", [])
    )
    trials = []
    proposals = []
    for donor, ids in seq.items():
        if not ids:
            continue
        last = ids[-1]
        pid = anchors[last].get("pid")
        if pid is None:
            continue
        tail = [last]
        for i in reversed(ids[:-1]):
            if (
                anchors[i].get("pid") != pid
                or obs[tail[-1]]["frame"] != obs[i]["frame"] + 1
            ):
                break
            tail.append(i)
        tail = tail[::-1]
        tailframes = {obs[i]["frame"] for i in tail}
        start = obs[tail[0]]["frame"]
        if (
            not ownership_repair_POLICY["min_tail_frames"]
            <= len(tail)
            <= math.ceil(ownership_repair_POLICY["max_tail_seconds"] * fps)
        ):
            continue
        if any((anchors[i].get("face_node") is not None for i in tail)):
            continue
        previous = [i for i in ids if obs[i]["frame"] < start]
        if (
            len({obs[i]["frame"] for i in previous})
            < ownership_repair_POLICY["min_donor_remaining_frames"]
        ):
            continue
        if anchors[previous[-1]].get("pid") == pid:
            continue
        prior = previous[-ownership_repair_POLICY["window_frames"] :]
        tailv = [i for i in tail if i in vd][: ownership_repair_POLICY["window_frames"]]
        if len(tailv) < ownership_repair_POLICY["min_tail_frames"]:
            continue
        donor_score = _body_score(prior, tailv, vd)
        trial = dict(
            donor=donor,
            tail_pid=pid,
            tail_observations=tail,
            tail_frames=sorted(tailframes),
            donor_history=prior,
            donor_body_score=donor_score,
            candidates=[],
            accepted=False,
            rejections=[],
        )
        if (
            donor_score is None
            or donor_score > ownership_repair_POLICY["donor_body_max"]
        ):
            trial["rejections"].append("no_masked_body_discontinuity")
        for eid, other in seq.items():
            if eid == donor:
                continue
            before = [
                i
                for i in other
                if start - math.ceil(ownership_repair_POLICY["history_seconds"] * fps)
                <= obs[i]["frame"]
                < start
            ]
            if not before:
                continue
            history = before[-ownership_repair_POLICY["window_frames"] :]
            gap = start - obs[history[-1]]["frame"]
            if (
                not 1
                <= gap
                <= max(1, math.ceil(ownership_repair_POLICY["max_gap_seconds"] * fps))
            ):
                continue
            h = [i for i in history if i in vd]
            score = _body_score(h, tailv, vd)
            same = sum((anchors[i].get("pid") == pid for i in history)) / len(history)
            occupied = {
                obs[i]["frame"]
                for i in entities[eid]["observations"]
                + entities[eid].get("secondary_observations", [])
            }
            overlap = sorted(tailframes & occupied)
            geometry = _pose_geometry(history[-1], tail[0], obs, det)
            rejected = []
            if len(h) < ownership_repair_POLICY["min_history_frames"]:
                rejected.append("insufficient_local_mask_features")
            if same < ownership_repair_POLICY["same_pid_fraction"]:
                rejected.append("no_stable_same_pid_prior")
            if overlap:
                rejected.append("physical_cooccurrence_or_unresolved_duplicate")
            if any((obs[history[-1]]["frame"] < c <= start for c in cuts)):
                rejected.append("shot_boundary")
            if score is None or score < ownership_repair_POLICY["masked_body_positive"]:
                rejected.append("weak_masked_body_identity")
            if not geometry["passed"]:
                rejected.append("weak_spatial_pose_continuity")
            trial["candidates"].append(
                dict(
                    recipient=eid,
                    history=history,
                    frames=[obs[i]["frame"] for i in history],
                    gap=gap,
                    body_score=score,
                    same_pid_fraction=same,
                    overlap_frames=overlap,
                    geometry=geometry,
                    rejections=rejected,
                )
            )
        if trial["candidates"]:
            winner = max(
                trial["candidates"],
                key=lambda c: c["body_score"] if c["body_score"] is not None else -1,
            )
            competitors = [donor_score] + [
                c["body_score"] for c in trial["candidates"] if c is not winner
            ]
            margin = (
                winner["body_score"] - max((s for s in competitors if s is not None))
                if winner["body_score"] is not None
                else None
            )
            trial.update(
                winner=winner["recipient"],
                winner_body_score=winner["body_score"],
                body_margin=margin,
            )
            if winner["rejections"]:
                trial["rejections"].extend(winner["rejections"])
            if margin is None or margin < ownership_repair_POLICY["body_margin"]:
                trial["rejections"].append("ambiguous_body_competition")
            if not trial["rejections"]:
                proposals.append(trial)
        else:
            trial["rejections"].append("no_nearby_competitor")
        trials.append(trial)
    result = deepcopy(base)
    out = {e["id"]: e for e in result["entities"]}
    transfers = []
    moved = set()
    for trial in sorted(proposals, key=lambda x: (-x["body_margin"], x["donor"])):
        (donor, recipient) = (trial["donor"], trial["winner"])
        ids = trial["tail_observations"]
        if any((i in moved for i in ids)):
            trial["rejections"].append("competing_transfer")
            continue
        current_recipient_frames = {
            obs[i]["frame"]
            for i in out[recipient]["observations"]
            + out[recipient].get("secondary_observations", [])
        }
        if current_recipient_frames & set(trial["tail_frames"]):
            trial["rejections"].append("updated_recipient_cooccurrence")
            continue
        out[donor]["observations"] = [
            i for i in out[donor]["observations"] if i not in ids
        ]
        out[recipient]["observations"] = sorted(
            out[recipient]["observations"] + ids, key=lambda i: (obs[i]["frame"], i)
        )
        for i in ids:
            result["body_observation_to_entity"][str(i)] = recipient
        moved.update(ids)
        trial["accepted"] = True
        transfers.append(
            dict(
                donor=donor,
                recipient=recipient,
                observations=ids,
                frames=trial["tail_frames"],
                route="unanchored_tail_masked_body_competition",
                body_margin=trial["body_margin"],
            )
        )
    original_owner = {
        str(i): e["id"] for e in base["entities"] for i in e["observations"]
    }
    lineage = defaultdict(set)
    for i, eid in result["body_observation_to_entity"].items():
        lineage[original_owner[i]].add(eid)
    result["ownership_source_annotations"] = dict(
        entity_namespace="pre_ownership_entities",
        entity_map=deepcopy(base.get("entity_map", {})),
        scope=deepcopy(base.get("scope", [])),
        source_entity_ids={
            str(e["id"]): e.get("source_entity_ids", []) for e in base["entities"]
        },
    )
    result["ownership_source_entity_to_entities"] = {
        str(k): sorted(v) for (k, v) in lineage.items()
    }
    result["entity_map"] = {str(eid): eid for eid in out}
    result["entity_map_semantics"] = (
        "Identity map of current entities; split lineage is in ownership_source_entity_to_entities and exact ownership in body_observation_to_entity."
    )
    faceowners = defaultdict(set)
    for i, eid in result["body_observation_to_entity"].items():
        fn = anchors[int(i)].get("face_node")
        if fn is not None:
            faceowners[fn].add(eid)
    result["face_node_to_entities"] = {
        fn: sorted(eids) for (fn, eids) in faceowners.items()
    }
    changed = {e for t in transfers for e in [t["donor"], t["recipient"]]}
    for e in result["entities"]:
        e["ownership_source_entities"] = sorted(
            {original_owner[str(i)] for i in e["observations"]}
        )
        if source_owner_map is not None:
            e["source_entity_ids"] = sorted(
                {
                    int(source_owner_map[str(i)])
                    for i in e["observations"] + e.get("secondary_observations", [])
                    if str(i) in source_owner_map
                }
            )
    result["scope"] = [
        dict(
            entity=e["id"],
            counted=e["counted"],
            status="retained" if e["counted"] else "excluded",
            evidence_requires_refresh=e["id"] in changed,
            decision_source="unchanged pre-ownership scope; association ablation",
        )
        for e in result["entities"]
    ]
    result.update(
        version="ownership",
        ownership_repair=dict(
            policy=ownership_repair_POLICY,
            base_version=base["version"],
            transfers=transfers,
            decisions=trials,
            scope_recomputation_required_for=sorted(changed),
            count_flags_changed=False,
            boxes_changed=False,
        ),
        formal_replaced=False,
        target_count_used=False,
        reference_used=False,
        labels_used=False,
    )
    result["count"] = result["N_main"] = sum((e["counted"] for e in result["entities"]))
    result["N_all"] = len(result["entities"])
    validate(base, result)
    return result


def validate(base, result):
    allobs = lambda r: Counter(
        (
            i
            for e in r["entities"]
            for i in e["observations"] + e.get("secondary_observations", [])
        )
    )
    assert allobs(base) == allobs(result), "Observation lost or duplicated"
    assert (
        result["count"] == base["count"] and result["N_all"] == base["N_all"]
    ), "Ownership ablation must preserve entities/scope flags"
    ids = {e["id"] for e in result["entities"]}
    assert result["body_observation_to_entity"] == {
        str(i): e["id"] for e in result["entities"] for i in e["observations"]
    }
    assert result["secondary_observation_to_entity"] == {
        str(i): e["id"]
        for e in result["entities"]
        for i in e.get("secondary_observations", [])
    }
    assert all(
        (
            e in ids
            for field in [
                "body_observation_to_entity",
                "secondary_observation_to_entity",
                "entity_map",
            ]
            for e in result[field].values()
        )
    )
    assert all((set(eids) <= ids for eids in result["face_node_to_entities"].values()))
    assert result.get("secondary_input_ids") == base.get("secondary_input_ids")


def refine_transferred_boxes(result, regions, ledger, mask_root):
    import cv2

    output = deepcopy(result)
    obs = {o["observation_id"]: o for o in regions["observations"]}
    det = {
        x["body_observation_index"]: x["detection"]
        for x in ledger.get("observation_ledger", [])
        if x["role"] == "primary"
    }
    overrides = {}
    decisions = []
    (W, H) = (regions["width"], regions["height"])
    for transfer in result["ownership_repair"]["transfers"]:
        for oid in transfer["observations"]:
            ob = obs[oid]
            region = ob.get("region")
            trial = dict(
                observation=oid, frame=ob["frame"], accepted=False, rejections=[]
            )
            if not region:
                trial["rejections"].append("no_accepted_region")
                decisions.append(trial)
                continue
            mp = Path(mask_root) / region["mask_file"]
            packed = np.load(mp)["m" + str(region["mask_index"])]
            mask = np.unpackbits(packed, axis=1)[:, : region["mask_shape"][1]].astype(
                np.uint8
            )
            assert list(mask.shape) == region["mask_shape"]
            (x1, y1, x2, y2) = region["crop_box"]
            assert mask.shape == (y2 - y1, x2 - x1)
            (n, components, stats, _) = cv2.connectedComponentsWithStats(mask, 8)
            if n < 2:
                trial["rejections"].append("empty_mask")
                decisions.append(trial)
                continue
            dominant = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            area = int(stats[dominant, cv2.CC_STAT_AREA])
            fraction = area / max(1, int(mask.sum()))
            dominant_mask = components == dominant
            (ys, xs) = np.where(dominant_mask)
            mb = [
                int(xs.min() + x1),
                int(ys.min() + y1),
                int(xs.max() + x1 + 1),
                int(ys.max() + y1 + 1),
            ]
            keypoints = np.asarray(det.get(oid, {}).get("keypoints", []))
            points = []
            if keypoints.shape == (17, 3):
                for j, (x, y, conf) in enumerate(keypoints):
                    if conf < BOX_POLICY["pose_conf"]:
                        continue
                    (xx, yy) = (round(x) - x1, round(y) - y1)
                    r = BOX_POLICY["point_radius"]
                    (xa, xb) = (max(0, xx - r), min(mask.shape[1], xx + r + 1))
                    (ya, yb) = (max(0, yy - r), min(mask.shape[0], yy + r + 1))
                    support = bool(
                        xa < xb and ya < yb and dominant_mask[ya:yb, xa:xb].any()
                    )
                    points.append(
                        dict(
                            joint=j,
                            xy=[float(x), float(y)],
                            conf=float(conf),
                            mask_supported=support,
                        )
                    )
            supported = sum((p["mask_supported"] for p in points))
            ratio = supported / len(points) if points else 0.0
            if fraction < BOX_POLICY["dominant_component_fraction"]:
                trial["rejections"].append("mask_multiple_components")
            if (
                supported < BOX_POLICY["min_supported_joints"]
                or ratio < BOX_POLICY["mask_pose_support"]
            ):
                trial["rejections"].append("insufficient_pose_mask_support")
            source = list(ob["source_box"])
            union = list(map(float, mb))
            pad = BOX_POLICY["point_margin"]
            for p in points:
                (x, y) = p["xy"]
                union = [
                    min(union[0], x - pad),
                    min(union[1], y - pad),
                    max(union[2], x + pad),
                    max(union[3], y + pad),
                ]
            box = [
                max(source[0], union[0], 0.0),
                max(source[1], union[1], 0.0),
                min(source[2], union[2], float(W)),
                min(source[3], union[3], float(H)),
            ]
            valid = box[2] > box[0] and box[3] > box[1]
            area_ratio = (
                (box[2] - box[0])
                * (box[3] - box[1])
                / max(1.0, (source[2] - source[0]) * (source[3] - source[1]))
                if valid
                else 1.0
            )
            retained = all(
                (
                    not (
                        source[0] <= p["xy"][0] <= source[2]
                        and source[1] <= p["xy"][1] <= source[3]
                    )
                    or (
                        box[0] <= p["xy"][0] <= box[2]
                        and box[1] <= p["xy"][1] <= box[3]
                    )
                    for p in points
                )
            )
            if not retained:
                trial["rejections"].append("reliable_pose_point_lost")
            if not valid or area_ratio > 1 - BOX_POLICY["minimum_area_reduction"]:
                trial["rejections"].append("no_material_supported_tightening")
            trial.update(
                original_box=source,
                candidate_box=box,
                mask_bbox=mb,
                dominant_fraction=fraction,
                pose_support_ratio=ratio,
                pose_points=points,
                area_ratio=area_ratio,
                mask_file=str(mp),
                mask_sha256=ownership_repair_sha(mp),
                mask_index=region["mask_index"],
            )
            if not trial["rejections"]:
                trial["accepted"] = True
                overrides[str(oid)] = dict(
                    effective_box=box,
                    original_box=source,
                    source="dominant_observed_sam_component_union_confident_pose",
                    mask_file=str(mp),
                    mask_sha256=trial["mask_sha256"],
                    mask_index=region["mask_index"],
                    pose_points=points,
                    all_reliable_pose_points_retained=retained,
                    bounds_within_original=True,
                )
            decisions.append(trial)
    output["version"] = "ownership-maskbox"
    output["observation_box_overrides"] = overrides
    output["ownership_bbox_refinement"] = dict(
        policy=BOX_POLICY,
        decisions=decisions,
        override_count=len(overrides),
        source_boxes_preserved=True,
        rectangles_may_include_overlapping_neighbors=True,
    )
    output["ownership_repair"]["boxes_changed"] = bool(overrides)
    return output


SECONDARY_POLICY = dict(
    window_frames=8,
    min_history_features=6,
    masked_body_positive=0.7,
    body_margin=0.1,
    detector_confidence=0.5,
    min_reliable_pose_joints=5,
    reliable_pose_conf=0.5,
    min_supported_sequence_frames=3,
    require_every_frame_in_released_gap=True,
    require_accepted_region=True,
)


def recover(base, regions, rows, vectors, ledger):
    result = deepcopy(base)
    obs = {r["observation_id"]: r for r in regions["observations"]}
    rr = rows["rows"] if isinstance(rows, dict) else rows
    vd = {r["observation_id"]: vectors[r["feature_index"]] for r in rr}
    detections = {}
    raw = {}
    for r in ledger["observation_ledger"]:
        key = (
            r["body_observation_index"]
            if r["role"] == "primary"
            else f"S:{r['frame']}:{r['source_index']}"
        )
        detections[key] = r["detection"]
        raw[key] = r
    entities = {e["id"]: e for e in result["entities"]}
    unknown = set(base.get("secondary_unresolved", []))
    decisions = []
    added = []
    overlays = []
    for transfer in base.get("ownership_repair", {}).get("transfers", []):
        donor = transfer["donor"]
        frames = sorted(transfer["frames"])
        start = frames[0]
        history = {
            eid: sorted(
                [i for i in e["observations"] if obs[i]["frame"] < start],
                key=lambda i: obs[i]["frame"],
            )[-SECONDARY_POLICY["window_frames"] :]
            for (eid, e) in entities.items()
        }
        ids = sorted(
            [i for i in unknown if i in obs and obs[i]["frame"] in frames],
            key=lambda i: (obs[i]["frame"], i),
        )
        proposed = []
        for oid in ids:
            o = obs[oid]
            d = detections[oid]
            rejected = []
            if o.get("status") != "accepted_region" or not o.get("region"):
                rejected.append("no_accepted_mask_region")
            if oid not in vd:
                rejected.append("no_cached_masked_body_feature")
            if d["conf"] < SECONDARY_POLICY["detector_confidence"]:
                rejected.append("weak_detector_confidence")
            kp = np.asarray(d.get("keypoints", []))
            good = (
                int(np.sum(kp[:, 2] >= SECONDARY_POLICY["reliable_pose_conf"]))
                if kp.shape == (17, 3)
                else 0
            )
            if good < SECONDARY_POLICY["min_reliable_pose_joints"]:
                rejected.append("insufficient_reliable_pose")
            scores = []
            for eid, h in history.items():
                score = _body_score([oid], h, vd)
                scores.append(
                    dict(
                        entity=eid,
                        body_score=score,
                        history=h,
                        sameframe=[
                            i
                            for i in entities[eid]["observations"]
                            + entities[eid].get("secondary_observations", [])
                            if obs[i]["frame"] == o["frame"]
                        ],
                    )
                )
            target = next((s for s in scores if s["entity"] == donor))
            other = [
                s["body_score"]
                for s in scores
                if s["entity"] != donor and s["body_score"] is not None
            ]
            margin = (
                target["body_score"] - max(other)
                if target["body_score"] is not None and other
                else None
            )
            if (
                len([i for i in target["history"] if i in vd])
                < SECONDARY_POLICY["min_history_features"]
            ):
                rejected.append("insufficient_donor_mask_history")
            if (
                target["body_score"] is None
                or target["body_score"] < SECONDARY_POLICY["masked_body_positive"]
            ):
                rejected.append("weak_donor_masked_body_identity")
            if margin is None or margin < SECONDARY_POLICY["body_margin"]:
                rejected.append("ambiguous_masked_body_competition")
            if target["sameframe"]:
                rejected.append("donor_already_has_sameframe_observation")
            prior = [i for i in target["history"] if obs[i]["frame"] < o["frame"]]
            geometry = (
                _pose_geometry(prior[-1], oid, obs, detections)
                if prior
                else dict(passed=False, reason="no_preceding_observation")
            )
            if not geometry["passed"]:
                rejected.append("weak_actual_pose_continuity")
            decision = dict(
                observation_id=oid,
                frame=o["frame"],
                proposed_entity=donor,
                detection_confidence=d["conf"],
                reliable_pose_joints=good,
                body_score=target["body_score"],
                body_margin=margin,
                competition=scores,
                geometry=geometry,
                rejections=rejected,
                accepted=False,
                candidate_source="existing_unresolved_detection_in_released_ownership_gap",
            )
            decisions.append(decision)
            if not rejected:
                proposed.append(decision)
        byframe = {
            d["frame"]: [q for q in proposed if q["frame"] == d["frame"]]
            for d in proposed
        }
        full = len(frames) >= SECONDARY_POLICY["min_supported_sequence_frames"] and all(
            (len(byframe.get(f, [])) == 1 for f in frames)
        )
        if full:
            for dec in proposed:
                oid = dec["observation_id"]
                dec["accepted"] = True
                added.append(oid)
                unknown.remove(oid)
                entities[donor].setdefault("secondary_observations", []).append(oid)
                result["secondary_observation_to_entity"][oid] = donor
        else:
            for dec in proposed:
                dec["rejections"].append("not_a_fully_supported_unique_sequence")
        for dec in [
            q
            for q in decisions
            if q["frame"] in frames and q["proposed_entity"] == donor
        ]:
            if dec["accepted"]:
                continue
            oid = dec["observation_id"]
            o = obs[oid]
            r = raw[oid]
            overlays.append(
                dict(
                    observation_id=oid,
                    frame=o["frame"],
                    box=list(o["source_box"]),
                    status="unassigned",
                    counted_as_new_entity=False,
                    entity=None,
                    proposed_entity=donor,
                    label="Unassigned " + oid,
                    source="regions.observations + observation_ledger",
                    source_index=r["source_index"],
                    source_physical_id=r["source_physical_id"],
                    detector_status=r["detector_status"],
                    detection_confidence=r["detection"]["conf"],
                    region_status=o.get("status"),
                    mask_available=bool(o.get("region")),
                    masked_body_feature_available=oid in vd,
                    reasons=dec["rejections"],
                )
            )
    result["secondary_unresolved"] = [
        i for i in base.get("secondary_unresolved", []) if i not in added
    ]
    if "observation_evidence" in result:
        result["observation_evidence"]["secondary_assigned"] = len(
            result["secondary_observation_to_entity"]
        )
        result["observation_evidence"]["secondary_unresolved"] = len(
            result["secondary_unresolved"]
        )
    result["secondary_recovery"] = dict(
        policy=SECONDARY_POLICY,
        base_version=base["version"],
        added_observations=added,
        decisions=decisions,
        count_changed=False,
        labels_used=False,
        reference_used=False,
        target_count_used=False,
    )
    result["unconfirmed_secondary_boxes"] = overlays
    result["version"] = "ownership-secondary-candidates"
    validate_secondary(base, result, obs)
    return result


def validate_secondary(base, result, obs):
    assert base["count"] == result["count"] and base["N_all"] == result["N_all"]
    assert {e["id"]: e["counted"] for e in base["entities"]} == {
        e["id"]: e["counted"] for e in result["entities"]
    }
    assert base["body_observation_to_entity"] == result["body_observation_to_entity"]
    assert base["face_node_to_entities"] == result["face_node_to_entities"]
    assert base.get("secondary_input_ids") == result.get("secondary_input_ids")
    assigned = result["secondary_observation_to_entity"]
    unresolved = result["secondary_unresolved"]
    assert set(assigned).isdisjoint(unresolved)
    assert set(assigned) | set(unresolved) == set(
        result.get(
            "secondary_input_ids",
            list(base.get("secondary_observation_to_entity", {}))
            + base.get("secondary_unresolved", []),
        )
    )
    assert all(
        (assigned[k] == v for (k, v) in base["secondary_observation_to_entity"].items())
    )
    assert set(assigned) - set(base["secondary_observation_to_entity"]) == set(
        result["secondary_recovery"]["added_observations"]
    )
    assert assigned == {
        i: e["id"]
        for e in result["entities"]
        for i in e.get("secondary_observations", [])
    }
    for o in result["unconfirmed_secondary_boxes"]:
        assert o["observation_id"] in unresolved
        assert o["box"] == obs[o["observation_id"]]["source_box"]
        assert o["frame"] == obs[o["observation_id"]]["frame"]


def conservation_pipeline_refine(base, ledger, current, evidence=None):
    result = copy.deepcopy(current)
    events = []
    sc = scope(base, ledger, current)
    result["persons"] = [
        p for p in result["persons"] if p["person_id"] not in sc["excluded"]
    ]
    events.extend((dict(kind="background", entity=e) for e in sc["excluded"]))
    if (
        evidence is not None
        and (not evidence["ambiguities"])
        and (not evidence["temporal_conflicts"])
    ):
        paths = evidence["paths"]
        members = {int(k): v for (k, v) in evidence["membership"].items()}
        core = [
            p
            for p in result["persons"]
            if len(p["frames"]) >= 0.75 * current["frame_count"]
        ]
        core_ids = {p["person_id"] for p in core}
        claimed = {}
        valid = True
        for p in core:
            votes = members.get(p["person_id"], {})
            if not votes:
                valid = False
                break
            key = max(votes, key=votes.get)
            if votes[key] < 3 or key in claimed:
                valid = False
                break
            claimed[key] = p["person_id"]
        if valid and len(core) >= 3:
            tail = [p for p in result["persons"] if p["person_id"] not in core_ids]
            bundles = collections.defaultdict(list)
            for p in tail:
                votes = members.get(p["person_id"], {})
                eligible = {
                    k: n for (k, n) in votes.items() if k not in claimed and n >= 3
                }
                if len(eligible) == 1:
                    bundles[next(iter(eligible))].append(p["person_id"])
            from evaluation.detection.foreground import infer as duplicate_evidence

            duplicates = duplicate_evidence(base, ledger)["pairs"]
            for key, ids in bundles.items():
                for p in tail:
                    e = p["person_id"]
                    if e in ids:
                        continue
                    if any(
                        (
                            x["eligible"] and set([x["a"], x["b"]]) == set([e, j])
                            for x in duplicates
                            for j in ids
                        )
                    ):
                        ids.append(e)
                if len(ids) < 2:
                    continue
                conflicts = [
                    x
                    for x in duplicates
                    if x["a"] in ids and x["b"] in ids and x["conflicts"]
                ]
                if conflicts:
                    continue
                ff = paths[key]
                replacement = dict(
                    person_id=min(ids),
                    frames={f: z["box"] for (f, z) in ff.items()},
                    native_pair=key,
                    source_entities=sorted(ids),
                    observation_basis="independent_component_with_skeleton_connected_parts",
                )
                result["persons"] = [
                    p for p in result["persons"] if p["person_id"] not in ids
                ] + [replacement]
                events.append(
                    dict(
                        kind="component_fragment_reassembly",
                        entities=sorted(ids),
                        path=key,
                        observed_frames=len(ff),
                    )
                )
        existing = {p.get("native_pair") for p in current["persons"]}
        if current["persons"] and None not in existing:
            for key, ff in paths.items():
                if key in existing:
                    continue
                anchors = [
                    x for x in ff.values() if x["basis"] == "independent_pose_component"
                ]
                if len(anchors) < 3:
                    continue
                eid = max([p["person_id"] for p in result["persons"]] + [-1]) + 1
                result["persons"].append(
                    dict(
                        person_id=eid,
                        frames={f: z["box"] for (f, z) in ff.items()},
                        native_pair=key,
                        observation_basis="pose_anchored_component_conservation",
                    )
                )
                events.append(
                    dict(
                        kind="conserve_missing_physical_component",
                        entity=eid,
                        path=key,
                        independent_pose_frames=len(anchors),
                        observed_frames=len(ff),
                    )
                )
    result["person_count"] = len(result["persons"])
    result["candidate_version"] = "component-conservation"
    return (
        result,
        dict(
            events=events,
            scope=sc,
            baseline_count=current["person_count"],
            candidate_count=result["person_count"],
            labels_used=False,
            target_used=False,
            reference_used=False,
        ),
    )


def run(base, ledger, native_root, checkpoint_sha256, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    previous = export(base, ledger)
    observations = components(
        base, ledger, previous, out / "components", native_root, checkpoint_sha256
    )
    core = [
        p
        for p in observations["persons"]
        if len(p["frames"]) >= 0.75 * observations["frame_count"]
    ]
    tail = len(observations["persons"]) - len(core)
    needed = (
        len(core) >= 3
        and tail >= 2
        or (
            bool(observations["persons"])
            and all((p.get("native_pair") is not None for p in observations["persons"]))
        )
    )
    evidence = (
        infer(base, ledger, out / "native", native_root, checkpoint_sha256)
        if needed
        else None
    )
    (result, audit) = conservation_pipeline_refine(base, ledger, observations, evidence)
    save(out / "observations.json", result)
    save(
        out / "DECISION.json",
        dict(
            audit,
            before=observations["person_count"],
            after=result["person_count"],
            component_evaluated=needed,
            target_count_used=False,
            reference_used=False,
            labels_used=False,
        ),
    )
    save(
        out / "STATUS.json",
        dict(
            status="complete",
            final_count_ready=False,
            next_stage="later_frozen_refinements",
        ),
    )
    return result


from evaluation.detection.foreground import foreground_infer as scope
from evaluation import save
from evaluation.detection.observations import physical_export_export as export
from evaluation.detection.geometry import component_refinement_run as components
from evaluation.detection.tracking import infer
