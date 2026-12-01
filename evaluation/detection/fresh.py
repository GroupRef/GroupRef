from collections import defaultdict
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import collections
import contextlib
import copy
import cv2
import itertools
import json
import numpy as np
import os
import sys
import tempfile
import time


def recover(base, ledger, native_root, checkpoint_sha256):
    if base["entities"]:
        return dict(
            triggered=False, entities=[], reason="existing_physical_entities_present"
        )
    nat = NativeMasks(native_root, ledger["video_sha256"], checkpoint_sha256)
    groups = defaultdict(dict)
    audit = []
    for rr in ledger["raw_candidates"]:
        d = rr["source"]["detection"]
        f = rr["source"]["frame"]
        p = d["keypoints"]
        box = d["box"]
        matches = {}
        if d["conf"] < 0.8:
            continue
        if not (
            box[0] <= 5
            or box[1] <= 5
            or box[2] >= ledger["width"] - 5
            or (box[3] >= ledger["height"] - 5)
        ):
            continue
        for direction in ["forward", "backward"]:
            masks = nat.load(direction, f)
            rank = []
            for k, v in masks.items():
                su = support(v, p, range(17))
                rank.append((su["fraction"] or 0, su["points"], k))
            rank.sort(reverse=True)
            if (
                rank
                and rank[0][0] >= 0.75
                and (rank[0][1] >= 3)
                and (len(rank) == 1 or rank[0][0] - rank[1][0] >= 0.2)
            ):
                matches[direction] = rank[0][2]
        if len(matches) != 2:
            continue
        a = nat.load("forward", f)[matches["forward"]]
        b = nat.load("backward", f)[matches["backward"]]
        score = iou(a, b)
        if score < 0.6:
            continue
        key = (matches["forward"], matches["backward"])
        m = a & b
        bb = bbox(m)
        if bb is None or m.sum() / (ledger["width"] * ledger["height"]) < 0.02:
            continue
        conflicts = []
        for other in ledger["raw_candidates"]:
            if other["source"]["frame"] != f or other["id"] == rr["id"]:
                continue
            od = other["source"]["detection"]
            ss = support(m, od["keypoints"], range(17))
            (x, y) = (np.array(p), np.array(od["keypoints"]))
            good = (x[:, 2] >= 0.5) & (y[:, 2] >= 0.5)
            if ss["points"] >= 3 and ss["fraction"] >= 0.75 and (good.sum() >= 3):
                dist = np.median(
                    np.linalg.norm(x[good, :2] - y[good, :2], axis=1)
                ) / max(1, box[3] - box[1])
                if dist > 0.15:
                    conflicts.append(other["id"])
        if conflicts:
            audit.append(
                dict(
                    frame=f,
                    raw=rr["id"],
                    rejection="multiple_pose_subjects",
                    conflicts=conflicts,
                )
            )
            continue
        groups[key][f] = dict(
            frame=f, box=bb, raw_id=rr["id"], raw_box=box, reciprocal_iou=score
        )
    entities = []
    for key, frames in groups.items():
        if len(frames) < max(3, int(0.5 * ledger["fps"])):
            continue
        entities.append(
            dict(
                id=len(entities),
                native_pair=list(key),
                frames={str(f): r["box"] for (f, r) in frames.items()},
                evidence=list(frames.values()),
                counted=True,
            )
        )
    return dict(
        triggered=True,
        entities=entities,
        audit=audit,
        native_runs=nat.runs,
        native_files=nat.files,
        reference_used=False,
        target_used=False,
        labels_used=False,
        requires_body_reid=False,
        limitation="Empty physical-entity recovery only; not a general partial-person inclusion policy.",
    )


POLICY = dict(
    pose_conf=0.5,
    head_points=2,
    shoulder_points=2,
    face_padding=0.2,
    own_face_core=0.7,
    foreign_face_core=0.05,
    mask_iou=0.8,
    mask_competition_ios=0.1,
    pixel_radius=3,
    minimum_source_box_fraction=0.5,
    competing_joints=2,
    competing_torso_joints=1,
    reference_used=False,
    target_used=False,
    labels_used=False,
    entity_merge=False,
    new_features=False,
)


from evaluation.ops import points_in_box as inside


def core(m, b):
    (x, y, X, Y) = b
    dx = (X - x) * 0.3
    dy = (Y - y) * 0.3
    (x, y, X, Y) = map(int, [x + dx, y + dy, X - dx, Y - dy])
    (h, w) = m.shape
    (x, y, X, Y) = (max(0, x), max(0, y), min(w, X), min(h, Y))
    return float(m[y:Y, x:X].mean()) if X > x and Y > y else 0.0


def hits(m, points):
    (h, w) = m.shape
    r = POLICY["pixel_radius"]
    out = []
    for x, y in np.rint(points).astype(int):
        out.append(
            bool(
                m[
                    max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)
                ].any()
            )
            if 0 <= x < w and 0 <= y < h
            else False
        )
    return np.array(out)


def region_recovery_iou(a, b):
    return float((a & b).sum() / max(1, int((a | b).sum())))


def ios(a, b):
    return float((a & b).sum() / max(1, min(int(a.sum()), int(b.sum()))))


def region_recovery_bbox(m):
    (y, x) = np.where(m)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def geom_face(o, f):
    kp = np.array(o["pose"])
    return (
        kp.shape == (17, 3)
        and int(((kp[:3, 2] >= 0.5) & inside(kp[:3, :2], f["face_box"], 0.2)).sum())
        >= 2
    )


def infer(base, ledger, outdir, sam_root, face_root):
    spec = dict(model="current", sample_id="current")
    outdir = Path(outdir)
    obs = {o["id"]: copy.deepcopy(o) for o in ledger["observations"]}
    byframe = collections.defaultdict(list)
    for o in obs.values():
        byframe[o["frame"]].append(o)
    owner = {
        **base["body_observation_to_entity"],
        **base.get("secondary_observation_to_entity", {}),
    }
    faces = {}
    ff = collections.defaultdict(list)
    assert ledger["schema"] == "current_person_observations_v2"
    for fid, raw in ledger["faces"].items():
        if raw["attachment_status"] != "attached":
            continue
        f = copy.deepcopy(raw)
        oid = str(f["body_observation_id"])
        assert oid in obs and owner[oid] == f["entity"]
        f["body_observation_id"] = oid
        faces[fid] = f
        ff[f["frame"]].append(f)
    samroot = Path(sam_root)
    raw_faces_path = Path(face_root) / "face_assignments.json"
    raw_faces = read(raw_faces_path)
    purity_faces = collections.defaultdict(list)
    for fr in raw_faces["assignments"]:
        for j, box in enumerate(fr["face_boxes"]):
            b = list(map(float, box[:4]))
            if min(b[2] - b[0], b[3] - b[1]) >= 8:
                purity_faces[int(fr["frame"])].append(
                    dict(
                        face_id=f"rawface:{fr['frame']}:{j}",
                        face_box=b,
                        source="original_SCRFD_face_boxes",
                    )
                )
    for fr, fs in ff.items():
        for f in fs:
            if not any(
                (box_ios(f["face_box"], q["face_box"]) >= 0.5 for q in purity_faces[fr])
            ):
                purity_faces[fr].append(f)
    regions = Regions(ledger["source_root"])
    result = copy.deepcopy(base)
    trials = []
    changes = []
    stats = collections.Counter()
    cache_sources = {}
    rawcache = {}
    raw_run_checks = {}
    unresolved = []

    def raw_masks(frame):
        if frame in rawcache:
            return rawcache[frame]
        raw = []
        for direction in ["forward", "backward"]:
            runp = samroot / direction / "RUN.json"
            if str(runp) not in raw_run_checks:
                receipt = read(runp) if runp.exists() else {}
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
            overlap = region_recovery_iou(a[0]["mask"], b[0]["mask"])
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
        if any((region_recovery_iou(best[1], x[1]) < 0.8 for x in pairs[1:])):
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

    for frame, oo in sorted(byframe.items()):
        facebybody = collections.defaultdict(list)
        for f in ff[frame]:
            facebybody[f["body_observation_id"]].append(f)
        candidates = []
        for o in oo:
            own = facebybody[o["id"]]
            if len(own) != 1 or not geom_face(o, own[0]):
                matches = [
                    f
                    for f in ff[frame]
                    if geom_face(o, f) and f["body_observation_id"] != o["id"]
                ]
                contained = [
                    f
                    for f in ff[frame]
                    if inside(
                        np.array(
                            [
                                [
                                    (f["face_box"][0] + f["face_box"][2]) / 2,
                                    (f["face_box"][1] + f["face_box"][3]) / 2,
                                ]
                            ]
                        ),
                        o["box"],
                    ).all()
                ]
                if matches and any(
                    (
                        box_ios(a["face_box"], b["face_box"]) < 0.1
                        for (a, b) in itertools.combinations(contained, 2)
                    )
                ):
                    unresolved.append(
                        dict(
                            observation=o["id"],
                            frame=frame,
                            entity=owner.get(o["id"]),
                            reason="head_matches_face_owned_by_other_observation_and_box_contains_distinct_faces",
                            matched_faces=[f["face_id"] for f in matches],
                            independent_face_attachments=[
                                dict(
                                    face=f["face_id"],
                                    observation=f["body_observation_id"],
                                )
                                for f in matches
                            ],
                            owner_changed=False,
                            alias_confirmed=False,
                        )
                    )
                continue
            foreign = []
            for f in ff[frame]:
                if (
                    f["face_id"] == own[0]["face_id"]
                    or box_ios(own[0]["face_box"], f["face_box"]) >= 0.1
                ):
                    continue
                center = np.array(
                    [
                        [
                            (f["face_box"][0] + f["face_box"][2]) / 2,
                            (f["face_box"][1] + f["face_box"][3]) / 2,
                        ]
                    ]
                )
                if inside(center, o["box"]).all() and geom_face(
                    obs[f["body_observation_id"]], f
                ):
                    foreign.append(f)
            if foreign:
                candidates.append((o, own[0], foreign))
        if not candidates:
            continue
        rc = {}

        def get(o, f):
            key = (o["id"], f["face_id"])
            if key not in rc:
                rc[key] = region_for(o, f, purity_faces[frame])
            return rc[key]

        for o, own, foreign in candidates:
            stats["mixed_bbox_candidates"] += 1
            (m, ma) = get(o, own)
            trial = dict(
                observation=o["id"],
                frame=frame,
                entity=owner[o["id"]],
                own_face=own["face_id"],
                foreign_faces=[f["face_id"] for f in foreign],
                target_region=ma,
                rejections=[],
                accepted=False,
            )
            if m is None:
                trial["rejections"].append(ma["reason"])
                trials.append(trial)
                continue
            kp = np.array(o["pose"])
            supported = hits(m, kp[:, :2])
            competing = []
            claimed = set()
            conflicts = []
            for f in foreign:
                other = obs[f["body_observation_id"]]
                (nm, na) = get(other, f)
                if nm is None:
                    competing.append(
                        dict(
                            observation=other["id"],
                            face=f["face_id"],
                            accepted=False,
                            region_evidence=na,
                        )
                    )
                    continue
                overlap = ios(m, nm)
                foreign_excludes_own = core(nm, own["face_box"])
                jj = [
                    j
                    for j in range(17)
                    if kp[j, 2] >= 0.5
                    and (not supported[j])
                    and hits(nm, kp[j : j + 1, :2])[0]
                ]
                entry = dict(
                    observation=other["id"],
                    entity=owner[other["id"]],
                    face=f["face_id"],
                    accepted=overlap <= 0.1 and foreign_excludes_own <= 0.05,
                    mask_overlap=overlap,
                    target_face_capture=foreign_excludes_own,
                    claimed_target_joints=jj,
                    region_evidence=na,
                )
                competing.append(entry)
                if entry["accepted"]:
                    claimed.update(jj)
                else:
                    conflicts.append(entry)
            trial.update(
                competing_regions=competing,
                claimed_joints=sorted(claimed),
                own_mask_supported_joints=np.where(supported)[0].tolist(),
            )
            if conflicts:
                trial["rejections"].append("independently_owned_regions_overlap")
            if len(claimed) < 2 or len(claimed & {5, 6, 11, 12}) < 1:
                trial["rejections"].append(
                    "insufficient_independent_foreign_body_ownership"
                )
            if trial["rejections"]:
                trials.append(trial)
                continue
            box = region_recovery_bbox(m)
            dest = (
                outdir
                / "masks"
                / spec["model"]
                / spec["sample_id"]
                / (o["id"].replace(":", "_") + ".npz")
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            (x, y, X, Y) = box
            np.savez_compressed(dest, m0=np.packbits(m[y:Y, x:X], axis=1))
            mp_sha = sha(dest)
            effective = np.array(o["pose"]).copy()
            previous_pose = base.get("observation_pose_overrides", {}).get(o["id"])
            invalid = sorted(
                claimed
                | set(
                    previous_pose.get("invalid_joint_indices", [])
                    if previous_pose
                    else []
                )
            )
            effective[invalid, 2] = 0.0
            assert np.all(effective[invalid, 2] == 0.0) and np.array_equal(
                effective[:, :2], np.array(o["pose"])[:, :2]
            )
            region = dict(
                frame=frame,
                observation_id=o["source_id"],
                crop_box=box,
                mask_file=str(dest),
                mask_sha256=mp_sha,
                mask_index=0,
                mask_space="crop",
                mask_shape=[Y - y, X - x],
                mask_source=dict(
                    method="intersection_of_real_forward_backward_SAM_observations",
                    source_masks=ma["sources"],
                ),
                role=o["role"],
            )
            evidence = dict(
                source_frame=frame,
                video_sha256=ledger["video_sha256"],
                independent_owned_face=own["face_id"],
                own_face_owner=own["entity"],
                bidirectional_iou=ma["bidirectional_iou"],
                raw_source_masks=ma["sources"],
                competing_visible_body_regions=competing,
                invalid_joint_indices=invalid,
                unconfirmed_visible_joint_indices=[
                    j
                    for j in range(17)
                    if kp[j, 2] >= 0.5 and (not supported[j]) and (j not in claimed)
                ],
                feature_status="needs_refresh",
                feature_available=False,
                previous_feature_not_reused=True,
                body_hidden_extent_not_inferred=True,
            )
            result.setdefault("observation_region_overrides", {})[o["id"]] = dict(
                region=region,
                source_box=o["raw_box"],
                previous_override=base.get("observation_region_overrides", {}).get(
                    o["id"]
                ),
                evidence=evidence,
                reason="restore_real_visible_region_despite_pose_joints_owned_by_independent_foreground_person",
            )
            result.setdefault("observation_box_overrides", {})[o["id"]] = dict(
                effective_box=box,
                source_box=o["raw_box"],
                previous_override=base.get("observation_box_overrides", {}).get(
                    o["id"]
                ),
                reason="Bounding rectangle of actual visible pixels; may enclose an occluder between visible components.",
                region_mask_file=str(dest),
                region_mask_sha256=mp_sha,
                source_frame=frame,
                manually_specified=False,
            )
            result.setdefault("observation_pose_overrides", {})[o["id"]] = dict(
                observation_id=o["source_id"],
                invalid_joint_indices=invalid,
                original_keypoints=o["raw_pose"],
                previous_effective_keypoints=o["pose"],
                effective_keypoints=effective.tolist(),
                previous_override=previous_pose,
                reason="visible_joints_supported_by_independently_face_owned_competing_region_not_current_person_region",
                evidence=evidence,
                raw_pose_preserved=True,
                region_mask_file=str(dest),
                region_mask_sha256=mp_sha,
            )
            trial.update(
                accepted=True, output_region=region, invalid_joint_indices=invalid
            )
            changes.append(
                dict(
                    observation=o["id"],
                    frame=frame,
                    entity=owner[o["id"]],
                    own_face=own["face_id"],
                    invalid_joint_indices=invalid,
                    old_box=o["box"],
                    new_box=box,
                    feature_status="needs_refresh",
                )
            )
            trials.append(trial)
        rawcache.clear()
    for k in [
        "entities",
        "body_observation_to_entity",
        "secondary_observation_to_entity",
        "secondary_unresolved",
        "face_node_to_entities",
        "face_owner_overrides",
        "face_body_attachments",
        "additional_face_observations",
        "count",
        "N_main",
        "N_all",
    ]:
        assert result.get(k) == base.get(k), k
    result["frame_local_unresolved_ownership"] = (
        copy.deepcopy(base.get("frame_local_unresolved_ownership", [])) + unresolved
    )
    result["version"] = "visible-ownership"
    result["maintenance_visible_ownership"] = dict(
        policy=POLICY,
        changes=changes,
        scope_recompute_required=True,
        features_need_refresh=bool(changes),
        owners_changed=False,
        raw_observations_preserved=True,
    )
    return (
        result,
        dict(
            policy=POLICY,
            trials=trials,
            changes=changes,
            stats=dict(stats),
            unresolved_ownership=unresolved,
            raw_mask_source_hashes=cache_sources,
            raw_sam_run_checks=raw_run_checks,
            raw_face_source=dict(
                path=str(raw_faces_path),
                sha256=sha(raw_faces_path),
                unassigned_raw_faces_used_for_purity_only=True,
            ),
        ),
    )


from evaluation.models import full_precision


def automatic_regions_read(p):
    return json.loads(Path(p).read_text())


def dump(p, x):
    p = Path(p)
    payload = json.dumps(x, allow_nan=False)
    p.parent.mkdir(parents=True, exist_ok=True)
    (fd, name) = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        os.replace(name, p)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def head(ob):
    k = np.asarray(ob["raw_pose"])[:3]
    return k[:, :2] if np.all(k[:, 2] >= 0.5) else None


def automatic_regions_support(mask, pts):
    if pts is None or not len(pts):
        return 0.0
    a = np.asarray(pts).round().astype(int)
    a[:, 0] = a[:, 0].clip(0, mask.shape[1] - 1)
    a[:, 1] = a[:, 1].clip(0, mask.shape[0] - 1)
    return float(mask[a[:, 1], a[:, 0]].mean())


def automatic_regions_iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def consecutive(fs):
    return bool(fs) and all((b == a + 1 for (a, b) in zip(fs, fs[1:])))


def longest(fs):
    best = run = 0
    prev = None
    for f in sorted(set(fs)):
        run = run + 1 if prev is not None and f == prev + 1 else 1
        best = max(best, run)
        prev = f
    return best


def build_regions(original, item, source, faces, cuts, destination, native, ledger):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    obs = copy.deepcopy(original)
    by = {r["id"]: r for r in ledger["observations"]}
    byframe = defaultdict(list)
    for r in ledger["observations"]:
        byframe[r["frame"]].append(r)
    people = {p["person_id"]: p for p in obs["persons"]}
    recovered = {}
    diagnostics = []
    collisions = {}
    for pid, p in people.items():
        p["source_person_id"] = pid
        p["source_interval"] = [0, obs["frame_count"]]
        p["frame_sources"] = {
            str(f): [
                dict(
                    person=pid,
                    source_person=pid,
                    bbox=copy.deepcopy(b),
                    observation_id=p.get("observation_ids", {}).get(str(f)),
                )
            ]
            for (f, b) in p["frames"].items()
        }
        if p.get("region_kind", "legacy_ledger") != "legacy_ledger":
            continue
        for f, oid in p.get("observation_ids", {}).items():
            f = int(f)
            ob = by[oid]
            if ob["visible_region"] is not None:
                continue
            h = head(ob)
            row = dict(
                model=item["model"],
                sample_id=item["sample_id"],
                person=pid,
                frame=f,
                source_observation=oid,
                status="insufficient_head_evidence",
            )
            diagnostics.append(row)
            if h is None:
                continue
            candidates = []
            for mask, origin in native.at(f):
                if automatic_regions_support(mask, h) < 2 / 3:
                    continue
                rival = False
                for other in byframe[f]:
                    oh = head(other)
                    if oh is None:
                        continue
                    scale = max(
                        np.linalg.norm(h[1] - h[2]), np.linalg.norm(oh[1] - oh[2]), 1.0
                    )
                    if (
                        np.linalg.norm(h.mean(0) - oh.mean(0)) / scale > 1
                        and automatic_regions_support(mask, oh) >= 2 / 3
                    ):
                        rival = True
                        break
                if not rival:
                    candidates.append(
                        (
                            automatic_regions_support(mask, h),
                            -int(mask.sum()),
                            mask,
                            origin,
                        )
                    )
            if not candidates:
                row["status"] = "no_isolated_head_mask"
                continue
            candidates.sort(key=lambda r: (r[0], r[1]), reverse=True)
            best = candidates[0]
            if min((automatic_regions_iou(best[2], c[2]) for c in candidates)) < 0.8:
                row["status"] = "ambiguous_masks"
                continue
            path = dest / "recovery" / f"P{pid}_f{f}.npz"
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, mask=best[2])
            row.update(status="candidate_recovered", region=str(path), source=best[3])
            recovered[pid, f] = (row, best[2])
            rivals = []
            for q in people.values():
                if q["person_id"] == pid or str(f) not in q["frames"]:
                    continue
                loaded = source.get(q["person_id"], f)
                if loaded is None:
                    continue
                (other, b) = loaded
                (x, y, X, Y) = map(int, b)
                inter = int((best[2][y:Y, x:X] & other).sum())
                score = inter / max(1, int(best[2].sum()) + int(other.sum()) - inter)
                if score >= 0.8:
                    rivals.append(dict(person=q["person_id"], iou=score))
            collisions[pid, f] = rivals
    aliases = []
    partial = []
    for pid, p in list(people.items()):
        if p.get("region_kind", "legacy_ledger") != "legacy_ledger":
            continue
        if any(
            (
                by[o]["visible_region"] is not None
                for o in p.get("observation_ids", {}).values()
            )
        ):
            continue
        fs = sorted(map(int, p["frames"]))
        targets = defaultdict(list)
        ambiguous = []
        if not fs or any((fs[0] <= c <= fs[-1] for c in cuts)):
            continue
        for f in fs:
            h = head(by[p["observation_ids"][str(f)]])
            if h is None:
                continue
            matched = []
            for qid, q in people.items():
                if qid == pid or str(f) not in q.get("observation_ids", {}):
                    continue
                oh = head(by[q["observation_ids"][str(f)]])
                if oh is None:
                    continue
                scale = max(
                    np.linalg.norm(h[1] - h[2]), np.linalg.norm(oh[1] - oh[2]), 1.0
                )
                if np.linalg.norm(h.mean(0) - oh.mean(0)) / scale <= 1:
                    matched.append(qid)
            if len(matched) > 1:
                ambiguous.append(f)
            elif matched:
                targets[matched[0]].append(f)
        if (
            len(targets) != 1
            or ambiguous
            or (not all(((pid, f) in recovered for f in fs)))
        ):
            continue
        target = next(iter(targets))
        if longest(targets[target]) < 3 or target not in people:
            continue
        tf = {int(r["frame"]): r for r in faces.get(str(target), [])}
        conflicts = []
        for face in faces.get(str(pid), []):
            other = tf.get(int(face["frame"]))
            if other is None:
                continue
            (a, b) = (face["face_box"], other["face_box"])
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                0, min(a[3], b[3]) - max(a[1], b[1])
            )
            u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if inter / max(1, u) < 0.8:
                conflicts.append(face["frame"])
        if conflicts or {
            r["person"] for f in fs for r in collisions.get((pid, f), [])
        } != {target}:
            continue
        if (
            not consecutive(fs)
            or len(fs) < 2
            or min(
                (
                    automatic_regions_iou(recovered[pid, a][1], recovered[pid, b][1])
                    for (a, b) in zip(fs, fs[1:])
                )
            )
            < 0.5
        ):
            continue
        q = people[target]
        for f in fs:
            k = str(f)
            if k in q["frames"]:
                q["frame_sources"][k].extend(p["frame_sources"][k])
            else:
                (row, mask) = recovered[pid, f]
                (ys, xs) = np.where(mask)
                q["frames"][k] = [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() + 1),
                    int(ys.max() + 1),
                ]
                q["frame_sources"][k] = p["frame_sources"][k]
                q.setdefault("recovered_region_paths", {})[k] = row["region"]
                q.setdefault("observation_ids", {})[k] = p["observation_ids"][k]
        aliases.append(dict(source=pid, target=target))
        del people[pid]
    for pid, p in list(people.items()):
        if p.get("region_kind", "legacy_ledger") != "legacy_ledger" or any(
            (
                by[o]["visible_region"] is not None
                for o in p.get("observation_ids", {}).values()
            )
        ):
            continue
        fs = sorted(map(int, p["frames"]))
        partners = []
        if len(fs) < 3 or not consecutive(fs):
            continue
        for f in fs:
            pose = np.asarray(by[p["observation_ids"][str(f)]]["raw_pose"])
            pts = pose[pose[:, 2] >= 0.3, :2]
            matches = [
                (mask, origin)
                for (mask, origin) in native.at(f)
                if len(pts) >= 3 and automatic_regions_support(mask, pts) >= 0.75
            ]
            if len(matches) != 2 or {o["direction"] for (a, o) in matches} != {
                "forward",
                "backward",
            }:
                break
            qs = []
            for qid, q in people.items():
                if qid == pid or str(f) not in q.get("observation_ids", {}):
                    continue
                op = np.asarray(by[q["observation_ids"][str(f)]]["raw_pose"])
                op = op[op[:, 2] >= 0.3, :2]
                if (
                    len(op) >= 3
                    and automatic_regions_support(matches[0][0], op) >= 0.75
                ):
                    qs.append(qid)
            if len(qs) != 1:
                break
            partners.append(qs[0])
        if len(partners) != len(fs) or len(set(partners)) != 1:
            continue
        target = partners[0]
        q = people[target]
        allfs = sorted(map(int, q["frames"]))
        if not set(fs) <= set(allfs) or not consecutive(allfs):
            continue
        masks = {}
        ious = []
        for f in allfs:
            pair = native.at(f)
            if len(pair) != 2 or {o["direction"] for (a, o) in pair} != {
                "forward",
                "backward",
            }:
                break
            score = automatic_regions_iou(pair[0][0], pair[1][0])
            if score < 0.95:
                break
            masks[f] = pair[0][0]
            ious.append(score)
        if len(masks) != len(allfs):
            continue
        if any(
            (
                int(other) not in [pid, target]
                and any((int(r["frame"]) in masks for r in rr))
                for (other, rr) in faces.items()
            )
        ):
            continue
        for f, mask in masks.items():
            path = dest / "partial" / f"P{target}_f{f}.npz"
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, mask=mask)
            (ys, xs) = np.where(mask)
            q["frames"][str(f)] = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max() + 1),
                int(ys.max() + 1),
            ]
            q.setdefault("recovered_region_paths", {})[str(f)] = str(path)
        for f, rs in p["frame_sources"].items():
            q["frame_sources"][f].extend(rs)
        del people[pid]
        partial.append(dict(source=pid, target=target, minimum_iou=min(ious)))
    obs["persons"] = list(people.values())
    obs["person_count"] = len(people)
    obs["candidate_version"] = "track-RC1-auto"
    obs["aliases"] = aliases
    obs["partial_aliases"] = partial
    accepted = [
        dict(row, collisions=[])
        for ((pid, f), (row, mask)) in recovered.items()
        if not collisions.get((pid, f))
    ]
    before = {
        (p["person_id"], str(f), tuple(b))
        for p in original["persons"]
        for (f, b) in p["frames"].items()
    }
    after = [
        (r["source_person"], f, tuple(r["bbox"]))
        for p in obs["persons"]
        for (f, rs) in p["frame_sources"].items()
        for r in rs
    ]
    if len(after) != len(before) or set(after) != before:
        raise ValueError("Observation conservation failed")
    dump(
        dest / "REGION_REPORT.json",
        dict(
            aliases=aliases,
            partial_aliases=partial,
            recovery=diagnostics,
            accepted=accepted,
        ),
    )
    dump(dest / "observations.json", obs)
    return (obs, accepted)


@full_precision
def extract(item, original, obs, source, accepted, faces, cuts, models, destination):
    from evaluation.measurements import garment as G

    base = RecoveredRegions(source, accepted)
    base.h = source.h
    base.w = source.w
    regions = CanonicalRegions(base, obs, original)
    fm = {(int(p), int(r["frame"])): r for (p, rs) in faces.items() for r in rs}
    scheduled = {}
    receipts = []
    people = {p["person_id"]: p for p in obs["persons"]}

    def support(pid, parent, f):
        loaded = regions.get(pid, f)
        if loaded is None:
            raise ValueError("Declared garment region unavailable")
        (mask, mb) = loaded
        p = people[pid]
        box = p["frames"][str(f)]
        if (parent, f) in base.rows or str(f) in p.get("recovered_region_paths", {}):
            (yy, xx) = np.where(mask)
            if not len(xx):
                return 0.0
            box = [
                int(xx.min() + mb[0]),
                int(yy.min() + mb[1]),
                int(xx.max() + mb[0] + 1),
                int(yy.max() + mb[1] + 1),
            ]
        (h, w) = (source.h, source.w)
        (x, y, X, Y) = G.S05._clip_box(box, w, h)
        sub = np.zeros((Y - y, X - x), bool)
        (mx, my, mr, md) = map(int, mb)
        (l, t, r, b) = (max(x, mx), max(y, my), min(X, mr), min(Y, md))
        if l < r and t < b:
            sub[t - y : b - y, l - x : r - x] = mask[t - my : b - my, l - mx : r - mx]
        (_, pad) = G.S05.letterbox_body(
            np.zeros((Y - y, X - x, 3), np.uint8), size=models["dino"].size
        )
        sm = G.letterbox_mask(sub, models["dino"].size, pad)
        weights = G.garment_weights(
            models["dino"].size,
            models["dino"].grid,
            pad,
            G.face_box_in_crop(fm[parent, f]["face_box"], [x, y, X, Y]),
            sm,
        )
        return float(weights.sum())

    availability = []
    for p in obs["persons"]:
        pid = p["person_id"]
        avail = {}
        for parent, f in sorted(source_pairs(p)):
            if (parent, f) not in fm or not declared_region(regions, pid, f):
                continue
            if f in avail:
                raise ValueError("Multiple simultaneous faces for canonical entity")
            avail[f] = parent
        candidates = [dict(track=parent, frame=f) for (f, parent) in avail.items()]
        (selected, receipt) = budget_clothing([p], candidates, cuts, 16)
        receipts += receipt
        chosen = [row["frame"] for row in selected]
        weights = {f: support(pid, avail[f], f) for f in chosen}
        valid = [f for f in chosen if weights[f] > 0]
        invalid = [f for f in chosen if weights[f] <= 0]
        replacements = []
        for missing in invalid:
            for f in sorted(
                set(avail) - set(chosen) - set(valid),
                key=lambda f: (abs(f - missing), f),
            ):
                if f not in weights:
                    weights[f] = support(pid, avail[f], f)
                if weights[f] > 0:
                    valid.append(f)
                    replacements.append(
                        dict(original_frame=missing, replacement_frame=f)
                    )
                    break
        availability.append(
            dict(
                person=pid,
                original_frames=chosen,
                selected_frames=sorted(valid),
                excluded_empty_roi=invalid,
                replacements=replacements,
                support=weights,
                status=(
                    "unobservable_garment_all_available_face_frames"
                    if chosen and (not valid)
                    else "valid"
                ),
                technical_failure=False,
            )
        )
        for f in sorted(valid):
            scheduled.setdefault(f, []).append((pid, avail[f]))

    def requests():
        cap = cv2.VideoCapture(obs["video"])
        f = 0
        try:
            while True:
                (ok, im) = cap.read()
                if not ok:
                    break
                for pid, parent in scheduled.get(f, []):
                    loaded = regions.get(pid, f)
                    if loaded is None:
                        raise ValueError("Selected region unavailable")
                    (mask, mb) = loaded
                    p = people[pid]
                    box = p["frames"][str(f)]
                    if (parent, f) in base.rows or str(f) in p.get(
                        "recovered_region_paths", {}
                    ):
                        (yy, xx) = np.where(mask)
                        box = [
                            int(xx.min() + mb[0]),
                            int(yy.min() + mb[1]),
                            int(xx.max() + mb[0] + 1),
                            int(yy.max() + mb[1] + 1),
                        ]
                    (x0, y0, x1, y1) = G.S05._clip_box(box, im.shape[1], im.shape[0])
                    crop = im[y0:y1, x0:x1]
                    sub = np.zeros(crop.shape[:2], bool)
                    (mx, my, mr, md) = map(int, mb)
                    (l, t, r, b) = (max(x0, mx), max(y0, my), min(x1, mr), min(y1, md))
                    if l < r and t < b:
                        sub[t - y0 : b - y0, l - x0 : r - x0] = mask[
                            t - my : b - my, l - mx : r - mx
                        ]
                    yield (
                        dict(
                            track=parent,
                            canonical_person=pid,
                            frame=f,
                            crop_box=list(map(float, box)),
                        ),
                        (
                            crop,
                            G.face_box_in_crop(
                                fm[parent, f]["face_box"], [x0, y0, x1, y1]
                            ),
                            sub,
                        ),
                    )
                f += 1
            if f != obs["frame_count"]:
                raise ValueError("Incomplete video decode")
        finally:
            cap.release()

    def encode(batch):
        with contextlib.redirect_stdout(sys.stderr):
            return G.encode_batch(batch, models["dino"])

    records = []
    errors = []
    start = time.monotonic()
    for meta, v in encode_stream(requests(), encode, 8):
        if v is None:
            errors.append(dict(**meta, error="descriptor_unavailable"))
            continue
        if not np.isfinite(v).all():
            raise ValueError("Invalid descriptor")
        records.append(dict(**meta, descriptor=v.tolist()))
    result = dict(
        records=records,
        failures=errors,
        schedules=receipts,
        availability=availability,
        evidence_policy="same_entity_nonempty_garment_recovery_v1",
        seconds=time.monotonic() - start,
    )
    dump(destination, result)
    if errors:
        raise ValueError("Selected clothing extraction failed; see evidence receipt")
    return records


def apply_heads(observations, metadata, tracking, core_probe, fresh_root, output):
    dst = Path(output)
    dst.mkdir(parents=True, exist_ok=False)
    o = copy.deepcopy(observations)
    meta = copy.deepcopy(metadata)
    routes = core_probe["routes"]
    people = {p["person_id"]: p for p in o["persons"]}
    o["before_fresh_head_archive"] = copy.deepcopy(o["persons"])
    applied = []
    with np.load(o["candidate_region_bundle"]) as z:
        packed = list(z["packed"])
        shape = z["shape"].copy()
    for rt in routes:
        (source, target, f) = (rt["source"], rt["target"], str(rt["frame"]))
        if (
            source == target
            or source not in people
            or target not in people
            or (f not in people[source]["frames"])
        ):
            continue
        fresh = tracking["tracks"]
        t = next((t for t in fresh if t["id"] == rt["fresh_track"]))
        i = t["sources"][f]
        with np.load(Path(fresh_root) / f"f{f}.npz") as z:
            ms = np.unpackbits(z["packed"], axis=-1)[:, :, : int(z["shape"][2])].astype(
                bool
            )
        area = ms.sum(axis=(1, 2))
        order = np.argsort(area)
        covered = np.zeros(ms.shape[1:], bool)
        for j in order:
            if j == i:
                mask = ms[j] & ~covered
                break
            covered |= ms[j]
        (yy, xx) = np.where(mask)
        if not len(xx):
            continue
        bbox = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
        key = f"{target}/{f}"
        if key not in meta["index"]:
            meta["index"][key] = dict(
                row=len(packed),
                box=bbox,
                disputed_pixels=0,
                source_fresh=dict(frame=int(f), index=i, track=t["id"]),
            )
            packed.append(np.packbits(mask, axis=1))
            (cs, _) = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            meta["contours"][key] = [
                cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist()
                for c in cs
                if cv2.contourArea(c) >= 4
            ]
            people[target]["frames"][f] = bbox
            people[target].setdefault("frame_sources", {})[f] = [
                dict(
                    source_person=source,
                    bbox=people[source]["frames"][f],
                    fresh_mask=str(Path(fresh_root) / f"f{f}.npz"),
                    fresh_index=i,
                )
            ]
        del people[source]["frames"][f]
        people[source].get("observation_ids", {}).pop(f, None)
        people[source].get("frame_sources", {}).pop(f, None)
        applied.append(rt)
    o["persons"] = [p for p in people.values() if p["frames"]]
    o["person_count"] = len(o["persons"])
    o["candidate_version"] = "track-frame-owner-candidate6"
    o["candidate_region_index"] = meta["index"]
    if applied:
        np.savez_compressed(dst / "regions.npz", packed=np.stack(packed), shape=shape)
        o["candidate_region_bundle"] = str(dst / "regions.npz")
    fresh_install_save(dst / "observations.json", o)
    fresh_install_save(dst / "REGIONS.json", meta)
    fresh_install_save(dst / "FRESH_ROUTES.json", applied)
    return (o, meta)


def build_partition(
    observations,
    metadata,
    tracking,
    core_probe,
    routing,
    ledger,
    corroborated,
    fresh_root,
    output,
):
    dst = Path(output)
    dst.mkdir(parents=True, exist_ok=False)
    o = copy.deepcopy(observations)
    meta = copy.deepcopy(metadata)
    people = {p["person_id"]: p for p in o["persons"]}
    added = []
    dense = False
    packed = None
    shape = None

    def install(pid, f, mask, source):
        nonlocal packed, shape
        if packed is None:
            with np.load(o["candidate_region_bundle"]) as z:
                packed = list(z["packed"])
                shape = z["shape"].copy()
        (yy, xx) = np.where(mask)
        if not len(xx):
            raise ValueError("Empty fresh region")
        b = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
        key = f"{pid}/{f}"
        rec = dict(row=len(packed), box=b, disputed_pixels=0, source_fresh=source)
        packed.append(np.packbits(mask, axis=1))
        meta["index"][key] = rec
        (cs, _) = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        meta["contours"][key] = [
            cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist()
            for c in cs
            if cv2.contourArea(c) >= 4
        ]
        people[pid]["frames"][str(f)] = b
        people[pid].setdefault("frame_sources", {})[str(f)] = [
            dict(fresh_mask=str(Path(fresh_root) / f"f{f}.npz"), **source)
        ]

    if tracking is not None:
        tr = tracking["tracks"]
        cp = core_probe
        anchors = {int(k): v for (k, v) in cp["anchors"].items()}
        cores = set(routing["cores"].values())
        l = ledger
        by = {x["id"]: x for x in l["observations"]}
        residual = [p for (pid, p) in people.items() if pid not in cores]
        no_separate_face = all(
            (
                not by.get(oid, {}).get("face_ids")
                for p in residual
                for oid in p.get("observation_ids", {}).values()
            )
        )

        def boundary_complete(t):
            fs = sorted(map(int, t["frames"]))
            (h, w) = (l["height"], l["width"])

            def edge(b):
                return b[0] <= 3 or b[1] <= 3 or b[2] >= w - 3 or (b[3] >= h - 3)

            return (
                fs == list(range(fs[0], fs[-1] + 1))
                and (fs[0] == 0 or edge(t["frames"][str(fs[0])]))
                and (fs[-1] == o["frame_count"] - 1 or edge(t["frames"][str(fs[-1])]))
            )

        dense = (
            bool(residual)
            and len(anchors) == len(tr)
            and (set(anchors.values()) == cores)
            and (len(set(anchors.values())) == len(anchors))
            and all((boundary_complete(t) for t in tr))
            and no_separate_face
        )
        if dense:
            o["dense_partition_archive"] = copy.deepcopy(o["persons"])
            people = {
                pid: copy.deepcopy(p) for (pid, p) in people.items() if pid in cores
            }
            for p in people.values():
                p["frames"] = {}
                p["frame_sources"] = {}
                p["observation_ids"] = {}
            for f in range(o["frame_count"]):
                ds = fresh_probes_detect(fresh_root, f)
                for t in tr:
                    if str(f) not in t["sources"]:
                        continue
                    install(
                        anchors[t["id"]],
                        f,
                        ds[t["sources"][str(f)]],
                        dict(
                            frame=f,
                            index=t["sources"][str(f)],
                            track=t["id"],
                            basis="complete_bijective_video_partition",
                        ),
                    )
        new = corroborated
        for a in new:
            if not a["accepted"]:
                continue
            t = next((x for x in tr if x["id"] == a["track"]))
            pid = max(people, default=-1) + 1
            people[pid] = dict(
                person_id=pid,
                frames={},
                frame_sources={},
                observation_ids={},
                region_kind="fresh_sam31_track",
                new_track_evidence=a,
            )
            for f, i in t["sources"].items():
                install(
                    pid,
                    int(f),
                    fresh_probes_detect(fresh_root, int(f))[i],
                    dict(
                        frame=int(f),
                        index=i,
                        track=t["id"],
                        basis="independent_corroborated_video_track",
                    ),
                )
            added.append(dict(person=pid, track=t["id"], evidence=a))
    sizes = sorted(
        [
            (float(np.median([b[3] - b[1] for b in p["frames"].values()])), pid)
            for (pid, p) in people.items()
        ],
        reverse=True,
    )
    bgs = []
    for i in range(2, len(sizes) - 1):
        if sizes[i][0] / max(1, sizes[i + 1][0]) < 4:
            continue
        major = [pid for (_, pid) in sizes[: i + 1]]
        for size, pid in sizes[i + 1 :]:
            p = people[pid]
            if (
                len(p["frames"]) < 5
                or np.quantile([b[3] - b[1] for b in p["frames"].values()], 0.95)
                > sizes[i][0] / 4
            ):
                continue
            supported = total = 0
            for f, b in p["frames"].items():
                bs = [people[q]["frames"][f] for q in major if f in people[q]["frames"]]
                if len(bs) < 3:
                    continue
                total += 1
                supported += b[3] < np.median([(a[1] + a[3]) / 2 for a in bs])
            if total >= 5 and supported / total >= 0.8:
                bgs.append(
                    dict(
                        person=pid,
                        major=major,
                        coobserved=total,
                        far_plane=int(supported),
                        scale_gap=sizes[i][0] / max(1, size),
                    )
                )
        break
    bgids = {x["person"] for x in bgs}
    for pid, p in people.items():
        p["role"] = "background" if pid in bgids else "main"
    o["before_region_repair_archive"] = copy.deepcopy(o["persons"])
    o["persons"] = list(people.values())
    o["person_count"] = len(people) - len(bgids)
    o["all_person_count"] = len(people)
    o["candidate_version"] = "track-frame-owner-candidate7"
    o["candidate_region_index"] = meta["index"]
    if packed is not None:
        np.savez_compressed(dst / "regions.npz", packed=np.stack(packed), shape=shape)
        o["candidate_region_bundle"] = str(dst / "regions.npz")
    proof = dict(added=added, dense_partition=dense, background=bgs)
    fresh_install_save(dst / "observations.json", o)
    fresh_install_save(dst / "REGIONS.json", meta)
    fresh_install_save(dst / "REPAIR.json", proof)
    return (o, meta, proof)


def finalize(observations, metadata, repair, mixed, output):
    dst = Path(output)
    dst.mkdir(parents=True, exist_ok=False)
    o = copy.deepcopy(observations)
    before = copy.deepcopy(o["persons"])
    people = {p["person_id"]: p for p in o["persons"]}
    archive = []
    for q in mixed:
        if not q["accepted"]:
            continue
        (pid, f) = (q["source"], str(q["frame"]))
        if pid not in people or f not in people[pid]["frames"]:
            raise ValueError("Invalid observation reference")
        archive.append(
            dict(
                **q,
                bbox=copy.deepcopy(people[pid]["frames"][f]),
                frame_sources=people[pid].get("frame_sources", {}).get(f),
                observation_id=people[pid].get("observation_ids", {}).get(f),
            )
        )
        del people[pid]["frames"][f]
        people[pid].get("frame_sources", {}).pop(f, None)
        people[pid].get("observation_ids", {}).pop(f, None)
    o["before_mixed_region_archive"] = before
    o["mixed_region_archive"] = archive
    o["persons"] = [p for p in people.values() if p["frames"]]
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["all_person_count"] = len(o["persons"])
    o["candidate_version"] = "track-frame-owner-candidate8"
    o["candidate_only_not_formal_metrics"] = True
    expected = {(p["person_id"], int(f)) for p in before for f in p["frames"]}
    retained = {(p["person_id"], int(f)) for p in o["persons"] for f in p["frames"]}
    removed = {(q["source"], q["frame"]) for q in archive}
    if (
        retained & removed
        or retained | removed != expected
        or len(removed) != len(archive)
    ):
        raise ValueError("Mixed-observation conservation failed")
    fresh_install_save(dst / "observations.json", o)
    fresh_install_save(dst / "REGIONS.json", metadata)
    fresh_install_save(dst / "REPAIR.json", dict(repair, mixed=archive))
    return o


def small(a):
    return cv2.resize(
        a.astype(np.uint8), (336, 192), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def fresh_probes_detect(root, frame):
    with np.load(Path(root) / f"f{frame}.npz") as z:
        a = np.unpackbits(z["packed"], axis=-1)[:, :, : int(z["shape"][2])].astype(bool)
    order = np.argsort(a.sum(axis=(1, 2)))
    covered = np.zeros(a.shape[1:], bool)
    out = {}
    for i in order:
        out[int(i)] = a[i] & ~covered
        covered |= a[i]
    return out


def core_probe(observations, metadata, tracking, routing, ledger, fresh_root):
    o = observations
    reg = metadata["index"]
    tr = tracking["tracks"]
    proof = routing
    votes = collections.defaultdict(collections.Counter)
    obsframes = collections.defaultdict(list)
    for t in tr:
        for f, i in t["sources"].items():
            obsframes[int(f)].append((t["id"], i))
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"]
        (h, w) = z["shape"]
        for f, ts in obsframes.items():
            ds = fresh_probes_detect(fresh_root, f)
            natives = {
                int(k.split("/")[0]): small(
                    np.unpackbits(packed[v["row"]], axis=1)[:, :w]
                )
                for (k, v) in reg.items()
                if int(k.split("/")[1]) == f
            }
            for tid, i in ts:
                a = small(ds[i])
                scores = sorted(
                    [
                        ((a & b).sum() / max(1, (a | b).sum()), pid)
                        for (pid, b) in natives.items()
                    ],
                    reverse=True,
                )
                if (
                    scores
                    and scores[0][0] >= 0.5
                    and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.15)
                ):
                    votes[tid][scores[0][1]] += 1
    anchors = {
        t: c.most_common(1)[0][0]
        for (t, c) in votes.items()
        if c.most_common(1)[0][1] >= 3
        and c.most_common(1)[0][1] / sum(c.values()) >= 0.8
    }
    coreids = set(proof["cores"].values())
    by = {x["id"]: x for x in ledger["observations"]}
    routes = []
    for pp in o["persons"]:
        if pp["person_id"] in coreids:
            continue
        for fs in pp["frames"]:
            f = int(fs)
            ob = by.get(pp.get("observation_ids", {}).get(fs))
            if ob is None:
                continue
            pose = np.array(ob["raw_pose"])[:3]
            pts = pose[pose[:, 2] >= 0.5, :2].round().astype(int)
            if len(pts) < 2:
                continue
            ds = fresh_probes_detect(fresh_root, f)
            hits = []
            for tid, i in obsframes[f]:
                if tid not in anchors:
                    continue
                mask = ds[i]
                px = pts.copy()
                px[:, 0] = px[:, 0].clip(0, mask.shape[1] - 1)
                px[:, 1] = px[:, 1].clip(0, mask.shape[0] - 1)
                support = mask[px[:, 1], px[:, 0]].mean()
                hits.append((float(support), anchors[tid], tid))
            hits.sort(reverse=True)
            if hits and hits[0][0] >= 2 / 3 and (len(hits) == 1 or hits[1][0] <= 1 / 3):
                routes.append(
                    dict(
                        source=pp["person_id"],
                        frame=f,
                        target=hits[0][1],
                        fresh_track=hits[0][2],
                        head_support=hits[0][0],
                        basis="fresh_head_region_plus_temporally_anchored_track",
                    )
                )
    return dict(
        anchors=anchors, votes={t: dict(c) for (t, c) in votes.items()}, routes=routes
    )


def new_track_probe(observations, metadata, tracking, core, ledger, fresh_root):
    o = observations
    idx = metadata["index"]
    l = ledger
    faces = {}
    for v in l["faces"].values():
        faces.setdefault(v["frame"], []).append(v["face_box"])
    tr = tracking["tracks"]
    anchors = {str(k): v for (k, v) in core["anchors"].items()}
    rows = []
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"]
        (h, w) = z["shape"]
        for t in tr:
            if str(t["id"]) in anchors or len(t["frames"]) < 3:
                continue
            valid = facehits = 0
            scores = []
            for f, i in t["sources"].items():
                with np.load(Path(fresh_root) / f"f{f}.npz") as zz:
                    ms = np.unpackbits(zz["packed"], axis=-1)[
                        :, :, : int(zz["shape"][2])
                    ].astype(bool)
                order = np.argsort(ms.sum(axis=(1, 2)))
                cover = np.zeros(ms.shape[1:], bool)
                for j in order:
                    if j == i:
                        mask = ms[j] & ~cover
                        break
                    cover |= ms[j]
                a = small(mask)
                overlap = []
                for key, r in idx.items():
                    if key.split("/")[1] != f:
                        continue
                    b = small(np.unpackbits(packed[r["row"]], axis=1)[:, :w])
                    overlap.append((a & b).sum() / max(1, min(a.sum(), b.sum())))
                score = max(overlap, default=1)
                scores.append(score)
                valid += score <= 0.2
                hit = False
                for b in faces.get(int(f), []):
                    (x, y, X, Y) = map(int, b)
                    patch = mask[max(0, y) : min(h, Y), max(0, x) : min(w, X)]
                    if patch.size and patch.mean() >= 0.5:
                        hit = True
                facehits += hit
            row = dict(
                track=t["id"],
                frames=len(t["frames"]),
                independent=int(valid),
                face_frames=int(facehits),
                maximum_overlap=float(max(scores)),
                median_overlap=float(np.median(scores)),
                accepted=bool(valid / len(t["frames"]) >= 0.8 and facehits >= 3),
            )
            rows.append(row)
    return rows


def corroborate(new_rows, tracking, routing, native, fresh_root):
    rows = copy.deepcopy(new_rows)
    tracks = {x["id"]: x for x in tracking["tracks"]}
    for r in rows:
        if r["accepted"] or r["independent"] / r["frames"] < 0.8:
            continue
        hits = []
        t = tracks[r["track"]]
        for f, i in t["sources"].items():
            with np.load(Path(fresh_root) / f"f{f}.npz") as z:
                ms = np.unpackbits(z["packed"], axis=-1)[
                    :, :, : int(z["shape"][2])
                ].astype(bool)
            a = ms[i]
            scores = {"forward": 0.0, "backward": 0.0}
            ids = {}
            for b, meta in native.at(int(f)):
                value = float((a & b).sum() / max(1, (a | b).sum()))
                if value > scores[meta["direction"]]:
                    scores[meta["direction"]] = value
                    ids[meta["direction"]] = meta["mask_id"]
            if min(scores.values()) >= 0.8:
                hits.append(
                    dict(
                        frame=int(f),
                        key=str(ids["forward"]) + ":" + str(ids["backward"]),
                    )
                )
            native.reader.cache.clear()
        r["native_corroboration_frames"] = hits
        known = routing["cores"]
        r["native_existing_cores"] = sorted(
            set((known[x["key"]] for x in hits if x["key"] in known))
        )
        r["accepted"] = len(hits) >= 3 and (not r["native_existing_cores"])
    return rows


def mixed_probe(
    observations, ledger, routing, repair, tracking, core_probe, fresh_root
):
    o = observations
    l = ledger
    by = {x["id"]: x for x in l["observations"]}
    core = set(routing["cores"].values())
    rp = repair
    core |= {x["person"] for x in rp["added"]}
    tr = tracking["tracks"]
    anc = {int(k): v for (k, v) in core_probe["anchors"].items()}
    anc.update({x["track"]: x["person"] for x in rp["added"]})
    rows = []
    for pp in o["persons"]:
        if pp["person_id"] in core:
            continue
        for f, b in pp["frames"].items():
            ob = by.get(pp.get("observation_ids", {}).get(f))
            if ob is None:
                continue
            pose = np.array(ob["raw_pose"])
            pts = pose[pose[:, 2] >= 0.3, :2].round().astype(int)
            hh = pose[:5]
            head = hh[hh[:, 2] >= 0.5, :2].round().astype(int)
            with np.load(Path(fresh_root) / f"f{f}.npz") as z:
                ms = np.unpackbits(z["packed"], axis=-1)[
                    :, :, : int(z["shape"][2])
                ].astype(bool)
            union = np.zeros(ms.shape[1:], bool)
            targets = []
            unknown = []
            (x, y, X, Y) = map(int, b)
            for t in tr:
                if f not in t["sources"]:
                    continue
                mask = ms[t["sources"][f]]
                if t["id"] in anc:
                    union |= mask
                    if (
                        mask[max(0, y) : Y, max(0, x) : X].sum()
                        / max(1, (X - x) * (Y - y))
                        > 0.05
                    ):
                        targets.append(anc[t["id"]])
                elif (
                    mask[max(0, y) : Y, max(0, x) : X].sum() / max(1, (X - x) * (Y - y))
                    > 0.05
                ):
                    unknown.append(t["id"])

            def support(pts):
                if not len(pts):
                    return 0
                pts = pts.copy()
                pts[:, 0] = pts[:, 0].clip(0, union.shape[1] - 1)
                pts[:, 1] = pts[:, 1].clip(0, union.shape[0] - 1)
                return float(union[pts[:, 1], pts[:, 0]].mean())

            (ps, hs) = (support(pts), support(head))
            frac = float(
                union[max(0, y) : Y, max(0, x) : X].sum() / max(1, (X - x) * (Y - y))
            )
            accept = (
                (
                    len(pts) >= 5
                    and ps >= 0.75
                    and (frac >= 0.25)
                    or (len(pts) >= 4 and ps == 1 and (frac >= 0.5))
                )
                and (len(head) < 2 or hs >= 0.75)
                and (not unknown)
            )
            face_owners = []
            uncovered = []
            for face in l["faces"].values():
                if face["frame"] != int(f):
                    continue
                a = face["face_box"]
                cx = (a[0] + a[2]) / 2
                cy = (a[1] + a[3]) / 2
                if not (x <= cx <= X and y <= cy <= Y):
                    continue
                (fx, fy, fX, fY) = map(int, a)
                owned = set()
                for t in tr:
                    if f not in t["sources"] or t["id"] not in anc:
                        continue
                    region = ms[t["sources"][f]][
                        max(0, fy) : min(ms.shape[1], fY),
                        max(0, fx) : min(ms.shape[2], fX),
                    ]
                    if region.size and region.mean() >= 0.5:
                        owned.add(anc[t["id"]])
                if len(owned) == 1:
                    face_owners.append(
                        dict(face=face["face_id"], target=next(iter(owned)), box=a)
                    )
                else:
                    uncovered.append(face["face_id"])
            multi = len(set((v["target"] for v in face_owners))) >= 2 and (
                not uncovered
            )
            contained = set()
            for t in tr:
                if f not in t["sources"] or t["id"] not in anc:
                    continue
                mm = ms[t["sources"][f]]
                inside = mm[max(0, y) : Y, max(0, x) : X].sum()
                if inside / max(1, mm.sum()) >= 0.8:
                    contained.add(anc[t["id"]])
            whole_instances = (
                len(contained) >= 2 and len(face_owners) >= 1 and (not uncovered)
            )
            accept = accept or multi or whole_instances
            rows.append(
                dict(
                    contained_entities=sorted(contained),
                    whole_instances=whole_instances,
                    multi_face=multi,
                    face_owners=face_owners,
                    uncovered_faces=uncovered,
                    source=pp["person_id"],
                    frame=int(f),
                    pose_n=len(pts),
                    head_n=len(head),
                    pose=ps,
                    head=hs,
                    area=frac,
                    unknown=unknown,
                    accepted=accept,
                    targets=sorted(set(targets)),
                )
            )
    return rows


from evaluation.models import preserve_autocast


@preserve_autocast
def generate_masks(video, frame_count, runtime, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    predictor = runtime.sam(32)
    cap = cv2.VideoCapture(str(video))
    completed = []
    try:
        for frame in range(frame_count):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            (ok, image) = cap.read()
            if not ok:
                raise ValueError("Independent person frame unavailable " + str(frame))
            path = out / f"f{frame}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise IOError(path)
            session = predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=str(path),
                    offload_video_to_cpu=True,
                )
            )["session_id"]
            try:
                result = predictor.handle_request(
                    dict(
                        type="add_prompt",
                        session_id=session,
                        frame_index=0,
                        text="person",
                    )
                )["outputs"]
                masks = np.asarray(result["out_binary_masks"], bool)
                if masks.ndim != 3 or tuple(masks.shape[1:]) != image.shape[:2]:
                    raise ValueError("Invalid person mask dimensions")
                np.savez_compressed(
                    out / f"f{frame}.npz",
                    packed=np.packbits(masks, axis=-1),
                    shape=np.array(masks.shape),
                )
                completed.append(dict(frame=frame, masks=len(masks)))
            finally:
                predictor.handle_request(dict(type="close_session", session_id=session))
            fresh_pipeline_save(
                out / "STATUS.json",
                dict(
                    state="running",
                    frames=completed,
                    prompt="person",
                    reference_used=False,
                ),
            )
    finally:
        cap.release()
    fresh_pipeline_save(
        out / "STATUS.json",
        dict(state="complete", frames=completed, prompt="person", reference_used=False),
    )
    return completed


def track_masks(mask_directory, frame_count, output):
    p = Path(mask_directory)
    n = frame_count
    tracks = {}
    prev = []
    nextid = 0
    perframe = []
    for f in range(n):
        with np.load(p / f"f{f}.npz") as z:
            masks = np.unpackbits(z["packed"], axis=-1)[
                :, :, : int(z["shape"][2])
            ].astype(bool)
        area = masks.sum(axis=(1, 2))
        order = np.argsort(area)
        covered = np.zeros(masks.shape[1:], bool)
        ds = []
        for i in order:
            raw = masks[i]
            mask = raw & ~covered
            if not mask.any():
                continue
            covered |= raw
            (yy, xx) = np.where(mask)
            box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            small = cv2.resize(
                mask.astype(np.uint8), (336, 192), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            ds.append(
                dict(mask=small, box=box, source_index=int(i), area=int(mask.sum()))
            )
        scores = np.zeros((len(prev), len(ds)))
        for a, t in enumerate(prev):
            for b, d in enumerate(ds):
                inter = (t["mask"] & d["mask"]).sum()
                scores[a, b] = inter / max(1, (t["mask"] | d["mask"]).sum())
                aa = t["mask"]
                bb = d["mask"]
                same_edge = any(
                    (aa[:, x].any() and bb[:, x].any() for x in [0, -1])
                ) or any((aa[y, :].any() and bb[y, :].any() for y in [0, -1]))
                if same_edge and inter / max(1, min(aa.sum(), bb.sum())) >= 0.8:
                    scores[a, b] = max(scores[a, b], 0.5)
        matching = {}
        if scores.size:
            (a, b) = linear_sum_assignment(-scores)
            matching = {
                int(j): prev[i]["id"] for (i, j) in zip(a, b) if scores[i, j] >= 0.3
            }
        new = []
        for j, d in enumerate(ds):
            tid = matching.get(j)
            if tid is None:
                tid = nextid
                nextid += 1
                tracks[tid] = dict(id=tid, frames={}, sources={})
            tracks[tid]["frames"][str(f)] = d["box"]
            tracks[tid]["sources"][str(f)] = d["source_index"]
            new.append(dict(id=tid, mask=d["mask"]))
        prev = new
        perframe.append(len(ds))
    result = dict(
        frames=n,
        tracks=list(tracks.values()),
        track_count=len(tracks),
        track_lengths=sorted([len(t["frames"]) for t in tracks.values()], reverse=True),
        per_frame_counts=perframe,
        reference_used=False,
        target_used=False,
    )
    fresh_pipeline_save(output, result)
    return result


def run(
    observations,
    metadata,
    routing,
    ledger,
    native_root,
    checkpoint_sha256,
    runtime,
    output,
):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    masks = out / "masks"
    generate_masks(ledger["video"], observations["frame_count"], runtime, masks)
    tracking = track_masks(masks, observations["frame_count"], out / "TRACKS.json")
    core = core_probe(observations, metadata, tracking, routing, ledger, masks)
    fresh_pipeline_save(out / "CORE_PROBE.json", core)
    new = new_track_probe(observations, metadata, tracking, core, ledger, masks)
    fresh_pipeline_save(out / "NEW_TRACK_PROBE.json", new)
    native = NativeCandidates(native_root, ledger["video_sha256"], checkpoint_sha256)
    corroborated = corroborate(new, tracking, routing, native, masks)
    fresh_pipeline_save(out / "CORROBORATED.json", corroborated)
    (heads, meta) = apply_heads(
        observations, metadata, tracking, core, masks, out / "heads"
    )
    (partition, meta, repair) = build_partition(
        heads,
        meta,
        tracking,
        core,
        routing,
        ledger,
        corroborated,
        masks,
        out / "partition",
    )
    mixed = mixed_probe(partition, ledger, routing, repair, tracking, core, masks)
    fresh_pipeline_save(out / "MIXED.json", mixed)
    final = finalize(partition, meta, repair, mixed, out / "final")
    fresh_pipeline_save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=final["person_count"],
            all_count=final["all_person_count"],
            reference_used=False,
            target_used=False,
            labels_used=False,
        ),
    )
    return final


from evaluation.detection.native import NativeMasks
from evaluation.detection.native import support
from evaluation.detection.native import iou
from evaluation.detection.native import bbox
from evaluation.detection.observations import Regions
from evaluation.detection.observations import box_ios
from evaluation.detection.observations import read
from evaluation.detection.observations import save
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation.detection.regions import CanonicalRegions
from evaluation.detection.regions import RecoveredRegions
from evaluation.detection.regions import declared_region
from evaluation.metrics import source_pairs
from evaluation.video import budget_clothing
from evaluation.video import encode_stream
from evaluation import save as fresh_install_save
from evaluation import save as fresh_pipeline_save
from evaluation.detection.continuity import NativeCandidates
