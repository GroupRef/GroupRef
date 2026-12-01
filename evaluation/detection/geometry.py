from pathlib import Path
import argparse
import collections
import copy
import cv2
import hashlib
import itertools
import json
import numpy as np


def run(backbone, scope, assets, output, device="cuda:0"):
    b = Path(backbone)
    s = Path(scope)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    original = read(s / "result.json")
    reg = read(b / "regions/regions.json")
    graph = read(b / "body_graph.json")
    reg["video_sha256"] = graph["video_sha256"] = original["video_sha256"]
    details = read(b / "body_graph_details.json")
    raw = read(b / "ledger.json")
    duration = read(s / "duration.json")
    encoder = None

    def current(result):
        return materialize(
            result,
            reg,
            raw,
            graph,
            details,
            b / "region_features/rows.json",
            b / "region_features/vectors.npz",
            b / "regions",
            b / "face",
        )[0]

    def rescope(result, name):
        features = scope_features.extract(result, reg, graph, details, raw, duration)
        events = scope_emergence.extract_emergence(
            result, features, reg, graph, details, raw
        )
        features = scope_emergence.apply_to_features(features, events)
        save(out / (name + "_features.json"), features)
        save(out / (name + "_events.json"), events)
        return activity_scope.apply(result, features)

    def refresh(result, name):
        nonlocal encoder
        ledger = current(result)
        if ledger["feature_receipt"]["states"].get("needs_refresh", 0):
            if encoder is None:
                from evaluation.detection.appearance import Dinov3Associator

                encoder = Dinov3Associator(str(assets["dino_body"]), device)
            (result, receipt) = feature_refresh.refresh(
                result, ledger, encoder, out / name
            )
            save(out / (name + "_receipt.json"), receipt)
            ledger = current(result)
            if ledger["feature_receipt"]["states"].get("needs_refresh", 0):
                raise ValueError("Actual current region features remain unavailable")
        return (result, ledger)

    (context, evidence) = context_association.infer(current(original), original)
    save(out / "context_evidence.json", evidence)
    context = rescope(context, "context")
    save(out / "context.json", context)
    ledger = current(context)
    (repaired, evidence) = region_recovery.infer(
        context, ledger, out / "recovered", b / "initial", b / "face"
    )
    components = audit(repaired, ledger, evidence)
    (repaired, evidence) = apply(context, repaired, evidence, components)
    save(out / "region_evidence.json", evidence)
    save(out / "components.json", components)
    (repaired, ledger) = refresh(repaired, "region_features")
    probe = alias_probe.infer(ledger, b / "initial", b / "face")
    checks = canonical_observations.check_current_regions(
        probe, ledger, Regions(ledger["source_root"])
    )
    (installed, evidence) = alias_install.case(
        repaired,
        ledger,
        dict(fresh_probe=probe, source_checks=checks),
        out / "alias_install",
    )
    save(out / "alias_install_evidence.json", evidence)
    (installed, ledger) = refresh(installed, "alias_features")
    for field in [
        "observation_region_overrides",
        "observation_pose_overrides",
        "observation_box_overrides",
    ]:
        if field in installed:
            original[field] = copy.deepcopy(installed[field])
        else:
            original.pop(field, None)
    ledger = current(original)
    invalid = []
    for oid, override in list(original.get("observation_region_overrides", {}).items()):
        fid = override.get("evidence", {}).get("independent_owned_face")
        if fid and str(ledger["faces"].get(fid, {}).get("body_observation_id")) != str(
            oid
        ):
            invalid.append(
                dict(
                    observation=oid,
                    face=fid,
                    reason="independent_face_body_attachment_changed",
                )
            )
            for field in [
                "observation_region_overrides",
                "observation_pose_overrides",
                "observation_box_overrides",
            ]:
                original.get(field, {}).pop(oid, None)
    original["geometry_dependency_recheck"] = dict(
        invalidated=invalid, observation_local_only=True
    )
    save(out / "geometry.json", original)
    ledger = current(original)
    if ledger["feature_receipt"]["states"].get("needs_refresh", 0):
        raise ValueError("Stale geometry feature")
    probe = alias_probe.infer(ledger, b / "initial", b / "face")
    checks = canonical_observations.check_current_regions(
        probe, ledger, Regions(ledger["source_root"])
    )
    (accepted, rejected) = canonical_observations.accept_pairs(probe, ledger, checks)
    canonical = canonical_observations.consume(original, ledger, accepted)
    ledger["canonical_observation_ids"] = [
        o["id"] for o in canonical["canonical_observations"]
    ]
    ledger["canonical_observation_map"] = canonical["raw_to_canonical"]
    proof = out / "canonical_proof.json"
    save(
        proof,
        dict(
            probe=probe,
            current_mask_checks=checks,
            accepted=accepted,
            rejected=rejected,
        ),
    )
    ledger["canonical_alias_receipt"] = dict(
        path=str(proof),
        sha256=sha(proof),
        accepted=len(accepted),
        query_observations=sorted(canonical["observation_aliases"]),
        canonical_map=canonical["raw_to_canonical"],
        scope_uses_full_raw_observations=True,
    )
    for observation in ledger["observations"]:
        if ledger["canonical_observation_map"][observation["id"]] != observation["id"]:
            observation["face_ids"] = []
    (candidate, evidence) = canonical_association.infer(ledger, original)
    if evidence["face_embeddings"] != 0:
        raise ValueError("Body-only Count consumed face embeddings")
    candidate["observation_aliases"] = {
        p["query"]: dict(
            query=p["query"],
            anchor=p["anchor"],
            frame=p["frame"],
            independent_proof=ledger["canonical_alias_receipt"],
            raw_observation_retained=True,
        )
        for p in accepted
    }
    candidate["canonical_observation_ids"] = ledger["canonical_observation_ids"]
    save(out / "canonical_association.json", evidence)
    pre = rescope(candidate, "pre_native")
    save(out / "pre_native.json", pre)
    native_ledger = current(pre)
    for key in [
        "canonical_observation_ids",
        "canonical_observation_map",
        "canonical_alias_receipt",
    ]:
        native_ledger[key] = ledger[key]
    evidence = native_continuity.evaluate(
        native_ledger, pre, b / "initial", sha(assets["sam31"])
    )
    obs = {o["id"]: o for o in native_ledger["observations"]}
    canonical_ids = set(ledger["canonical_observation_ids"])
    owners = {
        str(k): int(v)
        for (k, v) in {
            **pre["body_observation_to_entity"],
            **pre.get("secondary_observation_to_entity", {}),
        }.items()
    }
    frames = collections.defaultdict(set)
    for oid, eid in owners.items():
        if oid in canonical_ids:
            frames[eid].add(obs[oid]["frame"])
    candidates = evidence["candidates"]
    (din, dout) = (collections.Counter(), collections.Counter())
    for edge in candidates:
        edge["accepted"] = False
        if frames[edge["a"]] & frames[edge["b"]]:
            edge["rejections"].append("current_canonical_coexistence")
            edge["eligible"] = False
        if edge["eligible"]:
            dout[edge["left_entity"]] += 1
            din[edge["right_entity"]] += 1
    groups = {e["id"]: {e["id"]} for e in pre["entities"]}
    parent = {eid: eid for eid in groups}

    def root(eid):
        while parent[eid] != eid:
            eid = parent[eid]
        return eid

    for edge in sorted(
        candidates, key=lambda c: (c.get("end_frame", 0), c["a"], c["b"])
    ):
        if not edge["eligible"]:
            continue
        if dout[edge["left_entity"]] != 1 or din[edge["right_entity"]] != 1:
            edge["rejections"].append("nonunique_entity_continuation")
            continue
        (a, other) = (root(edge["a"]), root(edge["b"]))
        if a == other:
            edge["rejections"].append("already_connected")
            continue
        if set.union(*(frames[e] for e in groups[a])) & set.union(
            *(frames[e] for e in groups[other])
        ):
            edge["rejections"].append("union_group_simultaneous_observations")
            continue
        (keep, drop) = (min(a, other), max(a, other))
        groups[keep] |= groups.pop(drop)
        parent[drop] = keep
        edge["accepted"] = True
    candidate = canonical_union.materialize_union(
        pre, candidates, obs, canonical_ids=canonical_ids
    )
    final = rescope(candidate, "final")
    save(out / "native_evidence.json", evidence)
    final_ledger = current(final)
    for key in [
        "canonical_observation_ids",
        "canonical_observation_map",
        "canonical_alias_receipt",
    ]:
        final_ledger[key] = ledger[key]
    (final, final_ledger) = canonical_repair.repair(
        final,
        final_ledger,
        lambda value: rescope(value, "canonical_repair"),
        current,
        out / "canonical_repair",
    )
    save(out / "result.json", final)
    save(out / "current_ledger.json", final_ledger)
    assert not final_ledger["feature_receipt"]["states"].get("needs_refresh", 0)
    save(
        out / "STATUS.json",
        dict(
            status="complete",
            final_count_ready=False,
            next_stage="observation_conservation_refinements",
        ),
    )
    return final


def audit(result, ledger, evidence):
    (r, l, e) = (result, ledger, evidence)
    allrows = []
    n = 0
    obs = {o["id"]: copy.deepcopy(o) for o in l["observations"]}
    owners = {
        **r["body_observation_to_entity"],
        **r.get("secondary_observation_to_entity", {}),
    }
    faces = collections.defaultdict(list)
    for f in l["faces"].values():
        if f["attachment_status"] == "attached":
            faces[str(f["body_observation_id"])].append(f)
    for oid, p in r.get("observation_pose_overrides", {}).items():
        if oid in obs:
            obs[oid]["pose"] = p["effective_keypoints"]
    for t in e["trials"]:
        if not t["accepted"]:
            continue
        n += 1
        o = obs[t["observation"]]
        reg = r["observation_region_overrides"][o["id"]]["region"]
        (x, y, X, Y) = reg["crop_box"]
        mp = Path(reg["mask_file"])
        assert sha(mp) == reg["mask_sha256"]
        with np.load(mp) as z:
            mask = np.unpackbits(z["m0"], axis=1)[:, : X - x].astype(bool)
        (nn, lab, st, cent) = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        p = np.asarray(o["pose"])
        own = l["faces"][t["own_face"]]
        for ci in range(1, nn):
            (xx, yy, ww, hh, area) = map(int, st[ci])
            cm = np.zeros((l["height"], l["width"]), bool)
            cm[y:Y, x:X] = lab == ci
            ownhits = [
                j for j in range(17) if p[j, 2] >= 0.5 and hits(cm, p[j : j + 1, :2])[0]
            ]
            if ownhits or core(cm, own["face_box"]) > 0:
                continue
            competing = []
            for q in obs.values():
                if q["frame"] != o["frame"] or owners.get(q["id"]) in [
                    None,
                    owners[o["id"]],
                ]:
                    continue
                fs = [f for f in faces[q["id"]] if geom_face(q, f)]
                if len(fs) != 1:
                    continue
                qp = np.asarray(q["pose"])
                jj = [
                    j
                    for j in [9, 10, 15, 16]
                    if qp[j, 2] >= 0.5 and hits(cm, qp[j : j + 1, :2])[0]
                ]
                if jj:
                    competing.append(
                        dict(
                            observation=q["id"],
                            entity=owners[q["id"]],
                            face_id=fs[0]["face_id"],
                            face_box=fs[0]["face_box"],
                            joints=[dict(index=j, point=qp[j].tolist()) for j in jj],
                        )
                    )
            allrows.append(
                dict(
                    observation=o["id"],
                    entity=owners[o["id"]],
                    frame=o["frame"],
                    component=ci,
                    area=area,
                    region_fraction=area / int(mask.sum()),
                    bbox=[x + xx, y + yy, x + xx + ww, y + yy + hh],
                    own_valid_joint_support=[],
                    competing_independently_face_anchored_pose=competing,
                    status=(
                        "unresolved_detached_component_with_competing_pose"
                        if competing
                        else "unsupported_detached_component"
                    ),
                    mask_path=str(mp),
                    mask_sha256=sha(mp),
                    video_path=l["video"],
                    video_sha256=l["video_sha256"],
                    current_ledger_verified=True,
                )
            )
    return dict(
        checked_new_regions=n,
        rows=allrows,
        pending=[
            row for row in allrows if row["competing_independently_face_anchored_pose"]
        ],
    )


def apply(base, result, evidence, checks):
    (r, e) = (copy.deepcopy(result), copy.deepcopy(evidence))
    deny = collections.defaultdict(list)
    for row in checks["pending"]:
        deny[row["observation"]].append(row)
    previous = copy.deepcopy(r["maintenance_visible_ownership"])
    assert set(deny) <= {row["observation"] for row in previous["changes"]}
    for oid in deny:
        for key in [
            "observation_region_overrides",
            "observation_box_overrides",
            "observation_pose_overrides",
        ]:
            if oid in base.get(key, {}):
                r.setdefault(key, {})[oid] = copy.deepcopy(base[key][oid])
            elif oid in r.get(key, {}):
                del r[key][oid]
            if not r.get(key) and key not in base:
                r.pop(key, None)
    changes = [row for row in previous["changes"] if row["observation"] not in deny]
    r["maintenance_visible_ownership"]["changes"] = changes
    r["maintenance_visible_ownership"]["features_need_refresh"] = bool(changes)
    r["maintenance_visible_ownership"]["component_gate"] = dict(
        policy="independent-terminal-limb-conflict",
        withdrawn_observations=sorted(deny),
    )
    for key in [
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
        assert r.get(key) == base.get(key), key
    for trial in e["trials"]:
        trial["candidate_accepted"] = trial["accepted"]
        if trial["observation"] in deny and trial["accepted"]:
            trial["accepted"] = False
            trial["rejections"].append(
                "detached_component_contains_independently_anchored_other_terminal_limb"
            )
            trial["component_conflicts"] = deny[trial["observation"]]
    e["candidate_changes"] = e["changes"]
    e["changes"] = changes
    e["terminal_limb_withdrawn_observations"] = dict(deny)
    return (r, e)


POLICY = dict(
    joints=[5, 6, 11, 12],
    minimum_confidence=0.5,
    support_radius_pixels=3,
    maximum_intersection_over_smaller=0.01,
    minimum_torso_center_distance_in_shorter_torso_lengths=0.5,
)


def physical_exclusion_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def physical_exclusion_read(p):
    return json.loads(Path(p).read_text())


def load_mask(row):
    p = Path(row["mask_file"])
    assert physical_exclusion_sha(p) == row["mask_sha256"]
    with np.load(p, allow_pickle=False) as z:
        (h, w) = map(int, z["shape"])
        return np.unpackbits(z["packed"], axis=-1)[:, :w].reshape(h, w).astype(bool)


from evaluation.ops import covers_point as captured


def assess_pair(a, b, da, db, ma=None, mb=None, policy=None):
    p = POLICY if policy is None else policy
    assert a["frame"] == b["frame"]
    ma = load_mask(a) if ma is None else ma
    mb = load_mask(b) if mb is None else mb
    assert ma.shape == mb.shape
    torso = []
    for row, det, own, other in [(a, da, ma, mb), (b, db, mb, ma)]:
        kp = np.asarray(det["keypoints"], float)
        q = kp[p["joints"]]
        supports = [captured(own, x[:2], p["support_radius_pixels"]) for x in q]
        foreign = [captured(other, x[:2], p["support_radius_pixels"]) for x in q]
        neck = q[:2, :2].mean(0)
        hip = q[2:, :2].mean(0)
        torso.append(
            dict(
                observation_id=row["observation_id"],
                joint_indices=p["joints"],
                joints=q.tolist(),
                own_mask_support=supports,
                other_mask_capture=foreign,
                confident=bool(np.all(q[:, 2] >= p["minimum_confidence"])),
                neck=neck.tolist(),
                hip=hip.tolist(),
                center=((neck + hip) / 2).tolist(),
                length=float(np.linalg.norm(neck - hip)),
            )
        )
    intersection = int((ma & mb).sum())
    smaller = min(int(ma.sum()), int(mb.sum()))
    ios = intersection / max(1, smaller)
    distance = float(np.linalg.norm(np.array(torso[0]["center"]) - torso[1]["center"]))
    short = min((t["length"] for t in torso))
    ratio = distance / max(1e-09, short)
    tests = dict(
        both_regions_accepted=bool(
            a["accepted_for_association"] and b["accepted_for_association"]
        ),
        four_reliable_joints_each=all((t["confident"] for t in torso)),
        each_torso_supported_by_own_mask=all(
            (all(t["own_mask_support"]) for t in torso)
        ),
        no_cross_torso_capture=not any((any(t["other_mask_capture"]) for t in torso)),
        low_mask_overlap=ios <= p["maximum_intersection_over_smaller"],
        distinct_torso_centers=ratio
        >= p["minimum_torso_center_distance_in_shorter_torso_lengths"],
    )
    return dict(
        frame=a["frame"],
        observation_id=a["observation_id"],
        competitor_observation_id=b["observation_id"],
        independent=all(tests.values()),
        tests=tests,
        torsos=torso,
        mask_intersection_pixels=intersection,
        intersection_over_smaller=ios,
        torso_center_distance_pixels=distance,
        normalized_torso_center_distance=ratio,
        masks=[dict(path=r["mask_file"], sha256=r["mask_sha256"]) for r in (a, b)],
    )


def component_refinement_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def component_refinement_save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def component_refinement_run(base, ledger, old, out, native_root, checkpoint_sha256):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scope = scope_infer(base, ledger, face_visibility_exemption=True)
    raw = recover(base, ledger, native_root, checkpoint_sha256)
    previous = copy.deepcopy(old)
    previous["persons"] = [
        p for p in previous["persons"] if p["person_id"] in scope["kept_entities"]
    ]
    previous["persons"] += [
        dict(
            person_id=1000 + e["id"],
            frames=e["frames"],
            provenance="raw_pose_and_bidirectional_SAM31",
        )
        for e in raw["entities"]
    ]
    previous["person_count"] = len(previous["persons"])
    component_refinement_save(out / "SCOPE.json", scope)
    component_refinement_save(out / "RAW_RECOVERY.json", raw)
    counter = collections.Counter((f for p in previous["persons"] for f in p["frames"]))
    peak = max(counter.values(), default=0)
    current = copy.deepcopy(previous)
    ev = None
    reasons = []
    if len(previous["persons"]) >= peak + 3:
        ev = json.loads(
            json.dumps(
                component_infer(base, ledger, out, native_root, checkpoint_sha256)
            )
        )
        if not ev["trigger"]:
            reasons.append("no_repeated_fragment_ownership_witness")
        if ev["ambiguities"]:
            reasons.append("native_region_multi_face_ambiguity")
        if ev["temporal_conflicts"]:
            reasons.append("native_component_discontinuity")
        nf = max((int(f) for f in counter)) + 1
        for key in ev["paths"]:
            strong = [
                int(e)
                for (e, v) in ev["membership"].items()
                if v.get(key, 0) >= 0.25 * nf
            ]
            if len(strong) > 1:
                reasons.append("multiple_sustained_source_owners")
        cuts = ledger.get("shot_boundary_evidence", {})
        cuts = cuts.get("cuts", []) if isinstance(cuts, dict) else cuts
        if cuts:
            reasons.append("shot_boundary_requires_separate_association")
        eligible = []
        for key, ff in ev["paths"].items():
            source = [
                int(e) for (e, v) in ev["membership"].items() if v.get(key, 0) >= 3
            ]
            if any((p["person_id"] in source for p in previous["persons"])):
                eligible.append((key, ff, source))
        if not reasons:
            persons = []
            used = set()
            for key, ff, source in eligible:
                eid = max(source, key=lambda e: ev["membership"][str(e)].get(key, 0))
                while eid in used:
                    eid += 10000
                used.add(eid)
                persons.append(
                    dict(
                        person_id=eid,
                        frames={f: z["box"] for (f, z) in ff.items()},
                        native_pair=key,
                        source_entities=source,
                        observation_basis="independent_face_component_or_adjacent_observed_component",
                    )
                )
            current.update(
                persons=persons,
                person_count=len(persons),
                candidate_version="component_paths",
                face_vectors_used=False,
            )
    else:
        reasons = ["no_severe_fragmentation_signal"]
    component_refinement_save(out / "observations.json", current)
    component_refinement_save(
        out / "DECISION.json",
        dict(
            before=old["person_count"],
            after=current["person_count"],
            peak=peak,
            adopted=ev is not None and (not reasons),
            rejections=sorted(set(reasons)),
            target_count_used=False,
            reference_used=False,
            labels_used=False,
        ),
    )
    return current


from evaluation import read
from evaluation import save
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation.detection.observations import materialize
from evaluation.detection.observations import Regions
from evaluation.detection import context as context_association
from evaluation.detection import foreground as scope_features
from evaluation.detection import foreground as scope_emergence
from evaluation.detection import foreground as activity_scope
from evaluation.detection import fresh as region_recovery
from evaluation.detection import appearance as feature_refresh
from evaluation.detection import appearance as alias_probe
from evaluation.detection import appearance as alias_install
from evaluation.detection import canonical as canonical_observations
from evaluation.detection import canonical as canonical_association
from evaluation.detection import canonical as canonical_union
from evaluation.detection import native as native_continuity
from evaluation.detection import canonical as canonical_repair
from evaluation.detection.fresh import hits
from evaluation.detection.fresh import core
from evaluation.detection.fresh import geom_face
from evaluation.detection.foreground import infer as scope_infer
from evaluation.detection.fresh import recover
from evaluation.detection.face_tracking import infer as component_infer
