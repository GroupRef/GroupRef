from collections import Counter
from copy import deepcopy
from pathlib import Path
from transformers import AutoImageProcessor
from transformers import AutoModel
from types import SimpleNamespace as Args
import copy
import cv2
import hashlib
import json
import math
import numpy as np
import os
import time
import torch
from evaluation.detection.local_ownership_ops import selection as I


def quality(step, observation, policy):

    def number(value, default=0.0):
        return (
            float(value)
            if isinstance(value, (float, int)) and math.isfinite(value)
            else default
        )

    rows = step["competitors"]
    r = next((r for r in rows if str(r["observation_id"]) == str(observation)), None)
    if r is None:
        return {
            "accepted": False,
            "gates": {"actual_candidate_present": False},
            "observation_id": observation,
        }
    rival = max(
        [
            number(x.get("prediction_purity"))
            for x in rows
            if str(x["observation_id"]) != str(observation)
        ],
        default=0,
    )
    gates = {
        "mask_available": bool(r.get("mask_available")),
        "prediction_purity": number(r.get("prediction_purity"))
        >= policy["minimum_prediction_purity"],
        "observation_coverage": number(r.get("observation_coverage"))
        >= policy["minimum_observation_coverage"],
        "margin": number(r.get("prediction_purity")) - rival
        >= policy["minimum_top_two_purity_margin"],
        "body_joint_count": number(r.get("body_joints"))
        >= policy["minimum_body_joints"],
        "body_support": number(r.get("body_support")) >= policy["minimum_pose_support"],
        "foreign_head": number(r.get("max_foreign_face_capture"), float("inf"))
        <= policy["maximum_foreign_head_capture"],
        "complete_actual_competition": isinstance(
            step.get("missing_sameframe_masks"), list
        )
        and (not step["missing_sameframe_masks"]),
        "non_conditioning_frame": step.get("is_conditioning_frame") is False,
    }
    return {
        "accepted": all(gates.values()),
        "gates": gates,
        "observation_id": observation,
        "frame": step["source_frame"],
        "prediction_purity": r["prediction_purity"],
        "observation_coverage": r["observation_coverage"],
        "margin": number(r.get("prediction_purity")) - rival,
        "body_support": r["body_support"],
        "max_foreign_face_capture": r["max_foreign_face_capture"],
        "prediction_mask_file": step["prediction_mask_file"],
        "prediction_mask_sha256": step["prediction_mask_sha256"],
    }


def decide(
    left,
    mid,
    right,
    context,
    *,
    endpoint_owner_override=None,
    injected_reverse_entity=None,
):
    eligible = context["endpoint_eligibility"]
    owner = context["owner"]
    lp = copy.deepcopy(eligible.get(str(left), {}))
    rp = copy.deepcopy(eligible.get(str(right), {}))
    e = lp.get("entity")
    re = rp.get("entity")
    reject = []
    warnings = []
    if endpoint_owner_override is not None:
        re = endpoint_owner_override
    if not lp.get("eligible") or not rp.get("eligible"):
        reject.append("endpoint_lacks_independent_identity")
    if e is None or re != e:
        reject.append("independent_endpoint_identities_differ")
    frames = context["frames"]
    (lf, mf, rf) = (frames[str(left)], frames[str(mid)], frames[str(right)])
    if not (lf + 1 == mf and mf + 1 == rf):
        reject.append("not_one_actual_frame_gap")
    occupied = [
        oid
        for (oid, v) in owner.items()
        if v == e and frames.get(oid) == mf and (oid != str(mid))
    ]
    if occupied:
        reject.append("same_entity_has_another_body_at_gap_frame")
    if owner.get(str(mid)) not in [None, e]:
        reject.append("middle_body_already_owned_by_another_entity")
    directions = {}
    conflicts = []
    for direction, seed, end, seed_qual in [
        ("forward", left, right, lp),
        ("backward", right, left, rp),
    ]:
        ss = context["directions"][direction]
        original_seed = context["source_bridge"][
            "left_observation_id" if direction == "forward" else "right_observation_id"
        ]
        if str(seed) != str(original_seed):
            directions[direction] = {
                "eligible": bool(seed_qual.get("eligible")),
                "passed": False,
                "reason": "actual_seed_lineage_differs_from_requested_endpoint",
            }
            continue
        if not seed_qual.get("eligible"):
            directions[direction] = {"eligible": False, "passed": False}
            continue
        targets = {mf: mid, frames[str(end)]: end}
        checks = []
        for f, oid in targets.items():
            step = next((x for x in ss if x["source_frame"] == f))
            q = quality(step, oid, context["policy"]["video_quality"])
            checks.append(q)
            best = quality(step, step["best"], context["policy"]["video_quality"])
            actual = owner.get(str(step["best"]))
            if (
                best["accepted"]
                and actual is not None
                and (e is not None)
                and (actual != e)
            ):
                conflicts.append(
                    {
                        "direction": direction,
                        "frame": f,
                        "best": step["best"],
                        "entity": actual,
                        "expected_entity": e,
                        "evidence": best,
                    }
                )
        passed = all((q["accepted"] for q in checks))
        failed = {k for q in checks for (k, v) in q["gates"].items() if not v}
        mixed = bool(failed) and failed <= {"prediction_purity", "margin"}
        directions[direction] = {
            "eligible": True,
            "passed": passed,
            "checks": checks,
            "failed_gates": sorted(failed),
            "mixed_mask_warning": mixed,
        }
        if mixed:
            warnings.append(
                {
                    "direction": direction,
                    "reason": "invalid_mixed_mask_measurement",
                    "failed_gates": sorted(failed),
                }
            )
        elif failed:
            reject.append(direction + "_non_mixture_quality_failure")
    if injected_reverse_entity is not None and injected_reverse_entity != e:
        conflicts.append(
            {
                "synthetic_contract_control": True,
                "direction": "backward",
                "entity": injected_reverse_entity,
                "quality_valid": True,
            }
        )
    if conflicts:
        reject.append("quality_valid_different_entity_propagation")
    if not any((d.get("passed") for d in directions.values())):
        reject.append("no_eligible_direction_closes_on_independent_endpoint")
    return {
        "accepted": not reject,
        "left_observation_id": left,
        "candidate_observation_id": mid,
        "right_observation_id": right,
        "left_entity": e,
        "right_entity": re,
        "endpoint_eligibility": {"left": lp, "right": rp},
        "directions": directions,
        "warnings": warnings,
        "conflicts": conflicts,
        "rejections": sorted(set(reject)),
        "sameframe_occupied": occupied,
    }


read = I.read
sha = I.sha
save = I.save


def ref(p):
    return dict(path=str(p), sha256=sha(p))


def validate_closure(a, proto_path, face_path):
    out = Path(a.out)
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    l = read(a.ledger)
    base = read(a.base)
    plan = next(
        (
            p
            for p in read(a.plan)["plans"]
            if p["model"] == l["model"] and p["sample_id"] == l["sample_id"]
        )
    )
    tasks = {str(t["observation_id"]): t for t in plan["tasks"]}
    obs = {str(o["id"]): o for o in l["observations"]}
    regionrows = read(Path(a.regions) / "rows.json")
    new = {str(r["observation_id"]): r for r in regionrows}
    patch = read(a.patch)
    geometry = read(a.geometry)
    assert geometry["adoption_ready"] and patch["regions_sha256"] == sha(
        Path(a.regions) / "rows.json"
    )
    assert read(a.prototype_provenance)["all_sam31"]
    policy = read(proto_path)
    faces = {r["node"]: r for r in read(face_path)["face_rows"]}
    owner = {str(k): v for (k, v) in base["body_observation_to_entity"].items()}
    owner.update(base.get("secondary_observation_to_entity", {}))
    frames = {k: o["frame"] for (k, o) in obs.items()}
    masks = {}
    rs = Regions(l["source_root"])
    sources = {
        str(p): sha(p)
        for p in [
            a.ledger,
            a.base,
            a.plan,
            a.patch,
            a.geometry,
            a.prototype_provenance,
            proto_path,
            face_path,
            Path(a.regions) / "rows.json",
        ]
    }
    for oid, o in obs.items():
        if o["frame"] not in plan["frames"]:
            continue
        if oid in new:
            r = new[oid]
            assert sha(r["mask_file"]) == r["mask_sha256"]
            masks[oid] = I.C.load(r["mask_file"])
            sources[r["mask_file"]] = r["mask_sha256"]
        elif o["visible_region"] is not None:
            (m, box) = rs.load(o)
            (x, y, X, Y) = box
            full = np.zeros((l["height"], l["width"]), bool)
            full[y:Y, x:X] = m
            masks[oid] = full
            v = o["visible_region"]
            p = Path(v["mask_file"])
            p = p if p.is_absolute() else Path(l["source_root"]) / p
            sources[str(p)] = sha(p)
    face_evidence = {}
    canonical_attachments = {}
    for oid, r in new.items():
        for f in tasks[oid]["owned_faces"]:
            matches = [
                fid
                for (fid, fr) in faces.items()
                if fr["frame"] == f["frame"]
                and max((abs(x - y) for (x, y) in zip(fr["box"], f["box"]))) < 0.1
            ]
            fid = matches[0] if len(matches) == 1 else None
            fr = faces.get(fid, {})
            old = base.get("face_node_to_entities", {}).get(fid, [])
            q = policy["face_quality"]
            box = fr.get("box", [0, 0, 0, 0])
            clear = (
                fr.get("det", 0) >= q["minimum_detector_confidence"]
                and min(box[2] - box[0], box[3] - box[1])
                >= q["minimum_face_side_pixels"]
                and (fr.get("laplacian", 0) >= q["minimum_laplacian"])
                and (fr.get("contrast", 0) >= q["minimum_contrast"])
            )
            support = I.G.core_coverage(masks[oid], f["box"])
            if (
                len(old) == 1
                and clear
                and (support is not None)
                and (support >= I.G.QUALITY["min_owned_face_core_support"])
            ):
                ev = dict(
                    kind="canonical_face",
                    entity=old[0],
                    face_id=fid,
                    quality={k: fr.get(k) for k in ["det", "laplacian", "contrast"]},
                    geometry_source=ref(a.geometry),
                    mask_file=r["mask_file"],
                    mask_sha256=r["mask_sha256"],
                    face_source=ref(face_path),
                    base_face_mapping=ref(a.base),
                    independent_of_propagation=True,
                )
                face_evidence.setdefault(oid, []).append(ev)
                canonical_attachments[fid] = dict(
                    entity=old[0],
                    observation_id=r["observation_id"],
                    frame=r["frame"],
                    status="attached",
                    evidence=ev,
                )
                owner[oid] = old[0]
    for q in patch["results"]:
        if q["patch_gate_passed"]:
            owner[str(q["observation_id"])] = q["best_legal"]
    prelim = dict(
        rows=[
            dict(
                model=l["model"],
                sample_id=l["sample_id"],
                base_sha256=sha(a.base),
                transfers=[
                    dict(
                        observation_id=new[k]["observation_id"],
                        to_entity=v,
                        source="new_sam31_query_patch_or_independent_canonical_face",
                    )
                    for (k, v) in owner.items()
                    if k in new
                    and (
                        str(k) not in base.get("secondary_observation_to_entity", {})
                        or base.get("secondary_observation_to_entity", {}).get(k) != v
                    )
                ],
                face_body_attachments=canonical_attachments,
            )
        ]
    )
    save(out / "NEW_ENDPOINT_PROPOSALS.json", prelim)
    temporal_refs = []
    all_bridges = []
    controls = []
    analyses = []
    component_proofs = []
    for arm_index, dirname in enumerate(a.temporal_runs):
        d = Path(dirname)
        validate_closure = read(d / "RUN.json")
        assert (
            validate_closure["model_family"] == "SAM3.1-multiplex"
            and validate_closure["state"] == "complete"
            and (validate_closure["video_sha256"] == l["video_sha256"])
        )
        runs = read(d / "ALL_RUNS.json")
        temporal_refs.append(ref(d / "RUN.json"))
        temporal_refs.append(ref(d / "ALL_RUNS.json"))
        directions = {r["direction"]: r for r in runs}
        window = sorted({p["source_frame"] for r in runs for p in r["outputs"]})
        (lo, hi) = (min(window), max(window))
        eligible = {}
        for oid, r in new.items():
            evidence = copy.deepcopy(face_evidence.get(oid, []))
            q = next(
                (x for x in patch["results"] if str(x["observation_id"]) == oid), None
            )
            if q:
                scores = []
                for s in q["scores"]:
                    pp = [
                        c
                        for c in s["comparisons"]
                        if c.get("positive") and (not lo <= c["prototype_frame"] <= hi)
                    ]
                    vals = [c["median_inlier_cos"] for c in pp]
                    scores.append(
                        dict(
                            entity=s["entity"],
                            legal=s["legal"],
                            score=float(np.median(vals)) if vals else None,
                            positive_prototypes=len(vals),
                            prototype_frames=[c["prototype_frame"] for c in pp],
                            prototype_observations=[
                                c["prototype_observation"] for c in pp
                            ],
                        )
                    )
                rank = sorted(
                    [s for s in scores if s["legal"] and s["score"] is not None],
                    key=lambda s: -s["score"],
                )
                margin = rank[0]["score"] - rank[1]["score"] if len(rank) > 1 else None
                qg = policy["patch_quality"]
                if (
                    rank
                    and rank[0]["positive_prototypes"]
                    >= qg["minimum_positive_prototypes"]
                    and (rank[0]["score"] >= qg["minimum_median_inlier_cosine"])
                    and (
                        margin is None
                        or margin >= qg["minimum_legal_competitor_margin"]
                    )
                ):
                    p = rank[0]
                    evidence.append(
                        dict(
                            kind="window_external_patch",
                            entity=p["entity"],
                            absolute_score=p["score"],
                            margin=margin,
                            prototype_frames=p["prototype_frames"],
                            prototype_observations=p["prototype_observations"],
                            all_competitors=scores,
                            excluded_propagation_window=window,
                            patch_source=ref(a.patch),
                            prototype_provenance=ref(a.prototype_provenance),
                            independent_of_propagation=True,
                        )
                    )
            es = {e["entity"] for e in evidence}
            eligible[oid] = dict(
                eligible=len(es) == 1,
                entity=next(iter(es)) if len(es) == 1 else None,
                evidence=evidence,
                conflicting_independent_identities=len(es) > 1,
            )
        for oi in range(len(runs[0]["seed_observations"])):
            bydir = {}
            for direction, dr in directions.items():
                ss = []
                for pr in dr["outputs"]:
                    pp = pr["mask_file"]
                    assert sha(pp) == pr["mask_sha256"]
                    sources[pp] = pr["mask_sha256"]
                    rp = pr.get("raw_outputs_file")
                    if rp:
                        sources[rp] = sha(rp)
                    with np.load(pp) as z:
                        sh = list(z["shape"])
                        raw = (
                            np.unpackbits(z["packed"], axis=-1)[..., : sh[-1]]
                            .reshape(sh)
                            .astype(bool)[oi]
                        )
                    f = pr["source_frame"]
                    filter_trials = []
                    for oid, t in tasks.items():
                        if t["frame"] != f:
                            continue
                        (fm, check) = I.filter_and_check(raw, obs[oid], t, tasks, obs)
                        kp = np.asarray(obs[oid]["pose"])
                        good = [
                            (j, round(x), round(y))
                            for (j, (x, y, c)) in enumerate(kp)
                            if j >= 5
                            and c >= policy["video_quality"]["pose_confidence"]
                            and (0 <= round(x) < l["width"])
                            and (0 <= round(y) < l["height"])
                        ]
                        support = (
                            sum((bool(fm[y, x]) for (j, x, y) in good)) / len(good)
                            if good
                            else 0
                        )
                        reject = [
                            x
                            for x in check["rejections"]
                            if x != "insufficient_body_anatomical_support"
                        ]
                        if (
                            len(good) < policy["video_quality"]["minimum_body_joints"]
                            or support < policy["video_quality"]["minimum_pose_support"]
                        ):
                            reject.append("frozen_temporal_pose_support_not_met")
                        filter_trials.append(
                            dict(oid=oid, mask=fm, check=check, rejections=reject)
                        )
                    passed = [r for r in filter_trials if not r["rejections"]]
                    pred = passed[0]["mask"] if len(passed) == 1 else raw
                    path = (
                        out / f"prediction_a{arm_index}_o{oi}_{direction}_{f:05d}.npz"
                    )
                    respath = (
                        out / f"residual_a{arm_index}_o{oi}_{direction}_{f:05d}.npz"
                    )
                    I.packed(path, pred)
                    I.packed(respath, raw & ~pred)
                    component_proofs.append(
                        dict(
                            temporal_run=str(d),
                            direction=direction,
                            source_frame=f,
                            object_index=oi,
                            raw_mask_file=pp,
                            raw_mask_sha256=pr["mask_sha256"],
                            prediction_file=str(path),
                            prediction_sha256=sha(path),
                            residual_file=str(respath),
                            residual_sha256=sha(respath),
                            unique_geometry_supported_observation=(
                                passed[0]["oid"] if len(passed) == 1 else None
                            ),
                            filter_applied=len(passed) == 1,
                            trials=[
                                dict(
                                    observation_id=r["oid"],
                                    rejections=r["rejections"],
                                    components=r["check"]["components"],
                                )
                                for r in filter_trials
                            ],
                        )
                    )
                    competitors = []
                    for oid, o in obs.items():
                        if o["frame"] != f:
                            continue
                        row = dict(
                            observation_id=o["source_id"] if "source_id" in o else oid,
                            frame=f,
                            mask_available=oid in masks,
                        )
                        row["observation_id"] = int(oid) if oid.isdigit() else oid
                        if oid in masks:
                            m = masks[oid]
                            inter = int((pred & m).sum())
                            row.update(
                                prediction_purity=inter / max(1, int(pred.sum())),
                                observation_coverage=inter / max(1, int(m.sum())),
                                iou=inter / max(1, int((pred | m).sum())),
                            )
                        else:
                            row.update(
                                prediction_purity=None,
                                observation_coverage=None,
                                iou=None,
                            )
                        kp = np.asarray(o["pose"])
                        good = [
                            (j, round(x), round(y))
                            for (j, (x, y, c)) in enumerate(kp)
                            if j >= 5
                            and c >= policy["video_quality"]["pose_confidence"]
                            and (0 <= round(x) < l["width"])
                            and (0 <= round(y) < l["height"])
                        ]
                        row["body_joints"] = len(good)
                        row["body_support"] = (
                            sum((bool(pred[y, x]) for (j, x, y) in good)) / len(good)
                            if good
                            else None
                        )
                        captures = []
                        for face in plan["face_competition"][str(f)]:
                            if str(face.get("owner_observation")) == oid:
                                continue
                            (x1, y1, x2, y2) = face["box"]
                            dx = (x2 - x1) * 0.35
                            dy = (y2 - y1) * 0.35
                            (xa, ya, xb, yb) = map(
                                int,
                                [
                                    np.floor(x1 + dx),
                                    np.floor(y1 + dy),
                                    np.ceil(x2 - dx),
                                    np.ceil(y2 - dy),
                                ],
                            )
                            roi = pred[
                                max(0, ya) : min(l["height"], yb),
                                max(0, xa) : min(l["width"], xb),
                            ]
                            capture = float(roi.mean()) if roi.size else 0.0
                            captures.append(
                                dict(
                                    face_index=face["face_index"],
                                    owner_observation=face.get("owner_observation"),
                                    capture=capture,
                                )
                            )
                        row["foreign_face_capture"] = captures
                        row["max_foreign_face_capture"] = max(
                            [r["capture"] or 0 for r in captures] or [0]
                        )
                        competitors.append(row)
                    competitors.sort(
                        key=lambda r: (
                            r["prediction_purity"]
                            if r["prediction_purity"] is not None
                            else -1
                        ),
                        reverse=True,
                    )
                    ss.append(
                        dict(
                            source_frame=f,
                            is_conditioning_frame=pr["is_conditioning_frame"],
                            best=competitors[0]["observation_id"],
                            competitors=competitors,
                            missing_sameframe_masks=[
                                r["observation_id"]
                                for r in competitors
                                if not r["mask_available"]
                            ],
                            prediction_mask_file=str(path),
                            prediction_mask_sha256=sha(path),
                            raw_prediction_file=pp,
                            raw_prediction_sha256=pr["mask_sha256"],
                        )
                    )
                bydir[direction] = ss
            left = directions["forward"]["seed_observations"][oi]
            right = directions["backward"]["seed_observations"][oi]
            lf = frames[str(left)]
            rf = frames[str(right)]
            assert rf - lf == 2
            midframe = lf + 1
            ctx = dict(
                endpoint_eligibility=eligible,
                owner=owner,
                frames=frames,
                directions=bydir,
                policy=policy,
                source_bridge=dict(
                    left_observation_id=left, right_observation_id=right
                ),
            )
            middle = [o for o in obs if frames[o] == midframe]
            trials = [
                decide(left, int(x) if x.isdigit() else x, right, ctx) for x in middle
            ]
            passing = [r for r in trials if r["accepted"]]
            decision = copy.deepcopy(passing[0] if len(passing) == 1 else trials[0])
            decision["unique_passing_middle"] = len(passing) == 1
            if len(passing) != 1:
                decision["accepted"] = False
                decision["rejections"].append(
                    "no_unique_passing_actual_middle_candidate"
                )
            decision.update(
                model=l["model"],
                sample_id=l["sample_id"],
                video_sha256=l["video_sha256"],
                temporal_run=str(d),
                arm_index=arm_index,
                object_index=oi,
                source_frame=midframe,
                left_frame=lf,
                right_frame=rf,
                middle_candidate_trials=[
                    {
                        k: r[k]
                        for k in ["candidate_observation_id", "accepted", "rejections"]
                    }
                    for r in trials
                ],
            )
            all_bridges.append(decision)
            analyses.append(
                dict(
                    arm_index=arm_index,
                    temporal_run=str(d),
                    object_index=oi,
                    directions=bydir,
                    endpoint_eligibility=eligible,
                )
            )
            chosen = decision["candidate_observation_id"]
            for trial in trials:
                if str(trial["candidate_observation_id"]) != str(chosen):
                    controls.append(
                        dict(
                            type="actual_middle_alternative",
                            arm_index=arm_index,
                            object_index=oi,
                            decision=trial,
                        )
                    )
            for oid in obs:
                if frames[oid] == rf and oid != str(right):
                    controls.append(
                        dict(
                            type="actual_endpoint_alternative",
                            arm_index=arm_index,
                            object_index=oi,
                            decision=decide(
                                left, chosen, int(oid) if oid.isdigit() else oid, ctx
                            ),
                        )
                    )
            for other in sorted(
                {e["id"] for e in base["entities"]} - {decision["left_entity"]}
            ):
                controls.append(
                    dict(
                        type="synthetic_endpoint_owner_swap",
                        arm_index=arm_index,
                        object_index=oi,
                        decision=decide(
                            left, chosen, right, ctx, endpoint_owner_override=other
                        ),
                    )
                )
                controls.append(
                    dict(
                        type="synthetic_valid_reverse_identity_conflict",
                        arm_index=arm_index,
                        object_index=oi,
                        decision=decide(
                            left, chosen, right, ctx, injected_reverse_entity=other
                        ),
                    )
                )
    deps = dict(
        schema="sam31_active_dependencies_v1",
        video_sha256=l["video_sha256"],
        current_mask_digests={
            oid: hashlib.sha256(np.packbits(m, axis=-1).tobytes()).hexdigest()
            for (oid, m) in masks.items()
            if oid in new
        },
        geometry=ref(a.geometry),
        patch=ref(a.patch),
        prototype_provenance=ref(a.prototype_provenance),
        temporal_runs=temporal_refs,
        regions=ref(Path(a.regions) / "rows.json"),
        ledger=ref(a.ledger),
        plan=ref(a.plan),
        face_source=ref(face_path),
        base=ref(a.base),
    )
    artifact = dict(
        protocol=policy,
        video_sha256=l["video_sha256"],
        bridges=all_bridges,
        analyses=analyses,
        component_proofs=component_proofs,
        controls=controls,
        input_sha256=sources,
        sam31_active_dependencies=deps,
        code_sha256=sha(__file__),
        frozen_closure_code=ref(__file__),
        region_component_code=ref(I.__file__),
        foreign_head_pixel_bounds="Exact frozen temporal analyzer: floor lower and ceil exclusive upper, central30pct",
        new_model_inferences=0,
        ownership_changes_applied=False,
        reference_used=False,
        target_count_used=False,
        labels_used=False,
    )
    save(out / "ANALYSIS.json", artifact)
    summary = dict(
        bridges=[
            dict(
                arm=b["arm_index"],
                object=b["object_index"],
                left=b["left_observation_id"],
                mid=b["candidate_observation_id"],
                right=b["right_observation_id"],
                accepted=b["accepted"],
                rejections=b["rejections"],
                directions={
                    k: dict(passed=v.get("passed"), failed=v.get("failed_gates"))
                    for (k, v) in b["directions"].items()
                },
            )
            for b in all_bridges
        ],
        controls={
            t: dict(
                n=sum((c["type"] == t for c in controls)),
                accepted=sum(
                    (c["type"] == t and c["decision"]["accepted"] for c in controls)
                ),
            )
            for t in {c["type"] for c in controls}
        },
    )
    save(out / "SUMMARY.json", summary)
    print(json.dumps(summary))


read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_contract(a):
    original = read(a.analysis)
    out = Path(a.out)
    assert not out.exists()
    d = copy.deepcopy(original)
    src = original["sam31_active_dependencies"]
    selected = []
    keys = set()
    assert not any(
        (b.get("conflicts") for b in original["bridges"])
    ), "Quality-valid contradictory temporal arm cannot be ignored"
    d["all_arm_contradiction_check"] = dict(
        checked=len(original["bridges"]), quality_valid_conflicts=0, passed=True
    )
    for b in sorted(
        original["bridges"], key=lambda b: (b["arm_index"], b["object_index"])
    ):
        key = tuple(
            (
                str(b[k])
                for k in [
                    "left_observation_id",
                    "candidate_observation_id",
                    "right_observation_id",
                ]
            )
        )
        if b["accepted"] and key not in keys:
            r = copy.deepcopy(b)
            r["legacy_bidirectional_candidate_used_for_selection"] = False
            selected.append(r)
            keys.add(key)
    d["all_bridge_attempts"] = d["bridges"]
    d["bridges"] = selected
    d["active_bridge_selection"] = (
        "For each actual endpoint/middle triple, retain the first accepted arm in the frozen input-run order. Preserve every arm, every failed direction and every control in all_bridge_attempts/analyses/controls."
    )
    d["sam31_active_dependencies"] = dict(
        schema="sam31_closure_inputs_v1",
        video_sha256=src["video_sha256"],
        mask_digests=src["current_mask_digests"],
        geometry=[ref(a.geometry_contract)],
        patch=[src["patch"]],
        prototype_provenance=src["prototype_provenance"],
        temporal_runs=[
            r for r in src["temporal_runs"] if Path(r["path"]).name == "RUN.json"
        ],
        all_runs=[
            r for r in src["temporal_runs"] if Path(r["path"]).name == "ALL_RUNS.json"
        ],
        regions=src["regions"],
        ledger=src["ledger"],
        plan=src["plan"],
        face_source=src["face_source"],
        base=src["base"],
    )
    d["sources"] = {
        **original["input_sha256"],
        a.analysis: sha(a.analysis),
        a.geometry_contract: sha(a.geometry_contract),
        __file__: sha(__file__),
    }
    for rr in src["temporal_runs"]:
        d["sources"][rr["path"]] = rr["sha256"]
    d["normalization_receipt"] = dict(
        source_analysis=ref(a.analysis),
        code=ref(__file__),
        geometry_contract=ref(a.geometry_contract),
        numeric_values_changed=False,
        thresholds_changed=False,
        controls_preserved=True,
        all_arms_preserved=True,
    )
    out.write_text(json.dumps(d, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                out=str(out),
                active_bridges=len(selected),
                all_attempts=len(original["bridges"]),
                controls=len(original["controls"]),
            )
        )
    )


def members(r):
    return Counter(
        (
            str(i)
            for e in r["entities"]
            for i in e["observations"] + e.get("secondary_observations", [])
        )
    )


def apply_patch(base, proposals, regions):
    r = deepcopy(base)
    entities = {e["id"]: e for e in r["entities"]}
    obs = {str(o["observation_id"]): o for o in regions["observations"]}
    before = members(base)
    transfers = []
    added = []
    for p in proposals:
        for t in p.get("transfers", []):
            oid = str(t["observation_id"])
            old = t["from_entity"]
            new = t["to_entity"]
            assert oid in obs and new in entities and t["reason"] and t["evidence"]
            secondary = oid.startswith("S:")
            field = "secondary_observations" if secondary else "observations"
            value = obs[oid]["observation_id"]
            owners = [e["id"] for e in r["entities"] if value in e.get(field, [])]
            assert owners == ([] if old is None else [old]), (oid, owners, old)
            simultaneous = [
                j
                for j in entities[new]["observations"]
                + entities[new].get("secondary_observations", [])
                if str(j) != oid and obs[str(j)]["frame"] == obs[oid]["frame"]
            ]
            assert not simultaneous, (
                "New association has a simultaneous body",
                oid,
                new,
                simultaneous,
            )
            if old is not None:
                entities[old][field].remove(value)
            else:
                assert (
                    secondary
                ), "New observations must be existing secondary detections"
                added.append(oid)
            assert value not in entities[new].get(field, [])
            entities[new].setdefault(field, []).append(value)
            transfers.append(t)
        for field in [
            "additional_face_observations",
            "face_owner_overrides",
            "face_body_attachments",
            "observation_region_overrides",
            "observation_pose_overrides",
            "observation_box_overrides",
        ]:
            for key, value in p.get(field, {}).items():
                if field == "observation_region_overrides":
                    region = value["region"]
                    oid = str(key)
                    assert oid in obs and region["frame"] == obs[oid]["frame"]
                    assert (
                        installation_sha(region["mask_file"]) == region["mask_sha256"]
                    ), "Selected region mask changed"
                r.setdefault(field, {})[str(key)] = deepcopy(value)
    for oid, override in r.get("observation_region_overrides", {}).items():
        region = override["region"]
        box = list(region["crop_box"])
        previous = deepcopy(r.get("observation_box_overrides", {}).get(oid))
        r.setdefault("observation_box_overrides", {})[oid] = dict(
            effective_box=box,
            source_box=obs[oid]["source_box"],
            previous_override=previous,
            reason="Bounding rectangle of the accepted visible-region mask; not amodal full-body extent",
            region_mask_file=region["mask_file"],
            region_mask_sha256=region["mask_sha256"],
            source_frame=obs[oid]["frame"],
            manually_specified=False,
        )
    for e in r["entities"]:
        e["observations"].sort()
        e["secondary_observations"] = sorted(e.get("secondary_observations", []))
    r["body_observation_to_entity"] = {
        str(i): e["id"] for e in r["entities"] for i in e["observations"]
    }
    r["secondary_observation_to_entity"] = {
        str(i): e["id"] for e in r["entities"] for i in e["secondary_observations"]
    }
    assigned = set(r["secondary_observation_to_entity"])
    all_secondary = {k for k in obs if k.startswith("S:")}
    r["secondary_input_ids"] = sorted(all_secondary)
    r["secondary_unresolved"] = sorted(all_secondary - assigned)
    r["unconfirmed_secondary_boxes"] = [
        u
        for u in r.get("unconfirmed_secondary_boxes", [])
        if str(u["observation_id"]) not in assigned
    ]
    after = members(r)
    assert not before - after, "Existing observation lost"
    assert all((n == 1 for n in after.values())), "Nonexclusive observation ownership"
    assert set(after - before) == set(added)
    r["secondary_recovery"] = dict(
        added_observations=added,
        source="Existing canonical secondary observation ledger",
    )
    r["ownership_followup"] = dict(
        transfers=transfers,
        evidence_backed=True,
        face_identity_inherited_from_body=False,
        target_count_used=False,
        reference_used=False,
        labels_used=False,
    )
    for fid, override in r.get("face_owner_overrides", {}).items():
        if fid in r.get("face_node_to_entities", {}):
            r["face_node_to_entities"][fid] = (
                [] if override["entity"] is None else [override["entity"]]
            )
    return r


def installation_ref(p):
    return dict(path=str(p), sha256=installation_sha(p))


def run(
    root,
    base_path,
    source_ledger,
    regions,
    graph_path,
    anchor_path,
    make_current,
    native_root,
    sam_checkpoint,
):
    root = Path(root)
    base = installation_read(base_path)
    l = source_ledger
    reg = regions
    s = dict(model=l["model"], sample_id=l["sample_id"])
    obs = {str(o["id"]): o for o in l["observations"]}
    ready = installation_read(root / "EVIDENCE_READY.json")
    if ready["unresolved"]:
        raise ValueError(
            "Unresolved local region evidence; no partial silent installation"
        )
    config = sam_config(sam_checkpoint)
    installation_save(
        root / "recovered_faces/RESULT.json",
        dict(rows=[], reason="no_additional_face_observations_in_frozen_cold_stage"),
    )
    installation_save(
        root / "FACE_ENCODER_CONTROL.json",
        dict(passed=False, required=False, reason="no_additional_face_embeddings"),
    )
    bp = Path(base_path)
    proposals = []
    dependencies = []
    selected_ids = []
    checks = []
    for wd in ready["windows"]:
        w = Path(wd["window"])
        selected = Path(wd["regions"]).parent
        patch = Path(wd["patch"]).parent
        selection = installation_read(patch / "SELECTION.json")
        installation_save(patch / "SELECTION.original.json", selection)
        selection.update(
            base_sha256=installation_sha(bp),
            regions_sha256=installation_sha(wd["regions"]),
        )
        installation_save(patch / "SELECTION.json", selection)
        prop = w / "PROPOSALS.json"
        local_proposals.propose_ownership(
            Args(
                regions=str(selected),
                patch=str(patch),
                recovered_faces=str(root / "recovered_faces"),
                encoder_control=str(root / "FACE_ENCODER_CONTROL.json"),
                out=str(prop),
            ),
            bp,
            graph_path,
            anchor_path,
            s["model"],
            s["sample_id"],
        )
        if wd["closure"]:
            final = w / "PROPOSALS_WITH_BRIDGE.json"
            local_bridge_proposals.propose_bridges(
                Args(
                    association=str(prop),
                    bridge=wd["closure"],
                    regions=str(selected),
                    out=str(final),
                ),
                bp,
                anchor_path,
                s["model"],
                s["sample_id"],
            )
            prop = final
        pr = installation_read(prop)["rows"][0]
        rows = installation_read(wd["regions"])
        qr = installation_read(selected / "geometry/VALIDATION.json")
        geo = installation_ref(wd["geometry"])
        poses = installation_read(root / "pose_hypotheses.json")
        pr["observation_region_overrides"] = {}
        pr["observation_pose_overrides"] = {}
        for row in rows:
            oid = str(row["observation_id"])
            o = obs[oid]
            assert row["accepted_for_association"]
            selected_ids.append(oid)
            with np.load(row["mask_file"], allow_pickle=False) as z:
                (hh, ww) = map(int, z["shape"])
                mask = (
                    np.unpackbits(z["packed"], axis=-1)[:, :ww]
                    .reshape(hh, ww)
                    .astype(bool)
                )
            (yy, xx) = np.nonzero(mask)
            bb = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            (x, y, X, Y) = bb
            mp = root / "installed_masks" / (oid.replace(":", "_") + ".npz")
            mp.parent.mkdir(exist_ok=True)
            np.savez_compressed(mp, m0=np.packbits(mask[y:Y, x:X], axis=-1))
            source = Path(row["source_run"])
            route = row["selection_route"]
            audit = installation_read(route["source_audit"])
            code = [
                p
                for p in Path(__file__).resolve().parents[1].rglob("*.py")
                if installation_sha(p) == audit["code_sha256"]
            ]
            assert code, route
            ledger_candidates = [
                p for p in audit["source_hashes"] if p.endswith("ledger.json")
            ]
            assert len(ledger_candidates) == 1, ledger_candidates
            src = dict(
                model="SAM3.1-multiplex",
                method=(
                    "SAM3.1_actual_spatiotemporal_owned_components"
                    if row.get("temporal_predictions")
                    else "SAM3.1_actual_mask_owned_connected_components"
                ),
                checkpoint_sha256=config["checkpoint"]["sha256"],
                run_path=str(source / "RUN.json"),
                run_sha256=installation_sha(source / "RUN.json"),
                checkpoint_load_sha256=installation_sha(
                    source / "CHECKPOINT_LOAD_AUDIT.json"
                ),
                rows_sha256=installation_sha(source / "rows.json"),
                mask_sha256=row["raw_mask_sha256"],
                quality_path=str(selected / "geometry/VALIDATION.json"),
                quality_sha256=installation_sha(selected / "geometry/VALIDATION.json"),
                component_audit_path=route["source_audit"],
                component_audit_sha256=route["source_audit_sha256"],
                component_rows_path=route["source_rows"],
                component_rows_sha256=route["source_rows_sha256"],
                component_code_path=str(code[0]),
                component_ledger_path=ledger_candidates[0],
                derived_mask_sha256=row["mask_sha256"],
                selection_path=str(selected / "SELECTION.json"),
                selection_sha256=installation_sha(selected / "SELECTION.json"),
                selected_rows_path=str(selected / "rows.json"),
                selected_rows_sha256=installation_sha(selected / "rows.json"),
            )
            rr = dict(
                frame=o["frame"],
                observation_id=o["source_id"],
                crop_box=bb,
                mask_file=str(mp),
                mask_sha256=installation_sha(mp),
                mask_index=0,
                mask_space="crop",
                mask_shape=[Y - y, X - x],
                role=o["role"],
                mask_source=src,
            )
            pr["observation_region_overrides"][oid] = dict(
                region=rr,
                source_box=o["raw_box"],
                evidence=dict(
                    feature_status="needs_refresh",
                    feature_available=False,
                    previous_feature_not_reused=True,
                    video_sha256=l["video_sha256"],
                    geometry=geo,
                    residual_file=row["residual_file"],
                    residual_sha256=row["residual_sha256"],
                ),
                reason="Automatically generated SAM3.1 region with independent geometry and identity verification",
            )
            if oid in poses:
                pp = copy.deepcopy(poses[oid])
                pp.update(
                    region_mask_file=str(mp), region_mask_sha256=installation_sha(mp)
                )
                pr["observation_pose_overrides"][oid] = pp
        for t in pr["transfers"]:
            kind = G.REASON_KIND[t["reason"]]
            identity = dict(kind=kind)
            if kind in ["patch", "temporal"]:
                identity.update(
                    installation_ref(wd["patch"] if kind == "patch" else wd["closure"])
                )
            else:
                identity["face_id"] = t["evidence"]["canonical_face"]
            dependencies.append(
                dict(
                    observation_id=str(t["observation_id"]),
                    frame=t["evidence"].get(
                        "frame", obs[str(t["observation_id"])]["frame"]
                    ),
                    from_entity=t["from_entity"],
                    to_entity=t["to_entity"],
                    reason=t["reason"],
                    geometry=geo,
                    identity=identity,
                )
            )
        proposals.append(pr)
    for p in proposals:
        p["transfers"].sort(key=lambda t: t["from_entity"] is None)
    current = apply_patch(base, proposals, reg)
    cp = root / "candidate.json"
    installation_save(cp, current)
    cl = make_current(current)
    by = {o["id"]: o for o in cl["observations"]}
    pixelcheck = CG.check_ledger(cl, native_root, config)
    installation_save(root / "INSTALLED_PIXEL_CHECK.json", pixelcheck)
    assert pixelcheck["state"] == "passed", pixelcheck["failures"]
    for wd in ready["windows"]:
        for r in installation_read(wd["regions"]):
            oid = str(r["observation_id"])
            G.geometry(installation_ref(wd["geometry"]), oid, by[oid], cl, config)
    for t in dependencies:
        oid = t["observation_id"]
        (_, md) = G.geometry(t["geometry"], oid, by[oid], cl, config)
        ident = t["identity"]
        kind = ident["kind"]
        if kind == "patch":
            proof = G.patch(
                {k: ident[k] for k in ["path", "sha256"]},
                oid,
                by[oid],
                t["to_entity"],
                cl,
                md,
            )
        elif kind == "temporal":
            proof = G.temporal(
                {k: ident[k] for k in ["path", "sha256"]},
                oid,
                by[oid],
                t["to_entity"],
                cl,
                config,
                md,
            )
        else:
            f = cl["faces"][ident["face_id"]]
            assert (
                f["entity"] == t["to_entity"]
                and str(f["body_observation_id"]) == oid
                and (f["attachment_status"] == "attached")
            )
            proof = dict(face=ident["face_id"])
        checks.append(dict(observation=oid, kind=kind, proof=proof))
    attachments = []
    for p in proposals:
        for fid, row in p["face_body_attachments"].items():
            oid = str(row["observation_id"])
            f = cl["faces"][fid]
            assert (
                f["entity"] == row["entity"]
                and str(f["body_observation_id"]) == oid
                and (f["attachment_status"] == "attached")
            )
            attachments.append(
                dict(face_id=fid, observation_id=oid, entity=row["entity"])
            )
    current["cold_local_evidence"] = dict(
        schema="fresh_sam31_ownership_evidence_v1",
        base=installation_ref(base_path),
        candidate_ledger_sha256=hashlib.sha256(
            json.dumps(cl, sort_keys=True).encode()
        ).hexdigest(),
        pixels=installation_ref(root / "INSTALLED_PIXEL_CHECK.json"),
        transfers=dependencies,
        verified=checks,
        face_attachments=attachments,
        selected_observations=selected_ids,
        labels_used=False,
        reference_used=False,
        target_used=False,
    )
    installation_save(root / "INSTALLED.json", current)
    installation_save(
        root / "INSTALL_STATUS.json",
        dict(
            state="complete",
            transfers=len(checks),
            regions=len(selected_ids),
            faces=len(attachments),
            result=installation_ref(root / "INSTALLED.json"),
        ),
    )
    return (current, cl)


os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
from evaluation.models import full_precision

local_patch_features_read = lambda p: json.loads(Path(p).read_text())


def local_patch_features_sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def local_patch_features_save(p, d):
    Path(p).write_text(json.dumps(d, indent=2) + "\n")


def fullmask(region, obs, H, W):
    (m, b) = region.load(obs)
    (x, y, X, Y) = b
    out = np.zeros((H, W), bool)
    out[y:Y, x:X] = m
    return out


@full_precision
def local_patch_features_run(a, checkpoint):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    l = local_patch_features_read(a.ledger)
    prior = local_patch_features_read(a.prior_patch)
    assert prior["model"] == l["model"] and prior["sample_id"] == l["sample_id"]
    assert local_patch_features_sha(l["video"]) == l["video_sha256"]
    obs = {o["id"]: o for o in l["observations"]}
    regions = Regions(l["source_root"])
    selected = []
    audit = []
    (H, W) = (l["height"], l["width"])
    masks = {}
    features = []
    if not a.prototype_cache:
        for old in prior["features"]:
            if old["role"] != "prototype":
                continue
            oid = str(old["observation_id"])
            o = obs[oid]
            e = o["current_assignment"]["entity"]
            why = []
            if e != old["entity"]:
                why.append("current_owner_differs_from_frozen_prototype")
            fs = [
                f
                for f in l["faces"].values()
                if f["frame"] == old["frame"]
                and max((abs(x - y) for (x, y) in zip(f["face_box"], old["face_box"])))
                < 0.1
                and (f["entity"] == e)
            ]
            if len(fs) != 1:
                why.append("current_independent_face_not_unique")
            if regions.load(o) is None:
                why.append("current_region_missing")
                m = None
            else:
                m = fullmask(regions, o, H, W)
                if OLD.core(m, old["face_box"]) < 0.5:
                    why.append("owned_face_not_in_current_mask")
                other = [
                    f["face_id"]
                    for f in l["faces"].values()
                    if f["frame"] == o["frame"]
                    and f["entity"] != e
                    and (OLD.core(m, f["face_box"]) >= 0.5)
                ]
                if other:
                    why.append("foreign_face_in_current_mask")
            audit.append(
                dict(
                    observation=oid,
                    current_entity=e,
                    frozen_entity=old["entity"],
                    accepted=not why,
                    rejections=why,
                )
            )
            if not why:
                selected.append(
                    dict(
                        role="prototype",
                        observation_id=old["observation_id"],
                        frame=old["frame"],
                        entity=e,
                        face_box=old["face_box"],
                    )
                )
                masks[oid] = m
    else:
        cache = local_patch_features_read(Path(a.prototype_cache) / "RESULT.json")
        assert cache["input_ledger_sha256"] == local_patch_features_sha(
            a.ledger
        ) and cache["prior_patch_sha256"] == local_patch_features_sha(a.prior_patch)
        for idx, r in enumerate(cache["features"]):
            assert r["role"] == "prototype"
            p = Path(a.prototype_cache) / f"feature_{idx:03d}.npz"
            assert local_patch_features_sha(p) == r["feature_sha256"]
            with np.load(p) as z:
                features.append(dict(**r, vectors=z["vectors"], xy=z["xy"]))
        audit = cache["prototype_audit"]
    if a.regions:
        source = local_patch_features_read(a.regions)
        new = source["rows"] if isinstance(source, dict) else source
        for rr in new:
            if not rr.get("accepted_for_association", rr.get("accepted", False)):
                continue
            oid = str(rr["observation_id"])
            o = obs[oid]
            assert o["frame"] == rr["frame"]
            mp = rr["mask_file"]
            assert local_patch_features_sha(mp) == rr["mask_sha256"]
            with np.load(mp) as z:
                (h, w) = map(int, z["shape"])
                m = (
                    np.unpackbits(z["packed"], axis=-1)[:, :w]
                    .reshape(h, w)
                    .astype(bool)
                )
            assert m.shape == (H, W)
            masks[oid] = m
            selected.append(
                dict(
                    role="query",
                    observation_id=rr["observation_id"],
                    frame=rr["frame"],
                    entity=None,
                    source_region=rr,
                )
            )
    assert len(selected) + len(features) >= 0
    local_patch_features_save(
        out / "SELECTION.json",
        dict(
            selected=selected,
            prototype_audit=audit,
            prior_patch_sha256=local_patch_features_sha(a.prior_patch),
            input_ledger_sha256=local_patch_features_sha(a.ledger),
            regions_sha256=local_patch_features_sha(a.regions) if a.regions else None,
            reference_used=False,
            target_count_used=False,
            labels_used=False,
        ),
    )
    model = (
        AutoModel.from_pretrained(checkpoint, local_files_only=True).to("cpu").eval()
    )
    proc = AutoImageProcessor.from_pretrained(
        checkpoint, local_files_only=True, use_fast=True
    )
    cap = cv2.VideoCapture(l["video"])
    images = {}
    fresh = 0
    for r in selected:
        oid = str(r["observation_id"])
        o = obs[oid]
        f = r["frame"]
        if f not in images:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            (ok, im) = cap.read()
            assert ok
            images[f] = im
        det = dict(box=o["box"], keypoints=o["pose"])
        (crop, valid, meta) = OLD.pack(images[f], masks[oid], det)
        idx = np.flatnonzero(valid.reshape(-1))
        inp = proc(
            images=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        ).to("cpu")
        with torch.inference_mode():
            v = model(**inp).last_hidden_state[0, -784:].float().cpu().numpy()
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-09)
        vectors = v[idx]
        xy = np.stack([(idx % 28 + 0.5) / 28, (idx // 28 + 0.5) / 28], 1)
        q = {k: v for (k, v) in r.items() if k != "source_region"}
        q.update(
            meta,
            source_mask_digest=hashlib.sha256(
                np.packbits(masks[oid], axis=-1).tobytes()
            ).hexdigest(),
            source_pose_sha256=hashlib.sha256(
                json.dumps(o["pose"]).encode()
            ).hexdigest(),
            source_frame_bgr_sha256=hashlib.sha256(images[f].tobytes()).hexdigest(),
            input_crop_bgr_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
            vectors=vectors,
            xy=xy,
        )
        features.append(q)
        fresh += 1
        print(
            json.dumps(
                dict(
                    encoded=fresh, observation=oid, role=r["role"], tokens=len(vectors)
                )
            ),
            flush=True,
        )
    cap.release()
    for n, q in enumerate(features):
        p = out / f"feature_{n:03d}.npz"
        np.savez_compressed(p, vectors=q["vectors"], xy=q["xy"])
        q["feature_sha256"] = local_patch_features_sha(p)
    results = []
    entities = sorted(
        {
            o["current_assignment"]["entity"]
            for o in obs.values()
            if o["current_assignment"]["entity"] is not None
        }
    )
    physical = []
    pb = local_patch_features_read(a.physical_base)
    preowner = {str(k): v for (k, v) in pb["body_observation_to_entity"].items()}
    preowner.update(pb.get("secondary_observation_to_entity", {}))
    if a.regions:
        import itertools

        for aa, bb in itertools.combinations(new, 2):
            if (
                aa["frame"] != bb["frame"]
                or str(aa["observation_id"]) not in masks
                or str(bb["observation_id"]) not in masks
            ):
                continue
            (oa, ob) = (obs[str(aa["observation_id"])], obs[str(bb["observation_id"])])
            physical.append(
                PH.assess_pair(
                    aa,
                    bb,
                    dict(keypoints=oa["pose"]),
                    dict(keypoints=ob["pose"]),
                    masks[str(aa["observation_id"])],
                    masks[str(bb["observation_id"])],
                )
            )
        local_patch_features_save(
            out / "PHYSICAL_BODY_EXCLUSION.json",
            dict(
                policy=PH.POLICY,
                checks=physical,
                source_base=a.physical_base,
                source_base_sha256=local_patch_features_sha(a.physical_base),
                region_sha256=local_patch_features_sha(a.regions),
                code_sha256=local_patch_features_sha(PH.__file__),
                reason="Same frozen rule replayed on new SAM3.1 masks; pre-followup owners prevent circular use of old SAM2-supported tail assignments.",
            ),
        )
        for q in features:
            if q["role"] != "query":
                continue
            oid = str(q["observation_id"])
            scores = []
            for e in entities:
                foreign = [
                    f["face_id"]
                    for f in l["faces"].values()
                    if f.get("namespace") == "canonical_face"
                    and f["frame"] == q["frame"]
                    and (f["entity"] == e)
                    and (
                        str(f.get("geometric_body_candidate", f["body_observation_id"]))
                        != oid
                    )
                    and (OLD.core(masks[oid], f["face_box"]) == 0)
                ]
                body_exclusions = [
                    c
                    for c in physical
                    if c["independent"]
                    and (
                        str(c["observation_id"]) == oid
                        and preowner.get(str(c["competitor_observation_id"])) == e
                        or (
                            str(c["competitor_observation_id"]) == oid
                            and preowner.get(str(c["observation_id"])) == e
                        )
                    )
                ]
                compare = [
                    dict(
                        prototype_observation=p["observation_id"],
                        prototype_frame=p["frame"],
                        **OLD.compare(p, q),
                    )
                    for p in features
                    if p["role"] == "prototype" and p["entity"] == e
                ]
                positive = [x for x in compare if x.get("positive")]
                score = (
                    float(np.median([x["median_inlier_cos"] for x in positive]))
                    if positive
                    else None
                )
                scores.append(
                    dict(
                        entity=e,
                        legal=not (foreign or body_exclusions),
                        independent_cooccurring_faces=foreign,
                        independent_cooccurring_bodies=body_exclusions,
                        comparisons=compare,
                        positive_prototypes=len(positive),
                        positive_score=score,
                    )
                )
            rank = sorted(
                [x for x in scores if x["legal"] and x["positive_score"] is not None],
                key=lambda r: -r["positive_score"],
            )
            margin = (
                rank[0]["positive_score"] - rank[1]["positive_score"]
                if len(rank) > 1
                else None
            )
            passed = bool(
                rank
                and rank[0]["positive_prototypes"]
                >= OLD.C1_POLICY["minimum_pair_support"]
                and (
                    rank[0]["positive_score"] >= OLD.C1_POLICY["minimum_inlier_cosine"]
                )
                and (margin is None or margin >= OLD.C1_POLICY["unique_margin"])
            )
            results.append(
                dict(
                    observation_id=q["observation_id"],
                    frame=q["frame"],
                    scores=scores,
                    best_legal=rank[0]["entity"] if rank else None,
                    margin=margin,
                    patch_gate_passed=passed,
                )
            )
    weights = {
        str(p): local_patch_features_sha(p)
        for p in Path(checkpoint).iterdir()
        if p.suffix in [".safetensors", ".json", ".bin"]
    }
    result = dict(
        model=l["model"],
        sample_id=l["sample_id"],
        video_sha256=l["video_sha256"],
        policy=OLD.C1_POLICY,
        prototype_audit=audit,
        features=[
            {k: v for (k, v) in r.items() if k not in ["vectors", "xy"]}
            for r in features
        ],
        results=results,
        input_ledger=a.ledger,
        input_ledger_sha256=local_patch_features_sha(a.ledger),
        prior_patch=a.prior_patch,
        prior_patch_sha256=local_patch_features_sha(a.prior_patch),
        new_inferences=fresh,
        reused_inferences=len(features) - fresh,
        prototype_cache=a.prototype_cache,
        regions_path=a.regions,
        regions_sha256=local_patch_features_sha(a.regions) if a.regions else None,
        device="cpu",
        weights=weights,
        code_sha256=local_patch_features_sha(__file__),
        frozen_pack_code_sha256=local_patch_features_sha(OLD.__file__),
        comparison_code_sha256=local_patch_features_sha(
            OLD.compare.__code__.co_filename
        ),
        seconds=time.time() - start,
        reference_used=False,
        target_count_used=False,
        labels_used=False,
        physical_ownership_changed=False,
        physical_body_conflict_recheck_required=False,
        physical_body_exclusion_path=(
            str(out / "PHYSICAL_BODY_EXCLUSION.json") if a.regions else None
        ),
        physical_body_exclusion_sha256=(
            local_patch_features_sha(out / "PHYSICAL_BODY_EXCLUSION.json")
            if a.regions
            else None
        ),
    )
    local_patch_features_save(out / "RESULT.json", result)
    print(
        json.dumps(
            dict(
                state="complete",
                new_inferences=fresh,
                reused=len(features) - fresh,
                seconds=result["seconds"],
                rows=[
                    dict(
                        observation=r["observation_id"],
                        winner=r["best_legal"],
                        margin=r["margin"],
                        patch_gate_passed=r["patch_gate_passed"],
                    )
                    for r in results
                ],
            )
        )
    )


def owner_hypotheses(ledger, base, plan, patch):
    obs = {str(o["id"]): o for o in ledger["observations"]}
    owners = {str(o["id"]): o["current_assignment"]["entity"] for o in obs.values()}
    decision = {
        str(q["observation_id"]): q["best_legal"]
        for q in patch["results"]
        if q["patch_gate_passed"]
    }
    for task in plan["tasks"]:
        for face in task["owned_faces"]:
            matches = [
                fid
                for (fid, f) in ledger["faces"].items()
                if f["namespace"] == "canonical_face"
                and f["frame"] == face["frame"]
                and (
                    max((abs(x - y) for (x, y) in zip(f["face_box"], face["box"])))
                    < 0.1
                )
            ]
            fid = matches[0] if len(matches) == 1 else None
            entities = base.get("face_node_to_entities", {}).get(fid, [])
            if len(entities) == 1:
                oid = str(task["observation_id"])
                if oid in decision and decision[oid] != entities[0]:
                    decision.pop(oid, None)
                else:
                    decision[oid] = entities[0]
    owners.update(decision)
    filled = []
    for task in plan["tasks"]:
        oid = str(task["observation_id"])
        if oid in decision:
            continue
        candidates = [
            str(q["observation_id"])
            for q in plan["tasks"]
            if str(q["observation_id"]) in decision
            and q["source_role"] == task["source_role"]
            and (obs[str(q["observation_id"])]["source_pid"] == obs[oid]["source_pid"])
        ]
        left = [x for x in candidates if obs[x]["frame"] < task["frame"]]
        right = [x for x in candidates if obs[x]["frame"] > task["frame"]]
        if left and right:
            x = max(left, key=lambda x: obs[x]["frame"])
            y = min(right, key=lambda x: obs[x]["frame"])
            if decision[x] == decision[y] and obs[y]["frame"] - obs[x]["frame"] == 2:
                owners[oid] = decision[x]
                filled.append(
                    dict(
                        observation=oid,
                        left=x,
                        right=y,
                        hypothesis=owners[oid],
                        identity_not_yet_accepted=True,
                    )
                )
    return dict(
        owners=owners,
        independent_endpoints=decision,
        interpolated_hypotheses=filled,
        used_only_to_generate_region_candidates=True,
    )


def local_tail_run(
    root,
    base_path,
    prototype_selection,
    face_quality,
    native_root,
    sam_checkpoint,
    body_checkpoint,
):
    root = Path(root)
    base_path = str(base_path)
    prototype_selection = str(prototype_selection)
    ledger_path = str(root / "hypothesis_ledger.json")
    ledger = local_tail_read(ledger_path)
    base = local_tail_read(base_path)
    status = local_tail_read(root / "MODEL_STATUS.json")
    if status["state"] != "complete":
        raise RuntimeError("Local model evidence is incomplete")
    cfg = config(sam_checkpoint)
    verified = local_pixel_guard.check_ledger(ledger, native_root, cfg)
    local_tail_save(root / "NATIVE_PROVENANCE.json", verified)
    if verified["state"] != "passed":
        raise ValueError(
            "Actual source mask provenance failed; retained rejected receipt"
        )
    prototypes = root / "prototypes"
    common = dict(
        ledger=ledger_path, prior_patch=prototype_selection, physical_base=base_path
    )
    local_patch_features_run(
        Args(**common, out=str(prototypes), regions=None, prototype_cache=None),
        body_checkpoint,
    )
    proof = []
    byid = {str(r["observation"]): r for r in verified["observations"]}
    for feature in local_tail_read(prototypes / "RESULT.json")["features"]:
        source = byid[str(feature["observation_id"])]
        assert source["status"] == "verified_SAM3.1_pixels"
        assert source["packed_pixel_sha256"] == feature["source_mask_digest"]
        proof.append(
            dict(
                observation=feature["observation_id"],
                packed_pixel_sha256=source["packed_pixel_sha256"],
                feature_source_mask_digest=feature["source_mask_digest"],
            )
        )
    local_tail_save(
        prototypes / "SAM31_PROVENANCE.json",
        dict(
            all_sam31=True,
            observations=proof,
            source=dict(
                path=str(root / "NATIVE_PROVENANCE.json"),
                sha256=local_tail_sha(root / "NATIVE_PROVENANCE.json"),
            ),
            features=dict(
                path=str(prototypes / "RESULT.json"),
                sha256=local_tail_sha(prototypes / "RESULT.json"),
            ),
        ),
    )
    ready = []
    pending = list(status.get("unresolved", []))
    for folder in sorted(root.glob("window_*")):
        models = local_tail_read(folder / "MODELS_DONE.json")
        spatial = folder / "spatial"
        plan_path = str(folder / "PLAN.json")
        plan = local_tail_read(plan_path)["plans"][0]
        if len(local_tail_read(spatial / "rows.json")) != len(plan["tasks"]):
            pending.append(
                dict(window=str(folder), reason="no_complete_spatial_candidate_set")
            )
            continue
        initial = folder / "initial_patches"
        local_patch_features_run(
            Args(
                **common,
                prototype_cache=str(prototypes),
                regions=str(spatial / "rows.json"),
                out=str(initial),
            ),
            body_checkpoint,
        )
        hypothesis = owner_hypotheses(
            ledger, base, plan, local_tail_read(initial / "RESULT.json")
        )
        hp = folder / "SPATIAL_OWNER_HYPOTHESES.json"
        local_tail_save(hp, hypothesis)
        temporal = folder / "intersections"
        if models["temporal"]:
            local_temporal_intersection.intersect_temporal(
                Args(
                    ledger=ledger_path,
                    plan=plan_path,
                    static_audit=str(spatial / "AUDIT.json"),
                    patch=str(initial / "RESULT.json"),
                    out=str(temporal),
                    temporal_runs=models["temporal"],
                ),
                hypothesis["owners"],
            )
            audit = local_tail_read(temporal / "AUDIT.json")
            audit["source_hashes"][str(hp)] = local_tail_sha(hp)
            local_tail_save(temporal / "AUDIT.json", audit)
        else:
            local_tail_save(temporal / "rows.json", [])
            local_tail_save(
                temporal / "AUDIT.json",
                dict(candidates=[], not_eligible_for_frozen_single_frame_gap=True),
            )
            local_tail_save(
                temporal / "STATUS.json",
                dict(state="not_eligible", actual_model_failure=False),
            )
        selected = folder / "selected"
        local_selection.select_routes(
            Args(spatial=str(spatial), temporal=str(temporal), out=str(selected))
        )
        local_validation.validate_regions(
            Args(
                regions=str(selected),
                ledger=ledger_path,
                plan=plan_path,
                out=str(selected / "geometry"),
            )
        )
        quality = local_tail_read(selected / "geometry/VALIDATION.json")
        if not quality["adoption_ready"]:
            raise ValueError(
                "Selected local geometry rejected; preserve source observations"
            )
        from evaluation.detection.local_ownership_ops import (
            evidence as local_region_quality,
        )

        contract = dict(
            schema="independent_sam31_geometry_validation_v1",
            adoption_ready=True,
            quality=local_ownership_guard.QUALITY,
            geometry_implementation=local_region_quality.__file__,
            geometry_sha256=local_tail_sha(local_region_quality.__file__),
            rows=[],
        )
        for row in quality["rows"]:
            source = next(
                (
                    q
                    for q in local_tail_read(selected / "rows.json")
                    if str(q["observation_id"]) == str(row["observation_id"])
                )
            )
            contract["rows"].append(
                dict(
                    row,
                    rejections=[],
                    mask_path=source["mask_file"],
                    sameframe_competition=row["sameframe_mask_competition"],
                )
            )
        gc = selected / "geometry/CONTRACT.json"
        local_tail_save(gc, contract)
        final = folder / "final_patches"
        local_patch_features_run(
            Args(
                **common,
                prototype_cache=str(prototypes),
                regions=str(selected / "rows.json"),
                out=str(final),
            ),
            body_checkpoint,
        )
        closure = None
        if models["temporal"]:
            cl = folder / "closure"
            validate_closure(
                Args(
                    ledger=ledger_path,
                    base=base_path,
                    plan=plan_path,
                    regions=str(selected),
                    patch=str(final / "RESULT.json"),
                    geometry=str(selected / "geometry/VALIDATION.json"),
                    prototype_provenance=str(prototypes / "SAM31_PROVENANCE.json"),
                    out=str(cl),
                    temporal_runs=models["temporal"],
                ),
                str(Path(__file__).with_name("local_closure_policy.json")),
                str(face_quality),
            )
            closure = cl / "PROOF.json"
            build_contract(
                Args(
                    analysis=str(cl / "ANALYSIS.json"),
                    geometry_contract=str(gc),
                    out=str(closure),
                )
            )
        ready.append(
            dict(
                window=str(folder),
                regions=str(selected / "rows.json"),
                geometry=str(gc),
                patch=str(final / "RESULT.json"),
                closure=str(closure) if closure else None,
            )
        )
    result = dict(
        state="complete",
        windows=ready,
        unresolved=pending,
        labels_used=False,
        reference_used=False,
        target_used=False,
    )
    local_tail_save(root / "EVIDENCE_READY.json", result)
    return result


from evaluation.detection.observations import Regions
from evaluation.detection.observations import (
    observation_contract_sha as installation_sha,
)
from evaluation import read as installation_read
from evaluation import save as installation_save
from evaluation.detection.local_ownership_ops.sam_probes import config as sam_config
from evaluation.detection.local_ownership_ops import selection as local_proposals
from evaluation.detection.local_ownership_ops import selection as local_bridge_proposals
from evaluation.detection.local_ownership_ops import ownership as G
from evaluation.detection.local_ownership_ops import ownership as CG
from evaluation.detection.local_ownership_ops import evidence as OLD
from evaluation.detection import geometry as PH
from evaluation import read as local_tail_read
from evaluation import save as local_tail_save
from evaluation.detection.observations import observation_contract_sha as local_tail_sha
from evaluation.detection.local_ownership_ops import ownership as local_pixel_guard
from evaluation.detection.local_ownership_ops import ownership as local_ownership_guard
from evaluation.detection.local_ownership_ops import (
    selection as local_temporal_intersection,
)
from evaluation.detection.local_ownership_ops import selection as local_selection
from evaluation.detection.local_ownership_ops import selection as local_validation
from evaluation.detection.local_ownership_ops.sam_probes import config
