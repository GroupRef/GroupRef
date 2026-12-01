from collections import Counter
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import collections
import copy
import cv2
import hashlib
import itertools
import json
import math
import numpy as np
import statistics
import sys

SCHEMA = "entity_scope_evidence_v1"
SCOPE_POLICY_ID = "frozen_scope_semantics"
POLICY = dict(
    persistent_coverage=0.75,
    face_seconds=0.5,
    face_samples=4,
    moderate_face_laplacian=75.0,
    moderate_fraction=0.5,
    contrast=8.0,
    clear_face_laplacian=100.0,
    clear_fraction=0.75,
    wrist_seconds=0.5,
    wrist_median_speed=0.5,
    ankle_seconds=0.5,
    ankle_depth_gap=0.2,
    core_ankle_count=2,
    depth_conflict_fraction=0.75,
    transit_coverage=0.6,
    transit_displacement=0.15,
    transit_monotonic_fraction=0.75,
    transit_overlap_seconds=0.3,
    core_emergence_alternative=True,
)
MODES = (
    "observed",
    "withhold_face_witness",
    "ignore_clarity_keep_visibility",
    "ignore_visibility_keep_measured_clarity",
    "remove_face_conditions",
)


def face_witness(quality, mode="observed"):
    assert mode in MODES
    samples = [s for s in quality.get("samples", []) if s.get("valid", True)]
    visible = (
        quality.get("owned_face_seconds", 0) >= POLICY["face_seconds"]
        and len(samples) >= POLICY["face_samples"]
    )
    enough_content = bool(samples)

    def passes(level, fraction):
        return sum(
            (
                s["lap64"] >= level and s["contrast64"] >= POLICY["contrast"]
                for s in samples
            )
        ) >= math.ceil(fraction * len(samples))

    measured = dict(
        moderate=enough_content
        and passes(POLICY["moderate_face_laplacian"], POLICY["moderate_fraction"]),
        clear=enough_content
        and passes(POLICY["clear_face_laplacian"], POLICY["clear_fraction"]),
    )
    if mode == "withhold_face_witness":
        q = dict(moderate=False, clear=False)
    elif mode == "ignore_clarity_keep_visibility":
        q = dict(moderate=visible, clear=visible)
    elif mode == "ignore_visibility_keep_measured_clarity":
        q = measured
    elif mode == "remove_face_conditions":
        q = dict(moderate=True, clear=True)
    else:
        q = {k: bool(visible and v) for (k, v) in measured.items()}
    return dict(
        effective=q,
        measured_clarity=measured,
        enough_face_visibility=visible,
        sampled_faces=len(samples),
        mode=mode,
        hypothetical=mode != "observed",
    )


def activity(shot):
    return all(
        (
            shot.get("wrist", {}).get(j, {}).get("seconds", 0)
            >= POLICY["wrist_seconds"]
            and (shot.get("wrist", {}).get(j, {}).get("median_speed") or 0)
            >= POLICY["wrist_median_speed"]
            for j in ["9", "10"]
        )
    )


def decide_scope(
    entity_evidence, fps, mode="observed", routes=("activity", "depth", "transit")
):
    assert entity_evidence["schema"] == SCHEMA
    q = face_witness(entity_evidence["identity_visibility"]["quality"], mode)
    (retain, depth, transit, shot_decisions) = ([], [], [], [])
    shots = entity_evidence["face_evidence"]["shots"]
    for s in shots:
        active = activity(s)
        coverage = s["coverage"] >= POLICY["persistent_coverage"]
        work = coverage and q["effective"]["moderate"] and active
        rescue = bool(s["newly_excluded"] and work)
        if rescue:
            retain.append(s["shot"])
        gaps = [
            r
            for r in s["ankles"].get("core_gap_rows", [])
            if r["core_count"] >= POLICY["core_ankle_count"]
        ]
        far = len(gaps) / fps >= POLICY["ankle_seconds"] and sum(
            (r["gap"] >= POLICY["ankle_depth_gap"] for r in gaps)
        ) >= math.ceil(POLICY["depth_conflict_fraction"] * len(gaps))
        far_exclusion = bool(
            s["spatial_only"] and far and (not (work or q["effective"]["clear"]))
        )
        if far_exclusion:
            depth.append(s["shot"])
        t = s["trajectory"]
        passage = (
            len(s.get("core_entities", [])) >= 2
            and s["coverage"] < POLICY["transit_coverage"]
            and (abs(t["net_dx"]) >= POLICY["transit_displacement"])
            and (t["monotonic_fraction"] >= POLICY["transit_monotonic_fraction"])
            and t["boundary_exit"]
            and t["exit_before_shot_end"]
            and (
                t["box_overlap_core_seconds"] >= POLICY["transit_overlap_seconds"]
                or t.get("core_emergence", {}).get("supported", False)
            )
            and (t.get("foreground_height_ratio", 0) >= 1.0)
            and (not active)
        )
        if passage:
            transit.append(s["shot"])
        shot_decisions.append(
            dict(
                shot=s["shot"],
                historical_rescue_eligible=s["newly_excluded"],
                coverage_pass=coverage,
                both_wrist_activity=active,
                moderate_face=q["effective"]["moderate"],
                active_retention_witness=work,
                retention_trigger=rescue,
                spatial_only_inherited=s["spatial_only"],
                measured_depth_conflict=bool(far),
                depth_exclusion_trigger=far_exclusion,
                transit_exclusion_trigger=bool(passage),
            )
        )
    before = bool(entity_evidence["historical_scope"]["prior_counted"])
    after = before
    reasons = []
    if "activity" in routes and retain:
        after = True
        reasons.append("persistent_moderate_face_with_articulated_upper_limbs")
    observed = {s["shot"] for s in shots if s["frames"] > 0}
    if "depth" in routes and observed and (observed <= set(depth)):
        after = False
        reasons.append("spatial_only_rescue_contradicted_by_actual_ankle_depth")
    if "transit" in routes and len(observed) == 1 and (observed <= set(transit)):
        after = False
        reasons.append("foreground_boundary_transit_proxy")
    return dict(
        policy_id=SCOPE_POLICY_ID,
        entity=entity_evidence["entity"],
        before=before,
        counted=after,
        changed=after != before,
        reasons=reasons,
        quality=q,
        shot_decisions=shot_decisions,
        activity_shots=retain,
        depth_conflict_shots=depth,
        transit_shots=transit,
        final_basis="evaluated_proxy_rule" if reasons else "inherited_prior_counted",
        semantic_main_or_background="unknown",
        reference_identity_match="not_evaluated",
        counterfactual=mode != "observed",
        physical_entity_or_observation_changed=False,
    )


def make_entity_evidence(entity, feature, visibility, physical, historical, provenance):
    return dict(
        schema=SCHEMA,
        entity=entity["id"],
        physical=deepcopy(physical),
        identity_visibility=dict(
            **deepcopy(visibility),
            quality=deepcopy(feature["quality"]),
            reference_identity_match="not_evaluated",
            absence_of_face_does_not_imply_absence_of_person=True
        ),
        historical_scope=dict(
            prior_counted=bool(feature["counted_before"]), **deepcopy(historical)
        ),
        face_evidence=dict(shots=deepcopy(feature["shots"])),
        provenance=deepcopy(provenance),
        missing_semantic_evidence=dict(
            text_role="not_evaluated",
            group_participation="unknown",
            semantic_foreground_role="unknown",
            independently_validated_region_purity="unknown",
        ),
        physical_observation_retention_independent_of_scope=True,
    )


POLICY_ID = "activity_retention_without_laplacian"


def decide(entity_evidence, fps, routes=("activity", "depth", "transit")):
    original = decide_scope(entity_evidence, fps, "observed", routes)
    out = deepcopy(original)
    q = entity_evidence["identity_visibility"]["quality"]
    samples = [s for s in q.get("samples", []) if s.get("valid", True)]
    visible = (
        q.get("owned_face_seconds", 0) >= POLICY["face_seconds"]
        and len(samples) >= POLICY["face_samples"]
    )
    contrast = bool(samples) and sum(
        (s["contrast64"] >= POLICY["contrast"] for s in samples)
    ) >= math.ceil(POLICY["moderate_fraction"] * len(samples))
    activity_face = bool(visible and contrast)
    retain = []
    shot_decisions = []
    for s, oldshot in zip(
        entity_evidence["face_evidence"]["shots"], original["shot_decisions"]
    ):
        work = (
            s["coverage"] >= POLICY["persistent_coverage"]
            and activity_face
            and activity(s)
        )
        rescue = bool(s["newly_excluded"] and work)
        if rescue:
            retain.append(s["shot"])
        z = deepcopy(oldshot)
        z["activity_face_visible_contrast"] = activity_face
        z["active_retention_witness"] = work
        z["retention_trigger"] = rescue
        shot_decisions.append(z)
    after = original["before"]
    reasons = []
    if "activity" in routes and retain:
        after = True
        reasons.append("persistent_visible_contrast_face_with_articulated_upper_limbs")
    observed = {
        s["shot"] for s in entity_evidence["face_evidence"]["shots"] if s["frames"] > 0
    }
    if (
        "depth" in routes
        and observed
        and (observed <= set(original["depth_conflict_shots"]))
    ):
        after = False
        reasons.append("spatial_only_rescue_contradicted_by_actual_ankle_depth")
    if (
        "transit" in routes
        and len(observed) == 1
        and (observed <= set(original["transit_shots"]))
    ):
        after = False
        reasons.append("foreground_boundary_transit_proxy")
    out.update(
        policy_id=POLICY_ID,
        counted=after,
        changed=after != original["before"],
        reasons=reasons,
        activity_shots=retain,
        shot_decisions=shot_decisions,
        counterfactual=False,
        candidate=True,
        formal_adopted=False,
        activity_face_witness=dict(
            visibility_pass=visible,
            contrast_fraction_pass=contrast,
            enabled=activity_face,
            laplacian_used=False,
        ),
        original_s2_counted=original["counted"],
        different_from_original_s2=after != original["counted"],
        final_basis="evaluated_proxy_rule" if reasons else "inherited_prior_counted",
    )
    assert out["quality"] == original["quality"]
    assert (
        out["depth_conflict_shots"] == original["depth_conflict_shots"]
        and out["transit_shots"] == original["transit_shots"]
    )
    return out


def decide_feature(feature, fps, routes=("activity", "depth", "transit")):
    ev = dict(
        schema=SCHEMA,
        entity=feature["entity"],
        identity_visibility=dict(quality=feature["quality"]),
        face_evidence=dict(shots=feature["shots"]),
        historical_scope=dict(prior_counted=bool(feature["counted_before"])),
    )
    return decide(ev, fps, routes)


def apply(base, evidence, routes=("activity", "depth", "transit")):
    assert evidence["video_sha256"] == base["video_sha256"]
    result = deepcopy(base)
    byid = {e["id"]: e for e in result["entities"]}
    decisions = []
    assert set(byid) == {e["entity"] for e in evidence["entities"]}
    for f in evidence["entities"]:
        assert bool(byid[f["entity"]]["counted"]) == bool(
            f["counted_before"]
        ), "Scope needs fresh prepolicy evidence"
        d = decide_feature(f, evidence["fps"], routes)
        byid[f["entity"]]["counted"] = d["counted"]
        d["after"] = d["counted"]
        decisions.append(d)
    for row in result.get("scope", []):
        row["counted"] = bool(byid[row["entity"]]["counted"])
        row["status"] = (
            "retained_activity_no_laplacian_candidate"
            if row["counted"]
            else "excluded_activity_no_laplacian_candidate"
        )
        row["aggregation"] = (
            "Current independent scope candidate; physical entities unchanged."
        )
    result.update(
        version=POLICY_ID,
        count=sum((bool(e["counted"]) for e in result["entities"])),
        scope_refinement=dict(
            policy=POLICY,
            policy_id=POLICY_ID,
            removed_predicate="Laplacian >= 75 only in activity-retention witness",
            routes=list(routes),
            decisions=decisions,
            limitation="Video proxies, not semantic participation ground truth.",
        ),
        target_count_used=False,
        reference_used=False,
        labels_used=False,
        formal_replaced=False,
    )
    result["N_main"] = result["count"]
    assert result["N_all"] == base["N_all"]
    for a, b in zip(base["entities"], result["entities"]):
        for k in ["id", "observations", "secondary_observations"]:
            assert a.get(k) == b.get(k)
    return result


depth_scope_POLICY = dict(
    duplicate_min_frames=3,
    duplicate_fraction=0.8,
    pose_conf=0.5,
    pose_median=0.035,
    pose_max=0.07,
    minimum_core_coverage=0.75,
    relative_background_area=0.25,
    relative_background_height=0.6,
    minimum_core_entities=3,
    raw_confidence=0.8,
    raw_min_keypoints=4,
    raw_link_iou=0.4,
    raw_gap=2,
    raw_coverage=0.35,
)


def geom(a, b):
    (x, y) = (a["box"], b["box"])
    i = max(0, min(x[2], y[2]) - max(x[0], y[0])) * max(
        0, min(x[3], y[3]) - max(x[1], y[1])
    )
    aa = max(1, (x[2] - x[0]) * (x[3] - x[1]))
    bb = max(1, (y[2] - y[0]) * (y[3] - y[1]))
    return (i / (aa + bb - i), i / min(aa, bb))


def dup(a, b):
    (x, y) = (np.asarray(a["pose"]), np.asarray(b["pose"]))
    good = (x[:, 2] >= 0.5) & (y[:, 2] >= 0.5)
    h = max(1, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
    d = np.linalg.norm(x[:, :2] - y[:, :2], axis=1) / h
    tests = []
    for ids in [list(range(17)), list(range(5))]:
        ids = [i for i in ids if good[i]]
        if len(ids) >= 3:
            tests.append(bool(np.median(d[ids]) <= 0.035 and max(d[ids]) <= 0.07))
    return (any(tests), bool(good[:5].sum() >= 3 and np.median(d[:5][good[:5]]) > 0.15))


def infer(base, ledger, *, face_visibility_exemption=False):
    obs = {o["id"]: o for o in ledger["observations"]}
    can = set(ledger["canonical_observation_ids"])
    es = {e["id"]: e for e in base["entities"]}
    groups = {
        e: {
            o["frame"]: o
            for oid in es[e]["observations"] + es[e].get("secondary_observations", [])
            if str(oid) in can
            for o in [obs[str(oid)]]
        }
        for e in es
    }
    nf = (
        max(
            [o["frame"] for o in ledger["observations"]]
            + [r["source"]["frame"] for r in ledger["raw_candidates"]],
            default=-1,
        )
        + 1
    )
    if nf == 0:
        assert not es and base["count"] == 0, "Inconsistent empty source ledger"
    parent = {e: e for e in es}

    def root(e):
        while parent[e] != e:
            e = parent[e]
        return e

    merges = []
    pairs = []
    for a, b in itertools.combinations(groups, 2):
        common = sorted(set(groups[a]) & set(groups[b]))
        checks = [dup(groups[a][f], groups[b][f]) for f in common]
        ok = (
            len(common) >= 3
            and sum((x[0] for x in checks)) >= 0.8 * len(common)
            and (not any((x[1] for x in checks)))
        )
        pairs.append(
            dict(
                a=a,
                b=b,
                common=len(common),
                duplicates=sum((x[0] for x in checks)),
                conflicts=sum((x[1] for x in checks)),
                eligible=ok,
            )
        )
        if not ok:
            continue
        ga = [e for e in es if root(e) == root(a)]
        gb = [e for e in es if root(e) == root(b)]
        if root(a) == root(b):
            continue
        if any(
            (
                any(
                    (
                        not dup(groups[u][f], groups[v][f])[0]
                        for f in set(groups[u]) & set(groups[v])
                    )
                )
                for u in ga
                for v in gb
            )
        ):
            continue
        parent[root(b)] = root(a)
        merges.append([a, b])
    stats = {}
    for e, oo in groups.items():
        if not oo:
            continue
        h = np.array(
            [(o["box"][3] - o["box"][1]) / ledger["height"] for o in oo.values()]
        )
        a = np.array(
            [
                (o["box"][3] - o["box"][1])
                * (o["box"][2] - o["box"][0])
                / (ledger["height"] * ledger["width"])
                for o in oo.values()
            ]
        )
        stats[e] = dict(
            coverage=len(oo) / nf,
            height=float(np.median(h)),
            area90=float(np.quantile(a, 0.9)),
            area=float(np.median(a)),
        )
    core = [e for e in stats if es[e]["counted"] and stats[e]["coverage"] >= 0.75]
    core = sorted(core, key=lambda e: -stats[e]["area"])
    core = core[: max(3, len(core) // 2)]
    excluded = []
    visible = {
        d["entity"]
        for d in base.get("scope_refinement", {}).get("decisions", [])
        if d["quality"]["measured_clarity"]["moderate"]
    }
    feet = []
    for e in stats:
        if not (
            es[e]["counted"]
            and stats[e]["coverage"] >= 0.75
            and (stats[e]["height"] >= 0.5 * max((z["height"] for z in stats.values())))
        ):
            continue
        yy = [
            o["pose"][k][1] / ledger["height"]
            for o in groups[e].values()
            for k in [15, 16]
            if o["pose"][k][2] >= 0.5
        ]
        if len(yy) >= ledger["fps"]:
            feet.append(float(np.median(yy)))
    if len(core) >= 3 and len(feet) >= 2:
        ca = float(np.median([stats[e]["area"] for e in core]))
        ch = float(np.median([stats[e]["height"] for e in core]))
        for e, z in stats.items():
            if (
                es[e]["counted"]
                and (not face_visibility_exemption or e not in visible)
                and (z["area90"] < 0.25 * ca)
                and (z["height"] < 0.6 * ch)
                and (
                    np.quantile(
                        [o["box"][3] / ledger["height"] for o in groups[e].values()],
                        0.9,
                    )
                    < np.median(feet) - 0.2
                )
            ):
                excluded.append(e)
    kept = {e for e in es if es[e]["counted"] and e not in excluded}
    raw = collections.defaultdict(list)
    for rr in ledger["raw_candidates"]:
        s = rr["source"]
        d = s["detection"]
        box = d["box"]
        p = np.array(d["keypoints"])
        good = p[:, 2] >= 0.5
        if (
            s.get("detector_status") != "insufficient_anatomical_support"
            or d["conf"] < 0.8
        ):
            continue
        if not (
            box[0] <= 5
            or box[1] <= 5
            or box[2] >= ledger["width"] - 5
            or (box[3] >= ledger["height"] - 5)
        ):
            continue
        if sum(good[5:]) < 4 or not (good[7] and good[9] or (good[8] and good[10])):
            continue
        o = dict(
            id=rr["id"],
            frame=s["frame"],
            box=box,
            pose=d["keypoints"],
            confidence=d["conf"],
        )
        if any(
            (
                geom(o, q)[1] > 0.8
                for gg in groups.values()
                for (f, q) in gg.items()
                if f == o["frame"]
            )
        ):
            continue
        raw[o["frame"]].append(o)
    tracks = []
    from scipy.optimize import linear_sum_assignment

    for f, oo in sorted(raw.items()):
        active = [i for (i, t) in enumerate(tracks) if f - t[-1]["frame"] <= 2]
        mat = np.array([[geom(tracks[i][-1], o)[0] for o in oo] for i in active])
        used = set()
        if mat.size:
            (ai, bi) = linear_sum_assignment(-mat)
            for a, b in zip(ai, bi):
                if mat[a, b] >= 0.4:
                    tracks[active[a]].append(oo[b])
                    used.add(b)
        for j, o in enumerate(oo):
            if j not in used:
                tracks.append([o])
    proposals = [t for t in tracks if len(t) >= max(3, 0.5 * ledger["fps"], 0.35 * nf)]
    return dict(
        policy=dict(
            depth_scope_POLICY,
            scope_requires_two_observed_grounded_cores=True,
            **(
                {}
                if face_visibility_exemption
                else dict(face_visibility_is_not_foreground_exemption=True)
            ),
            ground_depth_margin=0.2,
            merge_adopted=False
        ),
        baseline_count=base["count"],
        duplicate_count=len({root(e) for e in es if es[e]["counted"]}),
        scope_count=len(kept),
        combined_count=len(kept),
        merges=merges,
        excluded=excluded,
        pairs=pairs,
        entity_stats=stats,
        entity_map={str(e): root(e) for e in es},
        kept_entities=sorted(kept),
        raw_proposals=proposals,
        raw_proposals_not_yet_counted=True,
        labels_used=False,
        reference_used=False,
        target_used=False,
    )


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = x * y
    return s / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s)


def endpoint_candidates(g, reg, vectors, rows):
    obs = {o["observation_id"]: o for o in reg["observations"]}
    anchors = {a["index"]: a for a in g["body_anchors"]}
    emb = {r["observation_id"]: vectors[r["feature_index"]] for r in rows}
    es = g["entities"]
    out = []
    for a in es:
        aa = sorted(a["observations"], key=lambda i: obs[i]["frame"])
        for b in es:
            if a["id"] == b["id"] or not aa or (not b["observations"]):
                continue
            bb = sorted(b["observations"], key=lambda i: obs[i]["frame"])
            gap = obs[bb[0]]["frame"] - obs[aa[-1]]["frame"]
            if gap != 1:
                continue
            ap = {anchors[i]["pid"] for i in aa[-3:]}
            bp = {anchors[i]["pid"] for i in bb[:3]}
            if len(ap) != 1 or ap != bp:
                continue
            av = [emb[i] for i in aa[-3:] if i in emb]
            bv = [emb[i] for i in bb[:3] if i in emb]
            sim = None
            if av and bv:
                av = np.asarray(av)
                bv = np.asarray(bv)
                av = av / np.maximum(np.linalg.norm(av, axis=1, keepdims=True), 1e-09)
                bv = bv / np.maximum(np.linalg.norm(bv, axis=1, keepdims=True), 1e-09)
                sim = float(np.median(av @ bv.T))
            af = sorted(
                {
                    anchors[i]["face_group"]
                    for i in aa
                    if anchors[i]["face_group"] is not None
                }
            )
            bf = sorted(
                {
                    anchors[i]["face_group"]
                    for i in bb
                    if anchors[i]["face_group"] is not None
                }
            )
            out.append(
                dict(
                    a=a["id"],
                    b=b["id"],
                    boundary=[obs[aa[-1]]["frame"], obs[bb[0]]["frame"]],
                    iou=iou(obs[aa[-1]]["source_box"], obs[bb[0]]["source_box"]),
                    cosine=sim,
                    safe_counts=[len(av), len(bv)],
                    face_groups=[af, bf],
                )
            )
    return out


def join_endpoints(g, reg, candidates):
    mapping = {str(e["id"]): e["id"] for e in g["entities"]}
    accepted = []
    for c in candidates:
        if (
            c["iou"] < 0.85
            or c["cosine"] is None
            or c["cosine"] < 0.9
            or (min(c["safe_counts"]) < 2)
        ):
            continue
        frames = []
        for eid in [c["a"], c["b"]]:
            frames.append(
                {
                    o["frame"]
                    for o in reg["observations"]
                    if (
                        g["body_observation_to_entity"]
                        if isinstance(o["observation_id"], int)
                        else g.get("secondary_observation_to_entity", {})
                    ).get(str(o["observation_id"]))
                    == eid
                }
            )
        if frames[0] & frames[1]:
            continue
        accepted.append(c)
        mapping[str(c["b"])] = c["a"]
    return (mapping, accepted)


def contain(a, b):
    s = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return s / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def join_returns(g, reg, vectors, rows, initial_map):
    decisions = []
    obs = {o["observation_id"]: o for o in reg["observations"]}
    anc = {a["index"]: a for a in g["body_anchors"]}
    es = {e["id"]: e for e in g["entities"]}
    rr = rows
    vv = vectors
    vv = vv / np.maximum(np.linalg.norm(vv, axis=1, keepdims=True), 1e-09)
    emb = {r["observation_id"]: vv[r["feature_index"]] for r in rr}
    by = {}
    keys = {}
    for eid, e in es.items():
        by[eid] = {}
        for i in e["observations"] + e.get("secondary_observations", []):
            if i in obs:
                by[eid].setdefault(obs[i]["frame"], []).append(i)
        keys[eid] = [
            tuple(sorted(obs[i]["region"]["mask_source"].items()))
            for i in e["observations"]
            if "region" in obs[i]
        ]

    def dup(i, j):
        if i not in anc or j not in anc:
            return False
        (a, b) = (obs[i]["source_box"], obs[j]["source_box"])
        (ha, hb) = (anc[i]["head"], anc[j]["head"])
        return bool(
            ha
            and hb
            and (contain(a, b) >= 0.9)
            and (
                np.linalg.norm(np.mean(ha, axis=0) - np.mean(hb, axis=0))
                <= 0.04 * min(a[3] - a[1], b[3] - b[1])
            )
        )

    def conflict(a, b):
        return any(
            (
                not all((dup(i, j) for i in by[a][f] for j in by[b][f]))
                for f in by[a].keys() & by[b].keys()
            )
        )

    parent = {i: int(initial_map[str(i)]) for i in es}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    proposals = []
    for a, b in itertools.combinations(es, 2):
        aa = sorted(es[a]["observations"], key=lambda i: obs[i]["frame"])
        bb = sorted(es[b]["observations"], key=lambda i: obs[i]["frame"])
        if not aa or not bb or root(a) == root(b):
            continue
        shared = set(keys[a]) & set(keys[b])
        overlap = by[a].keys() & by[b].keys()
        if not shared:
            continue
        support = max(
            (
                min(
                    (
                        sum((z == k for z in keys[x]))
                        / max(
                            1,
                            sum(
                                (
                                    dict(z)["direction"] == dict(k)["direction"]
                                    for z in keys[x]
                                )
                            ),
                        )
                        for x in [a, b]
                    )
                )
                for k in shared
            )
        )
        if support < 0.6:
            continue
        reason = None
        details = {}
        if (
            overlap
            and (not conflict(a, b))
            and (len(overlap) <= 3)
            and (min(max(by[a]), max(by[b])) - max(min(by[a]), min(by[b])) <= 12)
        ):
            reason = "duplicate_observation_bridge"
            details = {
                "duplicate_frames": sorted(overlap),
                "shared_mask_support": support,
            }
        elif not overlap:
            if max(by[a]) >= min(by[b]):
                continue
            gap = min(by[b]) - max(by[a])
            x = obs[aa[-1]]["source_box"]
            y = obs[bb[0]]["source_box"]
            w = reg["width"]
            edge = (
                x[0] < 0.02 * w
                and y[0] < 0.02 * w
                or (x[2] > 0.98 * w and y[2] > 0.98 * w)
            )
            av = [emb[i] for i in aa[-5:] if i in emb]
            bv = [emb[i] for i in bb[:5] if i in emb]
            sim = (
                float(np.median(np.asarray(av) @ np.asarray(bv).T)) if av and bv else 0
            )
            if 1 < gap <= 24 and edge and (min(len(av), len(bv)) >= 2) and (sim >= 0.5):
                reason = "same_mask_edge_reentry"
                details = {
                    "gap": gap,
                    "masked_cosine": sim,
                    "shared_mask_support": support,
                }
        if reason:
            proposals.append((a, b, reason, details))
    for a, b, reason, details in proposals:
        (ra, rb) = (root(a), root(b))
        ca = [i for i in es if root(i) == ra]
        cb = [i for i in es if root(i) == rb]
        if ra == rb:
            continue
        blocked = any((conflict(x, y) for x in ca for y in cb))
        rec = dict(a=a, b=b, reason=reason, blocked=blocked, **details)
        decisions.append(rec)
        if not blocked:
            parent[rb] = ra
    return ({str(i): root(i) for i in es}, decisions)


def subject_scope(g, reg):
    obs = {o["observation_id"]: o for o in reg["observations"]}
    anc = {a["index"]: a for a in g["body_anchors"]}
    total = max(1, max((a["frame"] for a in anc.values()), default=-1) + 1)
    features = []

    def q(a, p):
        return sorted(a)[int((len(a) - 1) * p)]

    for e in g["entities"]:
        ids = e["observations"]
        areas = []
        heights = []
        for i in ids:
            b = obs[i]["source_box"]
            heights.append((b[3] - b[1]) / reg["height"])
            areas.append((b[3] - b[1]) * (b[2] - b[0]) / (reg["width"] * reg["height"]))
        if not ids:
            features.append(
                dict(
                    entity=e["id"],
                    area90=0,
                    height90=0,
                    coverage=0,
                    face_anchor_frames=0,
                    status="uncertain",
                    reason="no_body",
                )
            )
            continue
        features.append(
            dict(
                entity=e["id"],
                area90=q(areas, 0.9),
                height90=q(heights, 0.9),
                coverage=len({anc[i]["frame"] for i in ids}) / total,
                face_anchor_frames=len(
                    {anc[i]["frame"] for i in ids if anc[i]["face_node"] is not None}
                ),
                status="main_candidate",
                reason="retained",
            )
        )
    ordered = sorted(features, key=lambda x: -x["area90"])
    cuts = []
    for i in range(3, len(ordered)):
        ratio = ordered[i - 1]["area90"] / max(ordered[i]["area90"], 1e-08)
        if ratio >= 3 and all((x["coverage"] >= 0.5 for x in ordered[:i])):
            cuts.append((ratio, i))
    if cuts:
        (ratio, i) = max(cuts)
        for x in ordered[i:]:
            x.update(
                status="background_candidate",
                reason="separated_scale_group",
                scale_gap=ratio,
            )
    for x in features:
        if (
            x["status"] == "main_candidate"
            and x["coverage"] < 0.2
            and (x["face_anchor_frames"] == 0)
            and (x["area90"] < 0.05)
            and (x["height90"] < 0.4)
        ):
            x.update(status="background_candidate", reason="brief_small_unanchored")
    large = [e for e in features if e["status"] != "background_candidate"]
    strong = bool(large) and all(
        (e["area90"] >= 0.1 and e["coverage"] >= 0.5 for e in large)
    )
    for e in features:
        if e["status"] == "background_candidate" and (
            not (e["reason"] == "separated_scale_group" and strong)
        ):
            e.update(
                status="uncertain_scope", reason="insufficient_scene_scope_evidence"
            )
        ids = next((z["observations"] for z in g["entities"] if z["id"] == e["entity"]))
        e["safe_region_count"] = sum(
            (obs[i]["status"] == "accepted_region" for i in ids)
        )
        weak = (
            e["coverage"] < 0.2
            and e["area90"] < 0.05
            and (e["height90"] < 0.4)
            and (e["face_anchor_frames"] == 0)
            and (e["safe_region_count"] == 0)
        )
        e["g10_counted"] = e["status"] != "background_candidate" and (not weak)
    return features


def endpoint_scope_infer(graph, regions, vectors, rows):
    scope = subject_scope(graph, regions)
    candidates = endpoint_candidates(graph, regions, vectors, rows)
    (initial, endpoints) = join_endpoints(graph, regions, candidates)
    (mapping, repairs) = join_returns(graph, regions, vectors, rows, initial)
    counted = {e["entity"] for e in scope if e["g10_counted"]}
    groups = {}
    for e in graph["entities"]:
        root = mapping[str(e["id"])]
        z = groups.setdefault(
            root,
            dict(
                id=root,
                source_entity_ids=[],
                observations=[],
                secondary_observations=[],
                counted=False,
            ),
        )
        z["source_entity_ids"].append(e["id"])
        z["observations"] += e["observations"]
        z["secondary_observations"] += e.get("secondary_observations", [])
        z["counted"] |= e["id"] in counted
    for key in ["observations", "secondary_observations"]:
        assert Counter(
            (i for e in graph["entities"] for i in e.get(key, []))
        ) == Counter((i for e in groups.values() for i in e[key]))
    n = sum((e["counted"] for e in groups.values()))
    result = dict(
        version="count-baseline",
        count=n,
        N_main=n,
        N_all=len(groups),
        entity_map=mapping,
        entities=list(groups.values()),
        scope=scope,
        endpoint_candidates=candidates,
        endpoint_merges=endpoints,
        additional_repairs=repairs,
        observations_preserved=True,
        target_count_used=False,
        reference_used=False,
        body_observation_to_entity={
            k: mapping[str(e)] for (k, e) in graph["body_observation_to_entity"].items()
        },
        secondary_observation_to_entity={
            k: mapping[str(e)]
            for (k, e) in graph.get("secondary_observation_to_entity", {}).items()
        },
    )
    result["secondary_input_ids"] = copy.deepcopy(graph.get("secondary_input_ids", []))
    result["secondary_unresolved"] = copy.deepcopy(
        graph.get("secondary_unresolved", [])
    )
    result["observation_evidence"] = copy.deepcopy(
        graph.get("observation_evidence", {})
    )
    evidence = result["observation_evidence"]
    evidence.update(
        primary_observations=len(graph["body_observation_to_entity"]),
        safe_mask_feature_observations=len(rows),
        secondary_assigned=len(result["secondary_observation_to_entity"]),
        secondary_unresolved=len(result["secondary_unresolved"]),
    )
    empty = not groups
    result["evidence_status"] = (
        "no_supported_observations"
        if empty
        else "no_safe_mask_features" if not rows else "supported_observations"
    )
    result["count_interpretation"] = "supported_subject_entity_estimate"
    result["empty_evidence_does_not_confirm_absence"] = empty
    result["candidate_review_required"] = empty and bool(
        evidence.get("raw_observations", 0) or result["secondary_unresolved"]
    )
    return result


DURATION_POLICY = dict(
    seed_shot_coverage=0.75,
    core_face_frames=3,
    size_gap=2.5,
    core_body_mass_share=0.6,
    excluded_max_area_ratio=0.75,
    spatial_protection_frames=3,
    spatial_protection_fraction=0.5,
)


def _quantile(values, p):
    values = sorted(values)
    return values[int((len(values) - 1) * p)] if values else 0.0


def describe(
    graph, regions, base_result, *, cuts=(), frame_count=None, face_nodes=None
):
    obs = {o["observation_id"]: o for o in regions["observations"]}
    anc = {a["index"]: a for a in graph["body_anchors"]}
    total = frame_count or max((a["frame"] for a in anc.values()), default=-1) + 1
    total = max(1, int(total))
    bounds = [0] + sorted({int(c) for c in cuts if 0 < int(c) < total}) + [total]
    (W, H) = (regions["width"], regions["height"])
    out = []
    for shot, (start, end) in enumerate(zip(bounds, bounds[1:])):
        for ent in base_result["entities"]:
            ids = [
                i
                for i in ent["observations"]
                if i in obs and start <= obs[i]["frame"] < end
            ]
            if not ids:
                continue
            frames = {obs[i]["frame"] for i in ids}
            areas = []
            heights = []
            face_frames = set()
            for i in ids:
                b = obs[i]["source_box"]
                areas.append(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / max(1, W * H))
                heights.append(max(0, b[3] - b[1]) / max(1, H))
                fn = anc[i].get("face_node")
                if fn is not None:
                    if face_nodes is not None:
                        f = face_nodes.get(fn)
                        if not f or int(f["frame"]) != obs[i]["frame"]:
                            continue
                        bb = f["face_box"]
                        if (
                            not all((math.isfinite(x) for x in bb))
                            or bb[2] <= bb[0]
                            or bb[3] <= bb[1]
                        ):
                            continue
                    face_frames.add(obs[i]["frame"])
            a90 = _quantile(areas, 0.9)
            coverage = len(frames) / (end - start)
            out.append(
                dict(
                    entity=ent["id"],
                    shot=shot,
                    shot_range=[start, end],
                    first=min(frames),
                    last=max(frames),
                    observations=len(ids),
                    frames=len(frames),
                    coverage=coverage,
                    area90=a90,
                    height90=_quantile(heights, 0.9),
                    face_frames=len(face_frames),
                    face_nodes_checked=face_nodes is not None,
                    body_mass=a90 * coverage,
                    original_counted=bool(ent.get("counted", True)),
                )
            )
    return dict(frame_count=total, cuts=bounds[1:-1], entity_shots=out)


def foreground_decide(evidence):
    rows = deepcopy(evidence["entity_shots"])
    decisions = []
    for shot in sorted({x["shot"] for x in rows}):
        group = [x for x in rows if x["shot"] == shot]
        seeds = sorted(
            [
                x
                for x in group
                if x["coverage"] >= DURATION_POLICY["seed_shot_coverage"]
            ],
            key=lambda x: (-x["area90"], x["entity"]),
        )
        cut = None
        for i in range(2, len(seeds)):
            gap = seeds[i - 1]["area90"] / max(1e-09, seeds[i]["area90"])
            share = sum((x["body_mass"] for x in seeds[:i])) / max(
                1e-09, sum((x["body_mass"] for x in seeds))
            )
            core_supported = all(
                (
                    x["face_frames"] >= DURATION_POLICY["core_face_frames"]
                    for x in seeds[:i]
                )
            )
            if (
                gap >= DURATION_POLICY["size_gap"]
                and share >= DURATION_POLICY["core_body_mass_share"]
                and core_supported
            ):
                cut = dict(index=i, gap=gap, mass_share=share)
                break
        core = seeds[: cut["index"]] if cut else []
        core_ids = {x["entity"] for x in core}
        for x in group:
            x.update(
                candidate_status="retained_uncertain_scope",
                candidate_counted=x["original_counted"],
                reason="no_separated_persistent_group",
            )
            if not core:
                continue
            if x["entity"] in core_ids:
                x.update(
                    candidate_status="persistent_main_group",
                    reason="persistent_face_supported_size_group",
                )
                continue
            mass_ratio = x["body_mass"] / min((z["body_mass"] for z in core))
            area_ratio = x["area90"] / min((z["area90"] for z in core))
            x.update(relative_body_mass=mass_ratio, relative_area=area_ratio)
            if (
                mass_ratio <= 1 / DURATION_POLICY["size_gap"]
                and area_ratio <= DURATION_POLICY["excluded_max_area_ratio"]
            ):
                x.update(
                    candidate_status="background_candidate",
                    candidate_counted=False,
                    reason="shot_local_small_low_mass_relative_to_persistent_group",
                )
            else:
                x["reason"] = "comparable_body_scale_or_occupancy_preserved"
        decisions.append(
            dict(
                shot=shot,
                seed_entities=[x["entity"] for x in seeds],
                core_entities=sorted(core_ids),
                separation=cut,
            )
        )
    return (rows, decisions)


def apply_scope(
    graph,
    regions,
    vectors,
    rows,
    base_result,
    *,
    cuts=(),
    frame_count=None,
    face_nodes=None,
    fps=None
):
    if fps is None or fps <= 0:
        raise ValueError("Actual source fps required")
    before = Counter((i for e in base_result["entities"] for i in e["observations"]))
    result = deepcopy(base_result)
    evidence = describe(
        graph,
        regions,
        base_result,
        cuts=cuts,
        frame_count=frame_count,
        face_nodes=face_nodes,
    )
    (decisions, shots) = foreground_decide(evidence)
    obs = {o["observation_id"]: o for o in regions["observations"]}
    anc = {a["index"]: a for a in graph["body_anchors"]}
    entities = {e["id"]: e for e in base_result["entities"]}
    spatial = []
    for shot in shots:
        core = shot["core_entities"]
        if not core:
            continue
        core_by_frame = {}
        for eid in core:
            for i in entities[eid]["observations"]:
                core_by_frame.setdefault(obs[i]["frame"], []).append(
                    obs[i]["source_box"]
                )
        for row in decisions:
            if (
                row["shot"] != shot["shot"]
                or row["candidate_status"] != "background_candidate"
            ):
                continue
            (start, end) = row["shot_range"]
            supported = {}
            for i in entities[row["entity"]]["observations"]:
                f = obs[i]["frame"]
                if not start <= f < end or f not in core_by_frame:
                    continue
                h = anc[i].get("head", [])
                b = obs[i]["source_box"]
                if len(h) >= 2:
                    p = [sum((x[j] for x in h)) / len(h) for j in [0, 1]]
                    source = "observed_pose_head_center"
                else:
                    p = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                    source = "observed_body_box_center"
                if any(
                    (
                        bb[0] <= p[0] <= bb[2] and bb[1] <= p[1] <= bb[3]
                        for bb in core_by_frame[f]
                    )
                ):
                    supported[f] = dict(observation=i, point=p, point_source=source)
            support_fraction = len(supported) / row["frames"]
            veto = (
                len(supported)
                >= max(
                    DURATION_POLICY["spatial_protection_frames"], math.ceil(0.5 * fps)
                )
                and support_fraction >= DURATION_POLICY["spatial_protection_fraction"]
            )
            spatial.append(
                dict(
                    entity=row["entity"],
                    shot=row["shot"],
                    support_frames=sorted(supported),
                    support=supported,
                    observed_frames=row["frames"],
                    supported_frames=len(supported),
                    support_fraction=support_fraction,
                    supported_seconds=len(supported) / fps,
                    required_seconds=0.5,
                    veto=veto,
                    meaning="conservative exclusion veto, not positive subject classification",
                )
            )
            if veto:
                row.update(
                    candidate_status="retained_spatial_scope_uncertain",
                    candidate_counted=row["original_counted"],
                    reason="inside_core_body_union_on_observed_frames",
                )
    for ent in result["entities"]:
        appearances = [d for d in decisions if d["entity"] == ent["id"]]
        if appearances:
            ent["counted"] = any((d["candidate_counted"] for d in appearances))
        ent["scope_candidate_status"] = (
            "retained" if ent.get("counted", True) else "excluded_candidate_scope"
        )
    result.update(
        version="duration-protected-candidates",
        count=sum((e.get("counted", True) for e in result["entities"])),
        scope_candidate=dict(
            policy=dict(DURATION_POLICY, spatial_protection_seconds=0.5),
            cuts=evidence["cuts"],
            frame_count=evidence["frame_count"],
            entity_shots=decisions,
            shot_decisions=shots,
            spatial_vetoes=spatial,
            limitation="Relative scale and occupancy do not establish semantic irrelevance; small legitimate participants can be excluded. Missing faces never alone exclude an entity.",
        ),
        scope_candidate_base_version=base_result.get("version"),
        target_count_used=False,
        reference_used=False,
        labels_used=False,
    )
    result["N_main"] = result["count"]
    assert before == Counter((i for e in result["entities"] for i in e["observations"]))
    return result


QUALITY_POLICY = dict(
    persistent_coverage=0.75,
    face_seconds=0.5,
    face_samples=4,
    moderate_face_laplacian=75.0,
    moderate_fraction=0.5,
    contrast=8.0,
    clear_face_laplacian=100.0,
    clear_fraction=0.75,
    wrist_seconds=0.5,
    wrist_median_speed=0.5,
    ankle_seconds=0.5,
    ankle_depth_gap=0.2,
    core_ankle_count=2,
    depth_conflict_fraction=0.75,
    transit_coverage=0.6,
    transit_displacement=0.15,
    transit_monotonic_fraction=0.75,
    transit_overlap_seconds=0.3,
    core_emergence_alternative=True,
)


def quality(q):
    samples = [s for s in q.get("samples", []) if s.get("valid", True)]
    enough = (
        q.get("owned_face_seconds", 0) >= QUALITY_POLICY["face_seconds"]
        and len(samples) >= QUALITY_POLICY["face_samples"]
    )

    def passes(level, fraction):
        return enough and sum(
            (
                s["lap64"] >= level and s["contrast64"] >= QUALITY_POLICY["contrast"]
                for s in samples
            )
        ) >= math.ceil(fraction * len(samples))

    return dict(
        moderate=passes(
            QUALITY_POLICY["moderate_face_laplacian"],
            QUALITY_POLICY["moderate_fraction"],
        ),
        clear=passes(
            QUALITY_POLICY["clear_face_laplacian"], QUALITY_POLICY["clear_fraction"]
        ),
    )


def active(s):
    return all(
        (
            s.get("wrist", {}).get(j, {}).get("seconds", 0)
            >= QUALITY_POLICY["wrist_seconds"]
            and (s.get("wrist", {}).get(j, {}).get("median_speed") or 0)
            >= QUALITY_POLICY["wrist_median_speed"]
            for j in ["9", "10"]
        )
    )


def foreground_apply(base, evidence, routes=("activity", "depth", "transit")):
    assert evidence["video_sha256"] == base["video_sha256"]
    result = deepcopy(base)
    byid = {e["id"]: e for e in result["entities"]}
    decisions = []
    for e in evidence["entities"]:
        eid = e["entity"]
        q = quality(e["quality"])
        shots = e["shots"]
        retain = []
        depth = []
        transit = []
        for s in shots:
            work = (
                s["coverage"] >= QUALITY_POLICY["persistent_coverage"]
                and q["moderate"]
                and active(s)
            )
            if s["newly_excluded"] and work:
                retain.append(s["shot"])
            a = s["ankles"]
            gaps = [
                r
                for r in a.get("core_gap_rows", [])
                if r["core_count"] >= QUALITY_POLICY["core_ankle_count"]
            ]
            far = len(gaps) / evidence["fps"] >= QUALITY_POLICY[
                "ankle_seconds"
            ] and sum(
                (r["gap"] >= QUALITY_POLICY["ankle_depth_gap"] for r in gaps)
            ) >= math.ceil(
                QUALITY_POLICY["depth_conflict_fraction"] * len(gaps)
            )
            if s["spatial_only"] and far and (not (work or q["clear"])):
                depth.append(s["shot"])
            t = s["trajectory"]
            passage = (
                len(s.get("core_entities", [])) >= 2
                and s["coverage"] < QUALITY_POLICY["transit_coverage"]
                and (abs(t["net_dx"]) >= QUALITY_POLICY["transit_displacement"])
                and (
                    t["monotonic_fraction"]
                    >= QUALITY_POLICY["transit_monotonic_fraction"]
                )
                and t["boundary_exit"]
                and t["exit_before_shot_end"]
                and (
                    t["box_overlap_core_seconds"]
                    >= QUALITY_POLICY["transit_overlap_seconds"]
                    or t.get("core_emergence", {}).get("supported", False)
                )
                and (t.get("foreground_height_ratio", 0) >= 1.0)
                and (not active(s))
            )
            if passage:
                transit.append(s["shot"])
        previous = bool(byid[eid]["counted"])
        now = previous
        reason = []
        if "activity" in routes and retain:
            now = True
            reason.append("persistent_moderate_face_with_articulated_upper_limbs")
        observed = {s["shot"] for s in shots if s["frames"] > 0}
        if "depth" in routes and observed and (observed <= set(depth)):
            now = False
            reason.append("spatial_only_rescue_contradicted_by_actual_ankle_depth")
        if "transit" in routes and len(observed) == 1 and (observed <= set(transit)):
            now = False
            reason.append("foreground_boundary_transit_proxy")
        byid[eid]["counted"] = now
        decisions.append(
            dict(
                entity=eid,
                before=previous,
                after=now,
                changed=now != previous,
                reasons=reason,
                quality=q,
                activity_shots=retain,
                depth_conflict_shots=depth,
                transit_shots=transit,
            )
        )
    for row in result.get("scope", []):
        row["counted"] = bool(byid[row["entity"]]["counted"])
        row["status"] = (
            "retained_refinement" if row["counted"] else "excluded_refinement"
        )
        row["aggregation"] = (
            "Current scope policy applied to current physical entity; source_scope retained as provenance."
        )
    result.update(
        version="refinement-scope",
        count=sum((bool(e["counted"]) for e in result["entities"])),
        scope_refinement=dict(
            policy=QUALITY_POLICY,
            routes=list(routes),
            decisions=decisions,
            limitation="Activity, depth and transit are video proxies; none proves semantic role universally.",
        ),
        target_count_used=False,
        reference_used=False,
        labels_used=False,
        formal_replaced=False,
    )
    result["N_main"] = result["count"]
    assert result["N_all"] == base["N_all"]
    for before, after in zip(base["entities"], result["entities"]):
        for key in ["id", "observations", "secondary_observations"]:
            assert before.get(key) == after.get(key)
    return result


def apply_background(o, source_ledger):
    cap = cv2.VideoCapture(o["video"])
    w = int(cap.get(3))
    h = int(cap.get(4))
    ps = o["persons"]
    evidence = []
    eligible = [
        p
        for p in ps
        if p.get("role", "main") == "main"
        and len(p["frames"]) >= 3
        and all(
            (
                (b[2] - b[0]) * (b[3] - b[1]) / (w * h) < 0.04
                for b in p["frames"].values()
            )
        )
    ]
    needed = {int(f) for p in eligible for f in p["frames"]}
    measures = {}

    def focus(im, b):
        (x, y, X, Y) = map(int, b)
        crop = im[max(0, y) : min(h, Y), max(0, x) : min(w, X)]
        return (
            float(
                cv2.Laplacian(
                    cv2.cvtColor(cv2.resize(crop, (64, 128)), cv2.COLOR_BGR2GRAY),
                    cv2.CV_32F,
                ).var()
            )
            if crop.size
            else None
        )

    if needed:
        for f in range(max(needed) + 1):
            (ok, im) = cap.read()
            assert ok, ("decode_failed", f)
            if f not in needed:
                continue
            for p in ps:
                if p.get("role", "main") == "main" and str(f) in p["frames"]:
                    measures[p["person_id"], f] = focus(im, p["frames"][str(f)])
    cap.release()
    ledger = None
    decisions = []
    for p in eligible:
        xs = []
        for sf, b in p["frames"].items():
            f = int(sf)
            peers = [
                measures[q["person_id"], f]
                for q in ps
                if q["person_id"] != p["person_id"]
                and q.get("role", "main") == "main"
                and (sf in q["frames"])
                and (q["frames"][sf][3] - q["frames"][sf][1] >= 1.5 * (b[3] - b[1]))
            ]
            peers = [v for v in peers if v is not None]
            v = measures[p["person_id"], f]
            ratio = (
                v / np.median(peers)
                if v is not None and peers and (np.median(peers) > 0)
                else None
            )
            xs.append(dict(frame=f, ratio=ratio))
        narrow = all((x["ratio"] is not None and x["ratio"] < 0.1 for x in xs))
        wide = all((x["ratio"] is not None and x["ratio"] < 0.15 for x in xs))
        head = False
        if wide and (not narrow):
            if ledger is None:
                ledger = {str(x["id"]): x for x in source_ledger["observations"]}
            records = [
                ledger.get(str(v), {}) for v in p.get("observation_ids", {}).values()
            ]
            poses = [np.asarray(r.get("pose", []), float) for r in records]
            poses = [a for a in poses if a.shape == (17, 3)]
            head = bool(
                len(poses) >= 3
                and len(poses) / len(p["frames"]) >= 0.8
                and (max((float(a[:3, 2].max()) for a in poses)) < 0.3)
                and (not any((r.get("face_ids") for r in records)))
            )
        if narrow or (wide and head):
            decisions.append(p["person_id"])
        evidence.append(dict(id=p["person_id"], frames=xs, narrow_visible=narrow, wide_visible=wide and head))
    for p in ps:
        if p["person_id"] in decisions:
            p["role"] = "background"
            p["exclusion_reason"] = (
                "early_all_frame_relative_focus_with_observed_pose_guard"
            )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps))
    return evidence


def apply_furniture(o, inference, source_ledger):
    ledger = {str(r["id"]): r for r in source_ledger["observations"]}
    out = []
    for p in o["persons"]:
        if (
            p.get("role", "main") != "main"
            or not 3 <= len(p["frames"]) <= o["frame_count"] * 0.2
        ):
            continue
        if any(
            (
                str(p["person_id"]) + "/" + f in o["candidate_region_index"]
                for f in p["frames"]
            )
        ):
            continue
        rr = [
            ledger.get(str(p.get("observation_ids", {}).get(f)), {})
            for f in p["frames"]
        ]
        poses = [np.asarray(r.get("pose", []), float) for r in rr]
        if any((r.get("face_ids") for r in rr)) or not all(
            (a.shape == (17, 3) and max(a[:3, 2]) < 0.3 for a in poses)
        ):
            continue
        ev = []
        for f, a in zip(p["frames"], poses):
            pts = np.rint(a[a[:, 2] >= 0.3, :2]).astype(int)
            up = np.rint(a[5:11, :2][a[5:11, 2] >= 0.3]).astype(int)
            types = {
                word: [
                    mask
                    for (mask, score) in zip(*inference(int(f), word))
                    if score >= 0.5
                ]
                for word in ["chair", "sofa", "bench", "person"]
            }
            shapes = [mm.shape for masks in types.values() for mm in masks]
            if shapes:
                (hh, ww) = shapes[0]
                assert all((sh == (hh, ww) for sh in shapes))
                raw = a[a[:, 2] >= 0.3, :2]
                if (
                    not np.isfinite(raw).all()
                    or (raw < 0).any()
                    or (raw[:, 0] >= ww).any()
                    or (raw[:, 1] >= hh).any()
                ):
                    ev.append(
                        dict(
                            frame=f,
                            passed=False,
                            reason="pose_points_outside_image_no_exclusion",
                        )
                    )
                    continue
                up[:, 0] = up[:, 0].clip(0, ww - 1)
                up[:, 1] = up[:, 1].clip(0, hh - 1)
                pts[:, 0] = pts[:, 0].clip(0, ww - 1)
                pts[:, 1] = pts[:, 1].clip(0, hh - 1)
            furniture = (
                max(
                    [
                        float(mm[up[:, 1], up[:, 0]].mean())
                        for word in ["chair", "sofa", "bench"]
                        for mm in types[word]
                    ]
                    or [0]
                )
                if len(up)
                else 0
            )
            person = (
                max(
                    [float(mm[pts[:, 1], pts[:, 0]].mean()) for mm in types["person"]]
                    or [0]
                )
                if len(pts)
                else 1
            )
            owned = []
            for mm in types["person"]:
                owners = []
                (h, w) = mm.shape
                for q in o["persons"]:
                    if (
                        q["person_id"] == p["person_id"]
                        or q.get("role", "main") != "main"
                    ):
                        continue
                    a2 = np.asarray(
                        ledger.get(str(q.get("observation_ids", {}).get(f)), {}).get(
                            "pose", []
                        ),
                        float,
                    )
                    if a2.shape != (17, 3) or (a2[:3, 2] >= 0.3).sum() < 2:
                        continue
                    xy = np.rint(a2[:3, :2][a2[:3, 2] >= 0.3]).astype(int)
                    if (
                        mm[xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)].mean()
                        >= 0.8
                    ):
                        owners.append(q["person_id"])
                owned.append(owners)
            ev.append(
                dict(
                    frame=f,
                    passed=bool(
                        len(up) >= 2
                        and furniture >= 0.8
                        and (person == 0)
                        and owned
                        and all(owned)
                    ),
                    furniture=furniture,
                    person=person,
                    owners=owned,
                )
            )
        passed = bool(ev) and all((x["passed"] for x in ev))
        out.append(dict(id=p["person_id"], passed=passed, frames=ev))
        if passed:
            p["role"] = "nonperson"
            p["exclusion_reason"] = (
                "early_furniture_supported_anchors_with_independent_person_owners"
            )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    return out


def foreground_infer(base, ledger, current):
    proposal = infer(base, ledger)
    ids = {p["person_id"] for p in current["persons"]}
    faces = collections.defaultdict(dict)
    for f in ledger["faces"].values():
        e = f.get("entity")
        if e not in ids:
            continue
        b = f["face_box"]
        faces[e][f["frame"]] = max(0, b[3] - b[1]) / ledger["height"]
    medians = {
        e: float(np.median(list(ff.values())))
        for (e, ff) in faces.items()
        if len(ff) >= 3
    }
    scene_head = float(np.median(list(medians.values()))) if len(medians) >= 3 else None
    evidence = []
    excluded = []
    for e in sorted(set(proposal["excluded"]) & ids):
        h90 = (
            float(np.quantile(list(faces[e].values()), 0.9))
            if len(faces[e]) >= 3
            else None
        )
        eligible = (
            scene_head is not None and h90 is not None and (h90 < 0.7 * scene_head)
        )
        evidence.append(
            dict(
                entity=e,
                head_samples=len(faces[e]),
                head90=h90,
                scene_median_head=scene_head,
                head_scale_pass=eligible,
            )
        )
        if eligible:
            excluded.append(e)
    return dict(
        excluded=excluded,
        evidence=evidence,
        head_ratio=0.7,
        minimum_head_samples=3,
        body_depth_policy=proposal["policy"],
        labels_used=False,
        target_used=False,
        reference_used=False,
    )


def merge(base, old, cross, regions):
    mapping = {
        int(k): v for (k, v) in cross["crossshot_candidate"]["entity_map"].items()
    }
    groups = defaultdict(list)
    for e in base["entities"]:
        groups[mapping[e["id"]]].append(e)
    obs = {o["observation_id"]: o for o in regions["observations"]}
    oldent = {e["id"]: e for e in old["entities"]}
    for group in groups.values():
        if len(group) < 2:
            continue
        used = set()
        for e in group:
            assert (
                e["observations"] == oldent[e["id"]]["observations"]
            ), "Recompute cross-shot evidence after ownership change"
            fs = {
                obs[i]["frame"]
                for i in e["observations"] + e.get("secondary_observations", [])
            }
            assert not fs & used, "Simultaneous bodies cannot merge"
            used |= fs
    result = copy.deepcopy(base)
    entities = []
    for eid, group in sorted(groups.items()):
        ent = copy.deepcopy(group[0])
        ent["id"] = eid
        for key in ["observations", "secondary_observations", "source_entity_ids"]:
            ent[key] = sorted({x for e in group for x in e.get(key, [])})
        ent["counted"] = any((e["counted"] for e in group))
        ent["crossshot_source_entities"] = [e["id"] for e in group]
        entities.append(ent)
    result["entities"] = entities
    for field in ["body_observation_to_entity", "secondary_observation_to_entity"]:
        result[field] = {k: mapping[v] for (k, v) in base[field].items()}
    historical = {
        k: result.pop(k)
        for k in [
            "entity_map",
            "entity_map_semantics",
            "ownership_source_entity_to_entities",
            "association_candidate",
            "association_source_annotations",
            "ownership_source_annotations",
        ]
        if k in result
    }
    result["pre_crossshot_source_annotations"] = dict(
        entity_namespace="pre_crossshot_ownership_entities", annotations=historical
    )
    result["entity_map"] = {str(e["id"]): e["id"] for e in entities}
    result["entity_map_semantics"] = (
        "Identity map of current entities. Cross-shot lineage is in crossshot_candidate.entity_map; per-observation maps are authoritative."
    )
    result["face_node_to_entities"] = {
        k: sorted({mapping[e] for e in es})
        for (k, es) in base["face_node_to_entities"].items()
    }
    result["scope"] = [
        dict(
            entity=e["id"],
            counted=e["counted"],
            status="retained" if e["counted"] else "excluded",
        )
        for e in entities
    ]
    result["crossshot_candidate"] = cross["crossshot_candidate"]
    result["crossshot_receipt"] = cross.get("crossshot_receipt")
    result["count"] = result["N_main"] = sum((bool(e["counted"]) for e in entities))
    result["N_all"] = len(entities)
    return result


CONFIG = dict(
    pose_confidence=0.3,
    ankle_confidence=0.5,
    wrist_smoothing_half_seconds=0.1,
    wrist_difference_seconds=0.3,
    minimum_face_side=8,
    face_samples=8,
    face_resize=64,
    core_overlap_fraction=0.25,
    boundary_margin=0.02,
    post_exit_seconds=0.5,
)
read = lambda p: json.loads(Path(p).read_text())


from evaluation import digest as sha


def objsha(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _mid(kp, ids, conf):
    if any(
        (
            len(kp) <= j
            or len(kp[j]) < 3
            or kp[j][2] < conf
            or (not np.isfinite(kp[j]).all())
            for j in ids
        )
    ):
        return None
    return np.mean([kp[j][:2] for j in ids], axis=0)


def _overlap(a, b):
    area = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(area, 1e-09)


def _wrist(points, fps):
    half = max(1, round(CONFIG["wrist_smoothing_half_seconds"] * fps))
    lag = max(1, round(CONFIG["wrist_difference_seconds"] * fps))
    smooth = {}
    for f in points:
        local = [points[n] for n in range(f - half, f + half + 1) if n in points]
        if len(local) >= max(3, half + 1):
            smooth[f] = np.median(local, axis=0)
    speeds = [
        float(np.linalg.norm(smooth[f + lag] - smooth[f]) / (lag / fps))
        for f in smooth
        if f + lag in smooth
    ]
    return dict(
        frames=len(points),
        seconds=len(points) / fps,
        smooth_frames=len(smooth),
        difference_pairs=len(speeds),
        median_speed=float(np.median(speeds)) if speeds else None,
        speed90=float(np.quantile(speeds, 0.9)) if speeds else None,
        robust_range=(
            (
                np.quantile(list(smooth.values()), 0.9, axis=0)
                - np.quantile(list(smooth.values()), 0.1, axis=0)
            ).tolist()
            if smooth
            else None
        ),
    )


def _signature(s):
    return (s["face_node"], int(s["frame"]), str(s["observation"]), tuple(s["box"]))


def _fixed_samples(owned):
    fs = sorted(owned)
    n = min(CONFIG["face_samples"], len(fs))
    ii = (
        sorted(set((round(i * (len(fs) - 1) / (n - 1)) for i in range(n))))
        if n > 1
        else [0] if n else []
    )
    return [owned[fs[i]] for i in ii]


def extract(base, reg, graph, detail, ledger, entities, quality_cache=()):
    (W, H) = (reg["width"], reg["height"])
    fps = float(entities["batch_receipt"]["source_fps"])
    nf = int(entities["batch_receipt"]["source_frame_count"])
    assert fps > 0 and nf > 0
    obs = {o["observation_id"]: o for o in reg["observations"]}
    face_view = EF.resolve(base, graph, detail, reg)
    det = {
        x["body_observation_index"]: x["detection"]
        for x in ledger.get("observation_ledger", [])
        if x.get("role") == "primary" and "body_observation_index" in x
    }
    old_owner = {i: e["id"] for e in entities["entities"] for i in e["observations"]}
    owner = {i: e["id"] for e in base["entities"] for i in e["observations"]}
    assert set(old_owner) == set(
        owner
    ), "Scope features require same actual primary observations"
    old_to_new = defaultdict(set)
    for i, eid in owner.items():
        old_to_new[old_owner[i]].add(eid)
    old_shots = defaultdict(list)
    for s in entities["scope_candidate"]["entity_shots"]:
        old_shots[s["shot"], s["entity"]].append(s)
    cuts = [0] + entities["scope_candidate"]["cuts"] + [nf]
    core_by_shot = {
        s["shot"]: sorted({n for old in s["core_entities"] for n in old_to_new[old]})
        for s in entities["scope_candidate"]["shot_decisions"]
    }
    cached = {}
    cache_sources = {}
    raw_visibility = []
    for ev in quality_cache:
        for e in ev.get("entities", []):
            for sample in e["samples"]:
                if sample.get("valid", False):
                    cached[_signature(sample)] = sample
        raw_visibility.extend(ev.get("raw_face_visibility", {}).get("recovered", []))
    data = {}
    duplicate_primary = []
    owned_faces = {}
    multiple_owned_faces = []
    for e in base["entities"]:
        eid = e["id"]
        frames = {}
        ff = {}
        for i in sorted(e["observations"], key=lambda x: (obs[x]["frame"], str(x))):
            o = obs[i]
            f = o["frame"]
            b = effective_box(base, i, o)
            kp = effective_pose(base, i, det.get(i, {}))
            if f in frames:
                duplicate_primary.append(
                    dict(entity=eid, frame=f, additional_observation=i)
                )
                continue
            row = dict(
                frame=f,
                observation=i,
                box=b,
                center=[(b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H],
                height=(b[3] - b[1]) / H,
                wrist={},
            )
            shoulder = _mid(kp, [5, 6], CONFIG["pose_confidence"])
            ankle = _mid(kp, [15, 16], CONFIG["ankle_confidence"])
            if ankle is not None:
                row["ankle"] = (ankle / [W, H]).tolist()
            if shoulder is not None:
                scale = max(
                    float(
                        np.linalg.norm(np.asarray(kp[5][:2]) - np.asarray(kp[6][:2]))
                    ),
                    0.15 * (b[3] - b[1]),
                    8.0,
                )
                for j in [9, 10]:
                    w = _mid(kp, [j], CONFIG["pose_confidence"])
                    if w is not None:
                        row["wrist"][str(j)] = ((w - shoulder) / scale).tolist()
            row["pose_head_points"] = sum(
                (
                    len(kp) > j and kp[j][2] >= CONFIG["pose_confidence"]
                    for j in [0, 1, 2, 3, 4]
                )
            )
            frames[f] = row
        for node in face_view["faces_by_entity"][eid]:
            f = node["frame"]
            fb = node["face_box"]
            fn = node["face_id"]
            if min(fb[2] - fb[0], fb[3] - fb[1]) < CONFIG["minimum_face_side"]:
                continue
            face = dict(
                frame=f,
                face_node=fn,
                observation=node["body_observation_id"],
                box=fb,
                attachment_status=node["attachment_status"],
                face_owner_source=node["owner_source"],
            )
            if f in ff:
                multiple_owned_faces.append(
                    dict(
                        entity=eid,
                        frame=f,
                        face_ids=[ff[f]["face_node"], fn],
                        action="fixed_first_face_id_for_quality_only",
                    )
                )
                continue
            ff[f] = face
        data[eid] = frames
        owned_faces[eid] = ff
    requests = {}
    qdefs = {}
    for eid, ff in owned_faces.items():
        qdefs[eid, -1] = (len(ff), _fixed_samples(ff))
        for shot, (start, end) in enumerate(zip(cuts, cuts[1:])):
            subset = {f: x for (f, x) in ff.items() if start <= f < end}
            qdefs[eid, shot] = (len(subset), _fixed_samples(subset))
        for key, (n, samples) in list(qdefs.items()):
            if key[0] != eid:
                continue
            for s in samples:
                sig = _signature(s)
                if sig not in cached:
                    requests[sig] = s
    byframe = defaultdict(list)
    for sig, s in requests.items():
        byframe[s["frame"]].append((sig, s))
    decoded = 0
    cap = None
    if byframe:
        cap = cv2.VideoCapture(reg["video"])
        try:
            for f, rs in sorted(byframe.items()):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                (ok, im) = cap.read()
                assert ok, (reg["video"], f)
                assert im.shape[:2] == (H, W)
                decoded += 1
                for sig, s in rs:
                    (x1, y1, x2, y2) = [round(x) for x in s["box"]]
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(W, x2)
                    y2 = min(H, y2)
                    if min(x2 - x1, y2 - y1) < CONFIG["minimum_face_side"]:
                        cached[sig] = dict(
                            **s, valid=False, reason="clipped_face_too_small"
                        )
                        continue
                    crop = im[y1:y2, x1:x2]
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    norm = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                    cached[sig] = dict(
                        **s,
                        valid=True,
                        crop_box=[x1, y1, x2, y2],
                        lap64=float(cv2.Laplacian(norm, cv2.CV_64F).var()),
                        contrast64=float(norm.std()),
                        inner_lap64=float(
                            cv2.Laplacian(norm[6:-6, 6:-6], cv2.CV_64F).var()
                        ),
                        source_pixel_sha256=hashlib.sha256(crop.tobytes()).hexdigest()
                    )
        finally:
            cap.release()

    def quality(eid, shot):
        (n, ss) = qdefs[eid, shot]
        return dict(
            owned_face_frames=n,
            owned_face_seconds=n / fps,
            samples=[dict(cached[_signature(s)], **s) for s in ss],
        )

    entities = []
    for ent in base["entities"]:
        eid = ent["id"]
        frames = data[eid]
        sources = sorted({old_owner[i] for i in ent["observations"]})
        shots = []
        for shot, (start, end) in enumerate(zip(cuts, cuts[1:])):
            fs = sorted((f for f in frames if start <= f < end))
            if not fs:
                continue
            rr = [frames[f] for f in fs]
            cores = [c for c in core_by_shot.get(shot, []) if c != eid]
            old = [s for oldid in sources for s in old_shots.get((shot, oldid), [])]
            counted_before = any((s["candidate_counted"] for s in old))
            original_counted = any((s["original_counted"] for s in old))
            spatial = bool(old) and all(
                (
                    s["candidate_status"] == "retained_spatial_scope_uncertain"
                    for s in old
                )
            )
            wrists = {
                j: _wrist(
                    {
                        r["frame"]: np.asarray(r["wrist"][j])
                        for r in rr
                        if j in r["wrist"]
                    },
                    fps,
                )
                for j in ["9", "10"]
            }
            ankle_rows = [
                dict(frame=r["frame"], point=r["ankle"]) for r in rr if "ankle" in r
            ]
            gaps = []
            overlap = []
            height_ratios = []
            for r in rr:
                f = r["frame"]
                crow = [(c, data[c][f]) for c in cores if f in data[c]]
                ankles = [(c, x["ankle"]) for (c, x) in crow if "ankle" in x]
                if "ankle" in r and len(ankles) >= 2:
                    yy = float(np.median([p[1] for (c, p) in ankles]))
                    gaps.append(
                        dict(
                            frame=f,
                            gap=yy - r["ankle"][1],
                            core_count=len(ankles),
                            candidate_ankle=r["ankle"],
                            core_ankles=[dict(entity=c, point=p) for (c, p) in ankles],
                        )
                    )
                overlap_values = [
                    dict(
                        entity=c,
                        fraction_core_box=_overlap(r["box"], x["box"]),
                        core_head_points=x["pose_head_points"],
                    )
                    for (c, x) in crow
                    if _overlap(r["box"], x["box"]) >= CONFIG["core_overlap_fraction"]
                ]
                if overlap_values:
                    overlap.append(dict(frame=f, core=overlap_values))
                if len(crow) >= 2:
                    height_ratios.append(
                        r["height"]
                        / max(1e-09, float(np.median([x["height"] for (c, x) in crow])))
                    )
            (first, last) = (rr[0], rr[-1])
            dx = last["center"][0] - first["center"][0]
            steps = [
                b["center"][0] - a["center"][0]
                for (a, b) in zip(rr, rr[1:])
                if b["frame"] - a["frame"] <= 2
            ]
            monotonic = (
                sum((s * dx >= -1e-12 for s in steps)) / len(steps)
                if steps and abs(dx) > 0
                else 0.0
            )
            at_boundary = (
                dx < 0
                and last["box"][0] <= CONFIG["boundary_margin"] * W
                or (dx > 0 and last["box"][2] >= (1 - CONFIG["boundary_margin"]) * W)
            )
            remain = sorted(
                (
                    f
                    for f in range(last["frame"] + 1, end)
                    if sum((f in data[c] for c in cores)) >= 2
                )
            )
            exit_before = (end - 1 - last["frame"]) / fps >= CONFIG[
                "post_exit_seconds"
            ] and len(remain) / fps >= CONFIG["post_exit_seconds"]
            trajectory = dict(
                first_center=first["center"],
                last_center=last["center"],
                net_dx=dx,
                monotonic_fraction=monotonic,
                boundary_exit=bool(at_boundary),
                exit_before_shot_end=bool(exit_before),
                last_frame=last["frame"],
                remaining_core_frames=len(remain),
                remaining_core_seconds=len(remain) / fps,
                box_overlap_core_frames=[x["frame"] for x in overlap],
                box_overlap_core_seconds=len(overlap) / fps,
                box_overlap_details=overlap,
                foreground_height_ratio=(
                    float(np.median(height_ratios)) if height_ratios else 0.0
                ),
                foreground_height_ratio_definition="candidate body height / median of >=2 concurrent core body heights",
                centers=[
                    dict(frame=r["frame"], center=r["center"], box=r["box"]) for r in rr
                ],
            )
            shots.append(
                dict(
                    shot=shot,
                    start=start,
                    end=end,
                    frames=len(fs),
                    coverage=len(fs) / (end - start),
                    observed_frames=fs,
                    spatial_only=spatial,
                    newly_excluded=bool(original_counted and (not counted_before)),
                    source_statuses=[
                        dict(
                            entity=s["entity"],
                            status=s["candidate_status"],
                            counted=s["candidate_counted"],
                            original_counted=s["original_counted"],
                        )
                        for s in old
                    ],
                    core_entities=cores,
                    wrist=wrists,
                    ankles=dict(
                        frames=len(ankle_rows),
                        seconds=len(ankle_rows) / fps,
                        observed=ankle_rows,
                        core_gap_rows=gaps,
                    ),
                    trajectory=trajectory,
                    quality=quality(eid, shot),
                )
            )
        raw = [x for x in raw_visibility if owner.get(x["observation"]) == eid]
        entities.append(
            dict(
                entity=eid,
                counted_before=bool(ent["counted"]),
                source_entities=sources,
                quality=quality(eid, -1),
                raw_visibility_only=dict(
                    frames=len({x["frame"] for x in raw}),
                    recovered=raw,
                    used_as_owned_quality=False,
                ),
                shots=shots,
            )
        )
    return dict(
        schema="scope_features_effective_faces",
        video_sha256=base["video_sha256"],
        fps=fps,
        frame_count=nf,
        width=W,
        height=H,
        configuration=CONFIG,
        entities=entities,
        source_sha256={
            k: objsha(v)
            for (k, v) in dict(
                regions=reg, graph=graph, details=detail, ledger=ledger
            ).items()
        },
        face_cache_sha256=cache_sources,
        base_sha256=objsha(base),
        feature_code_sha256=sha(__file__),
        face_resolver_sha256=sha(EF.__file__),
        effective_observations_sha256=sha(Path(__file__).with_name("observations.py")),
        decoded_additional_face_frames=decoded,
        quality_cache_hits=sum((len(ss) for (n, ss) in qdefs.values())) - len(requests),
        multiple_primary_observations=duplicate_primary,
        multiple_owned_faces_same_frame=multiple_owned_faces,
        effective_face_diagnostics=face_view["diagnostics"],
        geometry_basis="Canonical primary observations with selected same-frame box overrides and invalid-joint exclusions.",
        face_quality_basis="Independent current face identity ownership, including secondary attachments and detached actual faces.",
        target_count_used=False,
        reference_used=False,
        labels_used=False,
        limitations=[
            "Bounding-box overlap is an occlusion proxy, not semantic irrelevance or proof of physical foreground ordering.",
            "Laplacian and pose motion are visibility/activity proxies, not action correctness.",
            "Primary observation policy is deterministic first actual observation for same-frame duplicates; duplicates are recorded.",
            "Face visibility and body coverage are different quantities.",
        ],
    )


EMERGENCE_CONFIG = dict(
    head_confidence=0.5,
    minimum_head_points=3,
    minimum_overlap_frames=3,
    overlap_fraction=0.25,
    separated_overlap_fraction=0.1,
    first_head_window_seconds=0.3,
    maximum_crossing_gap_seconds=0.1,
    post_head_seconds=0.5,
    minimum_head_distance_pixels=8.0,
)


def overlap(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / max(1e-09, (b[2] - b[0]) * (b[3] - b[1]))


def head(kp, face):
    valid = [
        p
        for p in kp[:5]
        if len(p) >= 3
        and p[2] >= EMERGENCE_CONFIG["head_confidence"]
        and all((math.isfinite(v) for v in p))
    ]
    if len(valid) >= EMERGENCE_CONFIG["minimum_head_points"]:
        return dict(
            point=[statistics.median((p[j] for p in valid)) for j in (0, 1)],
            source="actual_pose_head",
            points=len(valid),
        )
    if face is not None:
        b = face["face_box"]
        if (
            len(b) == 4
            and min(b[2] - b[0], b[3] - b[1]) >= 8
            and all((math.isfinite(v) for v in b))
        ):
            return dict(
                point=[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                source="actual_unique_owned_face",
                points=0,
            )
    return None


def consecutive_blocks(fs):
    blocks = []
    for f in sorted(fs):
        if not blocks or f != blocks[-1][-1] + 1:
            blocks.append([f])
        else:
            blocks[-1].append(f)
    return blocks


def extract_emergence(base, ev, reg, graph, detail, ledger):
    fps = ev["fps"]
    assert ev["base_sha256"] == objsha(base)
    obs = {o["observation_id"]: o for o in reg["observations"]}
    face_view = EF.resolve(base, graph, detail, reg)
    det = {
        x["body_observation_index"]: x["detection"]
        for x in ledger.get("observation_ledger", [])
        if x.get("role") == "primary" and "body_observation_index" in x
    }
    data = {}
    for e in base["entities"]:
        eid = e["id"]
        rows = {}
        for i in sorted(e["observations"], key=lambda i: (obs[i]["frame"], str(i))):
            o = obs[i]
            f = o["frame"]
            if f in rows:
                continue
            face_ids = face_view["body_face_ids"][str(i)]
            face = face_view["faces"][face_ids[0]] if face_ids else None
            rows[f] = dict(
                observation=i,
                box=effective_box(base, i, o),
                head=head(effective_pose(base, i, det.get(i, {})), face),
                owned_face=face is not None,
            )
        data[eid] = rows
    out = []
    for e in ev["entities"]:
        eid = e["entity"]
        rows = data[eid]
        for s in e["shots"]:
            (start, end) = (s["start"], s["end"])
            dx = s["trajectory"]["net_dx"]
            events = []
            attempted = []
            if dx == 0:
                out.append(
                    dict(
                        entity=eid,
                        shot=s["shot"],
                        supported=False,
                        events=[],
                        examined=[],
                    )
                )
                continue
            direction = -1 if dx < 0 else 1
            for core in s["core_entities"]:
                cr = {f: r for (f, r) in data[core].items() if start <= f < end}
                headfs = sorted((f for (f, r) in cr.items() if r["head"]))
                if not headfs:
                    continue
                first = headfs[0]
                joint = sorted((f for f in cr if f in rows))
                measured = []
                for f in joint:
                    (a, b) = (rows[f], cr[f])
                    if not b["head"]:
                        continue
                    hp = b["head"]["point"]
                    edge = a["box"][2] if direction < 0 else a["box"][0]
                    separation = (hp[0] - edge) * -direction
                    h1 = a["head"]
                    distinct = bool(
                        h1
                        and math.dist(hp, h1["point"])
                        >= EMERGENCE_CONFIG["minimum_head_distance_pixels"]
                    )
                    measured.append(
                        dict(
                            frame=f,
                            core_head=hp,
                            head_source=b["head"]["source"],
                            trailing_edge=edge,
                            signed_separation=separation,
                            vertical_inside=a["box"][1] <= hp[1] <= a["box"][3],
                            fraction_core_box=overlap(a["box"], b["box"]),
                            distinct_heads=distinct,
                            candidate_observation=a["observation"],
                            core_observation=b["observation"],
                        )
                    )
                overlaps = [
                    r
                    for r in measured
                    if r["fraction_core_box"] >= EMERGENCE_CONFIG["overlap_fraction"]
                    and r["distinct_heads"]
                ]
                attempts = dict(
                    core=core,
                    first_core_head_frame=first,
                    true_overlap_frames=[r["frame"] for r in overlaps],
                    crossings=[],
                )
                for before, after in zip(measured, measured[1:]):
                    if before["head_source"] != after["head_source"]:
                        continue
                    if not (
                        before["signed_separation"] <= 0 < after["signed_separation"]
                        and before["vertical_inside"]
                        and after["vertical_inside"]
                    ):
                        continue
                    if after["frame"] - before["frame"] > max(
                        1, round(EMERGENCE_CONFIG["maximum_crossing_gap_seconds"] * fps)
                    ):
                        continue
                    if after["frame"] - first > math.ceil(
                        EMERGENCE_CONFIG["first_head_window_seconds"] * fps
                    ):
                        continue
                    if not before["distinct_heads"] or not after["distinct_heads"]:
                        continue
                    local_overlap = [
                        r
                        for r in overlaps
                        if first
                        <= r["frame"]
                        <= after["frame"]
                        + math.ceil(EMERGENCE_CONFIG["first_head_window_seconds"] * fps)
                    ]
                    post = []
                    for f in headfs:
                        if f <= after["frame"]:
                            continue
                        b = cr[f]
                        a = rows.get(f)
                        if a is None:
                            post.append(f)
                            continue
                        h = b["head"]["point"]
                        edge = a["box"][2] if direction < 0 else a["box"][0]
                        if (h[0] - edge) * -direction > 0 and overlap(
                            a["box"], b["box"]
                        ) <= EMERGENCE_CONFIG["separated_overlap_fraction"]:
                            post.append(f)
                    blocks = consecutive_blocks(post)
                    longest = max(blocks, key=len) if blocks else []
                    record = dict(
                        core=core,
                        first_core_head_frame=first,
                        crossing_before=before,
                        crossing_after=after,
                        true_overlap_frames=[r["frame"] for r in local_overlap],
                        subsequent_independent_head_frames=longest,
                        subsequent_independent_head_seconds=len(longest) / fps,
                        subsequent_owned_face_frames=[
                            f for f in longest if cr[f]["owned_face"]
                        ],
                        supported=len(local_overlap)
                        >= EMERGENCE_CONFIG["minimum_overlap_frames"]
                        and len(longest)
                        >= math.ceil(EMERGENCE_CONFIG["post_head_seconds"] * fps),
                    )
                    attempts["crossings"].append(record)
                    if record["supported"]:
                        events.append(record)
                attempted.append(attempts)
            out.append(
                dict(
                    entity=eid,
                    shot=s["shot"],
                    supported=bool(events),
                    events=events,
                    examined=attempted,
                )
            )
    return dict(
        schema="core_emergence_effective_faces",
        configuration=EMERGENCE_CONFIG,
        video_sha256=ev["video_sha256"],
        base_sha256=objsha(base),
        feature_code_sha256=ev["feature_code_sha256"],
        emergence_code_sha256=sha(__file__),
        face_resolver_sha256=sha(EF.__file__),
        effective_observations_sha256=sha(Path(__file__).with_name("observations.py")),
        source_sha256={
            k: objsha(v)
            for (k, v) in dict(
                regions=reg, graph=graph, details=detail, ledger=ledger
            ).items()
        },
        rows=out,
        missing_frame_boxes_created=False,
        labels_used=False,
        reference_used=False,
        target_count_used=False,
        limitation="The event verifies a head emerging past a moving box edge. It does not by itself prove semantic irrelevance.",
    )


def apply_to_features(ev, events):
    assert (
        ev["video_sha256"] == events["video_sha256"]
        and ev["base_sha256"] == events["base_sha256"]
    )
    out = copy.deepcopy(ev)
    lookup = {(r["entity"], r["shot"]): r for r in events["rows"]}
    for e in out["entities"]:
        for s in e["shots"]:
            s["trajectory"]["core_emergence"] = lookup[e["entity"], s["shot"]]
    out["core_emergence_code_sha256"] = events["emergence_code_sha256"]
    return out


from evaluation.detection import face_tracking as EF
from evaluation.detection.observations import effective_box
from evaluation.detection.observations import effective_pose
