from collections import Counter
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import bisect
import collections
import copy
import hashlib
import itertools
import numpy as np


def materialize_union(base, candidates, obs=None, canonical_ids=None):
    old = {e["id"]: e for e in base["entities"]}
    groups = {e: {e} for e in old}
    parent = {e: e for e in old}

    def root(e):
        while parent[e] != e:
            e = parent[e]
        return e

    merges = [c for c in candidates if c["accepted"]]
    for c in merges:
        (a, b) = (root(c["a"]), root(c["b"]))
        assert a != b
        if obs is not None:
            fs = []
            for g in [groups[a], groups[b]]:
                fs.append(
                    {
                        obs[str(i)]["frame"]
                        for e in g
                        for i in old[e]["observations"]
                        + old[e].get("secondary_observations", [])
                        if canonical_ids is None or str(i) in canonical_ids
                    }
                )
            assert not fs[0] & fs[1], ("Illegal simultaneous union", c["a"], c["b"])
        (keep, drop) = (min(a, b), max(a, b))
        groups[keep] |= groups.pop(drop)
        parent[drop] = keep
    mp = {e: root(e) for e in old}
    out = copy.deepcopy(base)
    entities = []
    for keep, ids in sorted(groups.items()):
        e = copy.deepcopy(old[keep])
        if len(ids) > 1:
            e["observations"] = sorted({i for j in ids for i in old[j]["observations"]})
            e["secondary_observations"] = sorted(
                {i for j in ids for i in old[j].get("secondary_observations", [])},
                key=str,
            )
            e["maintenance_source_entity_ids"] = sorted(ids)
            e["maintenance_source_provenance"] = {
                str(i): {
                    k: old[i][k]
                    for k in [
                        "source_entity_ids",
                        "ownership_source_entities",
                        "crossshot_source_entities",
                        "association_source_scope",
                    ]
                    if k in old[i]
                }
                for i in sorted(ids)
            }
            for field in [
                "source_entity_ids",
                "ownership_source_entities",
                "crossshot_source_entities",
            ]:
                if any((field in old[i] for i in ids)):
                    e[field] = sorted({j for i in ids for j in old[i].get(field, [i])})
            if any(("association_source_scope" in old[i] for i in ids)):
                e["association_source_scope"] = [
                    q
                    for i in sorted(ids)
                    for q in old[i].get("association_source_scope", [])
                ]
            e["counted"] = any((old[i].get("counted", True) for i in ids))
        entities.append(e)
    out["entities"] = entities
    for name in ["body_observation_to_entity", "secondary_observation_to_entity"]:
        out[name] = {i: mp[int(e)] for (i, e) in base.get(name, {}).items()}
    if "face_node_to_entities" in out:
        out["face_node_to_entities"] = {
            f: sorted({mp[int(e)] for e in ee})
            for (f, ee) in base["face_node_to_entities"].items()
        }
    for name in ["face_owner_overrides", "face_body_attachments"]:
        for f, d in out.get(name, {}).items():
            if d.get("entity") is not None:
                d["entity"] = mp[int(d["entity"])]
    if merges:
        out["maintenance_source_scope"] = copy.deepcopy(base.get("scope", []))
        sc = {s["entity"]: s for s in base.get("scope", [])}
        out["scope"] = []
        for e in entities:
            ids = groups[e["id"]]
            if len(ids) == 1 and e["id"] in sc:
                out["scope"].append(copy.deepcopy(sc[e["id"]]))
            else:
                out["scope"].append(
                    dict(
                        entity=e["id"],
                        counted=e["counted"],
                        status="pending_fresh_scope_after_physical_union",
                        aggregation="Provisional union membership; fresh scope is mandatory.",
                    )
                )
        out["N_all"] = len(entities)
        out["N_main"] = out["count"] = sum((e["counted"] for e in entities))
    if "entity_map" in out:
        out["maintenance_prior_entity_map"] = copy.deepcopy(out["entity_map"])
        out["entity_map"] = {
            k: mp.get(int(v), int(v)) for (k, v) in out["entity_map"].items()
        }
    out["maintenance_lineage"] = {str(e): mp[e] for e in sorted(mp)}
    out["maintenance_field_semantics"] = dict(
        source_entity_ids="Inherited source entity namespace; union of original provenance, not current IDs.",
        ownership_source_entities="Inherited ownership-stage source IDs.",
        crossshot_source_entities="Inherited cross-shot-stage source IDs.",
        association_source_scope="Historical source eligibility records; not current scope.",
        entity_map="Inherited source keys with values remapped into current active IDs.",
        maintenance_lineage="Pre-maintenance active entity IDs to current active IDs.",
    )

    def membership(r):
        return collections.Counter(
            (
                str(i)
                for e in r["entities"]
                for i in e["observations"] + e.get("secondary_observations", [])
            )
        )

    assert membership(out) == membership(base)
    assert set(mp) == set(old)
    assert set(mp.values()) == {e["id"] for e in entities}
    assert len(out["entities"]) == len(base["entities"]) - len(merges)
    assert {s["entity"] for s in out["scope"]} == {e["id"] for e in out["entities"]}
    assert set(out.get("entity_map", {}).values()) <= {e["id"] for e in entities}
    if not merges:
        assert out["entities"] == base["entities"]
        assert out["scope"] == base["scope"]
        assert out["N_all"] == base["N_all"]
    return out


def face_features(ledger):
    return {}


POLICY = dict(
    window_frames=24,
    gap_frames=24,
    min_frames=3,
    body_positive=0.8,
    face_positive=0.45,
    margin=0.08,
    pose_distance=0.35,
    min_pose_points=3,
    reference_used=False,
    labels_used=False,
    target_used=False,
    dinov2_used=False,
)


def prototype(seq, vd, vf):
    vv = [(o["frame"], o["id"], vd[o["id"]]) for o in seq if o["id"] in vd]
    ff = [(o["frame"], f, vf[f]) for o in seq for f in o["face_ids"] if f in vf]

    def pool(rows):
        if len({r[0] for r in rows}) < POLICY["min_frames"]:
            return None
        z = np.array([r[2] for r in rows]).mean(0)
        return z / max(np.linalg.norm(z), 1e-12)

    return dict(
        body=pool(vv),
        face=pool(ff),
        body_sources=[r[:2] for r in vv],
        face_sources=[r[:2] for r in ff],
    )


from evaluation.ops import compare_prototypes as compare


def infer(ledger, base):
    canonical_ids = set(ledger["canonical_observation_ids"])
    assert canonical_ids <= {o["id"] for o in ledger["observations"]}
    aliases = ledger["canonical_observation_map"]
    assert set(aliases) == {o["id"] for o in ledger["observations"]}
    assert canonical_ids == {i for (i, a) in aliases.items() if i == a}
    assert all(
        (
            not o["face_ids"]
            for o in ledger["observations"]
            if o["id"] not in canonical_ids
        )
    )
    observations = ledger["observations"]
    obs = {o["id"]: o for o in observations}
    owner = {str(i): int(e) for (i, e) in base["body_observation_to_entity"].items()}
    owner.update(
        {
            str(i): int(e)
            for (i, e) in base.get("secondary_observation_to_entity", {}).items()
        }
    )
    by = collections.defaultdict(list)
    for i, e in owner.items():
        if i in canonical_ids:
            by[e].append(obs[i])
    for e in by:
        by[e].sort(key=lambda o: (o["frame"], o["id"]))
    (vd, status) = body_features([o for o in observations if o["id"] in canonical_ids])
    vf = face_features(ledger)
    masks = Regions(ledger["source_root"])
    mask_checks = []
    for i in list(vd):
        o = obs[i]
        loaded = masks.load(o)
        if loaded is None:
            raise ValueError("Available body feature has no real mask: " + i)
        override_check = (
            validate_override(o, loaded, ledger["video_sha256"])
            if (o.get("region_override") or {}).get("evidence", {}).get("feature_file")
            else None
        )
        packed_sha = hashlib.sha256(
            np.packbits(loaded[0], axis=-1).tobytes()
        ).hexdigest()
        row = o["feature"].get("row") or {}
        expected = row.get("mask_sha256")
        if not o.get("region_override") and expected and (expected != packed_sha):
            raise ValueError("Stale mask feature: " + i)
        mask_checks.append(
            dict(
                observation=i,
                mask_digest=packed_sha,
                expected=expected,
                override=bool(o.get("region_override")),
                override_semantic_check=override_check,
            )
        )
    cuts = ledger.get("shot_boundary_evidence", [])
    if isinstance(cuts, dict):
        cuts = cuts.get("cuts", [])
    cuts = sorted(
        (
            int(r.get("boundary", r.get("frame"))) if isinstance(r, dict) else int(r)
            for r in cuts
            if not isinstance(r, dict) or r.get("accepted", True)
        )
    )
    shot = lambda f: bisect.bisect_right(cuts, f)
    frames = {e: {o["frame"] for o in v} for (e, v) in by.items()}
    candidates = []
    overlaps = []
    cache = {}

    def get(e, lo, hi):
        k = (e, lo, hi)
        if k not in cache:
            cache[k] = prototype([o for o in by[e] if lo <= o["frame"] <= hi], vd, vf)
        return cache[k]

    for aa, bb in itertools.combinations(sorted(by), 2):
        common = frames[aa] & frames[bb]
        if common:
            overlaps.append(
                dict(
                    a=aa,
                    b=bb,
                    frames=sorted(common),
                    reason="unresolved_same_frame_observations_no_union",
                )
            )
            continue
        (a, b) = (aa, bb) if max(frames[aa]) < min(frames[bb]) else (bb, aa)
        if max(frames[a]) >= min(frames[b]):
            continue
        end = max(frames[a])
        start = min(frames[b])
        gap = start - end
        if gap > POLICY["gap_frames"]:
            continue
        reasons = []
        if shot(end) != shot(start):
            reasons.append("shot_boundary")
        g = geometry(by[a][-1], by[b][0])
        if (
            g["n"] < POLICY["min_pose_points"]
            or g["median"] is None
            or g["median"] > POLICY["pose_distance"]
        ):
            reasons.append("endpoint_pose_unsupported")
        pa = get(a, end - POLICY["window_frames"] + 1, end)
        pb = get(b, start, start + POLICY["window_frames"] - 1)
        scores = compare(pa, pb)
        for k, t in [
            ("body", POLICY["body_positive"]),
            ("face", POLICY["face_positive"]),
        ]:
            if scores[k] is None:
                reasons.append("insufficient_multiframe_" + k)
            elif scores[k] < t:
                reasons.append(k + "_below_positive_gate")
        comp = []
        margins = {}
        for side, lo, hi, target, excluded in [
            ("left", end - 23, end, pb, a),
            ("right", start, start + 23, pa, b),
        ]:
            for e in sorted(by):
                if e in [a, b]:
                    continue
                p = get(e, lo, hi)
                if not p["body_sources"] and (not p["face_sources"]):
                    continue
                cs = compare(p, target)
                comp.append(
                    dict(
                        side=side,
                        entity=e,
                        scores=cs,
                        body_frames=sorted({r[0] for r in p["body_sources"]}),
                        face_frames=sorted({r[0] for r in p["face_sources"]}),
                    )
                )
            for k in ["body"]:
                values = [
                    r["scores"][k]
                    for r in comp
                    if r["side"] == side and r["scores"][k] is not None
                ]
                margin = (
                    scores[k] - max(values)
                    if values and scores[k] is not None
                    else None
                )
                margins[side + "_" + k] = margin
                if margin is not None and margin < POLICY["margin"]:
                    reasons.append(side + "_" + k + "_competing_identity")
        candidates.append(
            dict(
                a=a,
                b=b,
                end_frame=end,
                start_frame=start,
                gap=gap,
                geometry=g,
                scores=scores,
                margins=margins,
                competition=comp,
                source_observations=[by[a][-1]["id"], by[b][0]["id"]],
                body_sources=[pa["body_sources"], pb["body_sources"]],
                face_sources=[pa["face_sources"], pb["face_sources"]],
                rejections=reasons,
                accepted=False,
            )
        )
    groups = {e: {e} for e in by}
    parent = {e: e for e in by}

    def root(e):
        while parent[e] != e:
            e = parent[e]
        return e

    for c in sorted(
        candidates,
        key=lambda c: (c["scores"]["body"] or -1) + (c["scores"]["face"] or -1),
        reverse=True,
    ):
        if c["rejections"]:
            continue
        (a, b) = (root(c["a"]), root(c["b"]))
        if a == b:
            c["rejections"].append("already_connected")
            continue
        occupied_a = set.union(*(frames[e] for e in groups[a]))
        occupied_b = set.union(*(frames[e] for e in groups[b]))
        if occupied_a & occupied_b:
            c["rejections"].append("union_group_simultaneous_observations")
            continue
        (keep, drop) = (min(a, b), max(a, b))
        groups[keep] |= groups.pop(drop)
        parent[drop] = keep
        c["accepted"] = True
    materialize = materialize_union
    out = materialize(base, candidates, obs, canonical_ids=canonical_ids)
    out["version"] = "short-gap-maintenance"
    out["maintenance_association"] = dict(
        policy=POLICY,
        merges=[c for c in candidates if c["accepted"]],
        scope_recompute_required=True,
        regions_unchanged=True,
        observation_transfers=[],
        aliases=[],
        all_original_observations_retained=True,
        legacy_empty_entities_preserved=True,
        uncertainty_preserved=True,
    )
    out["canonical_infer_receipt"] = dict(
        raw_observations=len(observations),
        canonical_observations=len(canonical_ids),
        ignored_feature_votes=len(observations) - len(canonical_ids),
        scope_uses_full_raw_observations=True,
        association_policy_changed=False,
        alias_proof=ledger["canonical_alias_receipt"],
    )
    return (
        out,
        dict(
            canonical_infer=out["canonical_infer_receipt"],
            candidates=candidates,
            coexistence=overlaps,
            body_feature_status=status,
            mask_checks=mask_checks,
            face_embeddings=len(vf),
            policy=POLICY,
        ),
    )


def check_current_regions(evidence, ledger, region_loader):
    obs = {o["id"]: o for o in ledger["observations"]}
    selectors = {
        (x["observation"], x["face"]["face_id"]): x for x in evidence["selectors"]
    }
    checks = {}
    for p in evidence["pairs"]:
        if not p["whole_observation_alias_supported"] or p["mixed_body_conflicts"]:
            continue
        (q, a) = (p["query"], p["anchor"])
        selected = selectors[a, p["anchor_face"]["face_id"]]
        loaded = region_loader.load(obs[a])
        actual = None
        if loaded is not None:
            (m, b) = loaded
            full = np.zeros((ledger["height"], ledger["width"]), bool)
            (x, y, X, Y) = b
            full[y:Y, x:X] = m
            actual = hashlib.sha256(np.packbits(full, axis=-1).tobytes()).hexdigest()
        checks[q] = dict(
            anchor=a,
            expected_validated_mask_digest=selected["mask_digest"],
            current_mask_digest=actual,
            current_region=deepcopy(obs[a]["visible_region"]),
            matches=actual is not None and actual == selected["mask_digest"],
            reason=(
                "verified_same_source_pixels"
                if actual is not None and actual == selected["mask_digest"]
                else "canonical_anchor_region_missing_or_different_from_independently_validated_region"
            ),
        )
    return checks


def accept_pairs(evidence, ledger, source_checks):
    obs = {o["id"]: o for o in ledger["observations"]}
    faces = defaultdict(list)
    for f in ledger["faces"].values():
        if f["attachment_status"] == "attached":
            faces[str(f["body_observation_id"])].append(f)
    proposed = defaultdict(list)
    rejected = []
    for p in evidence["pairs"]:
        why = []
        (q, a) = (p["query"], p["anchor"])
        if (
            not p["whole_observation_alias_supported"]
            or not p["same_visible_instance_supported"]
        ):
            why.append("original_positive_gates_not_passed")
        if p["mixed_body_conflicts"]:
            why.append("independent_foreign_body_conflict")
        if q not in obs or a not in obs:
            why.append("missing_actual_observation")
        elif obs[q]["frame"] != obs[a]["frame"] or p["frame"] != obs[q]["frame"]:
            why.append("different_actual_frames")
        if faces[q]:
            why.append("query_has_independent_attached_face")
        if len(faces[a]) != 1:
            why.append("anchor_has_no_unique_independent_face")
        if q == a:
            why.append("self_alias")
        if p["whole_observation_alias_supported"] and (
            not source_checks.get(q, {}).get("matches", False)
        ):
            why.append("current_anchor_region_not_validated_source_pixels")
        if why:
            rejected.append(dict(pair=p, rejections=why))
            continue
        proposed[q].append(p)
    accepted = []
    for q, ps in proposed.items():
        if len(ps) != 1:
            rejected.extend(
                (dict(pair=p, rejections=["non_unique_anchor_proposal"]) for p in ps)
            )
            continue
        p = ps[0]
        if p["anchor"] in proposed:
            rejected.append(dict(pair=p, rejections=["alias_chain_or_cycle"]))
            continue
        accepted.append(p)
    return (accepted, rejected)


def consume(result, ledger, accepted):
    obs = {o["id"]: o for o in ledger["observations"]}
    amap = {p["query"]: p["anchor"] for p in accepted}
    assert len(amap) == len(accepted)
    assert not set(amap) & set(amap.values())
    owner = {
        **result["body_observation_to_entity"],
        **result.get("secondary_observation_to_entity", {}),
    }
    raw_to_canonical = {oid: amap.get(oid, oid) for oid in obs}
    canonical = [deepcopy(o) for o in ledger["observations"] if o["id"] not in amap]
    assert set(raw_to_canonical.values()) == {o["id"] for o in canonical}
    bycanonical = {o["id"]: o for o in canonical}
    for oid, o in bycanonical.items():
        o["feature_vote_group_id"] = oid
        o["primary_feature_vote_source"] = oid
        o["alias_views"] = []
    for q, a in amap.items():
        view = deepcopy(obs[q])
        view["feature_vote_enabled"] = False
        view["feature_vote_group_id"] = a
        view["role_in_canonical"] = "complementary_raw_detection_not_extra_person"
        bycanonical[a]["alias_views"].append(view)
    entities = []
    faceowned = defaultdict(list)
    redundant = []
    for fid, f in ledger["faces"].items():
        if f["entity"] is not None:
            faceowned[int(f["entity"])].append(fid)
    for e in result["entities"]:
        eid = int(e["id"])
        allids = list(map(str, e["observations"])) + list(
            map(str, e.get("secondary_observations", []))
        )
        kept = [x for x in allids if x not in amap]
        aliased = [x for x in allids if x in amap]
        frames = sorted({obs[x]["frame"] for x in kept})
        targets = sorted({owner[amap[x]] for x in aliased})
        empty = bool(allids) and (not kept)
        row = dict(
            id=eid,
            counted=bool(e["counted"]),
            canonical_observation_ids=kept,
            aliased_raw_observation_ids=aliased,
            frames=frames,
            raw_observation_ids=allids,
            requires_entity_resolution=empty,
            independent_face_ids=faceowned[eid],
        )
        entities.append(row)
        if empty and len(targets) == 1 and (targets[0] != eid) and (not faceowned[eid]):
            redundant.append(
                dict(
                    source_entity=eid,
                    target_entity=targets[0],
                    all_source_observation_ids=allids,
                    all_aliases={x: amap[x] for x in allids},
                    independent_face_ids=[],
                    entity_union_applied=False,
                )
            )
    coexist = []
    for i, a in enumerate(entities):
        for b in entities[i + 1 :]:
            ff = sorted(set(a["frames"]) & set(b["frames"]))
            if ff:
                coexist.append(dict(a=a["id"], b=b["id"], frames=ff))
    count_input = dict(
        kind="canonical_observations_retained_entity_hypotheses",
        N_all=len(entities),
        N_main=sum((e["counted"] for e in entities)),
        count=sum((e["counted"] for e in entities)),
        entity_ids=[e["id"] for e in entities],
        unresolved_empty_after_alias=[
            e["id"] for e in entities if e["requires_entity_resolution"]
        ],
        entity_unions_applied=0,
    )
    return dict(
        schema="canonical_person_observations_v1",
        raw_to_canonical=raw_to_canonical,
        observation_aliases=amap,
        canonical_observations=canonical,
        entities=entities,
        coexistence=coexist,
        count_input=count_input,
        wholly_redundant_entity_proposals=redundant,
        raw_count=len(obs),
        canonical_count=len(canonical),
        duplicate_observations=len(amap),
        independent_faces=deepcopy(ledger["faces"]),
        raw_owners_preserved=True,
    )


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def plan(result, ledger):
    canonical = set(ledger["canonical_observation_ids"])
    aliases = ledger["canonical_observation_map"]
    observations = {o["id"]: o for o in ledger["observations"]}
    owners = {
        **result["body_observation_to_entity"],
        **result.get("secondary_observation_to_entity", {}),
    }
    entities = {e["id"] for e in result["entities"]}
    candidates = []
    for entity in result["entities"]:
        eid = entity["id"]
        ids = list(
            map(str, entity["observations"] + entity.get("secondary_observations", []))
        )
        if not entity["counted"] or set(ids) & canonical:
            continue
        _require(
            ids, f"Counted entity has no observations; needs separate repair: {eid}"
        )
        _require(
            not any(
                (eid in es for es in result.get("face_node_to_entities", {}).values())
            ),
            f"Alias-only entity has independent face identity: {eid}",
        )
        for field in ("face_owner_overrides", "face_body_attachments"):
            _require(
                not any(
                    (f.get("entity") == eid for f in result.get(field, {}).values())
                ),
                f"Alias-only entity has independent face identity: {eid}",
            )
        _require(
            not any((f.get("entity") == eid for f in ledger["faces"].values())),
            f"Alias-only entity has attached face evidence: {eid}",
        )
        proofs = []
        for query in ids:
            anchor = aliases.get(query)
            _require(
                anchor is not None and anchor != query,
                f"Missing or self canonical anchor: {query}",
            )
            _require(
                anchor in canonical
                and anchor in observations
                and (query in observations),
                f"Missing canonical anchor or raw observation: {query}",
            )
            _require(
                aliases.get(anchor) == anchor,
                f"Inconsistent canonical anchor: {anchor}",
            )
            _require(
                "frame" in observations[query]
                and "frame" in observations[anchor]
                and (observations[query]["frame"] == observations[anchor]["frame"]),
                f"Canonical anchor is not same-frame: {query}",
            )
            target = owners.get(anchor)
            _require(
                target in entities and target != eid,
                f"Missing or self canonical owner: {query}",
            )
            alias = result.get("observation_aliases", {}).get(query)
            _require(
                isinstance(alias, dict), f"Missing observation alias proof: {query}"
            )
            _require(
                str(alias.get("anchor")) == anchor and str(alias.get("query")) == query,
                f"Inconsistent observation alias proof: {query}",
            )
            if "frame" in alias:
                _require(
                    alias["frame"] == observations[query]["frame"],
                    f"Inconsistent observation alias frame: {query}",
                )
            ref = alias.get("independent_proof")
            _require(
                isinstance(ref, dict) and ref.get("path") and ref.get("sha256"),
                f"Missing independent alias proof: {query}",
            )
            try:
                digest = sha(ref["path"])
            except (OSError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Cannot read independent alias proof: {query}"
                ) from exc
            _require(
                digest == ref["sha256"],
                f"Independent alias proof hash mismatch: {query}",
            )
            _require(
                isinstance(ref.get("canonical_map"), dict)
                and ref["canonical_map"].get(query) == anchor
                and isinstance(ref.get("query_observations"), list)
                and (query in ref["query_observations"]),
                f"Inconsistent independent alias proof: {query}",
            )
            proofs.append(
                dict(
                    query=query,
                    anchor=anchor,
                    target=target,
                    frame=observations[query]["frame"],
                    proof=dict(path=ref["path"], sha256=ref["sha256"]),
                )
            )
        targets = {p["target"] for p in proofs}
        candidates.append(
            dict(
                a=eid,
                b=next(iter(targets)) if len(targets) == 1 else None,
                accepted=True,
                reason="All observations already independently alias one canonical physical entity",
                evidence=proofs,
            )
        )
    return candidates


def _membership(result):
    return Counter(
        (
            str(i)
            for e in result["entities"]
            for i in e["observations"] + e.get("secondary_observations", [])
        )
    )


def reassign_alias_members(base, candidates, ledger):
    out = deepcopy(base)
    entities = {e["id"]: e for e in out["entities"]}
    drop = {c["a"] for c in candidates}
    lineage = {}
    for candidate in candidates:
        old = entities[candidate["a"]]
        destinations = {ev["target"] for ev in candidate["evidence"]}
        _require(
            not destinations & drop, "Canonical owner is itself an alias-only entity"
        )
        lineage[str(candidate["a"])] = sorted(destinations)
        for evidence in candidate["evidence"]:
            query = evidence["query"]
            target = entities[evidence["target"]]
            for field, mapping in (
                ("observations", "body_observation_to_entity"),
                ("secondary_observations", "secondary_observation_to_entity"),
            ):
                for oid in old.get(field, []):
                    if str(oid) == query:
                        target.setdefault(field, []).append(oid)
                        out[mapping][query] = target["id"]
            target.setdefault("canonical_alias_reassigned_from", []).append(
                dict(source_entity=candidate["a"], observation=query)
            )
    out["entities"] = [e for e in out["entities"] if e["id"] not in drop]
    out["canonical_repair_prior_maps"] = {
        key: deepcopy(out.get(key, {})) for key in ("entity_map", "maintenance_lineage")
    }
    for field in ("entity_map", "maintenance_lineage"):
        out[field] = {k: v for (k, v) in out.get(field, {}).items() if v not in drop}
    out["canonical_repair_split_lineage"] = lineage
    out["scope"] = [s for s in out.get("scope", []) if s["entity"] not in drop]
    out["N_all"] = len(out["entities"])
    out["N_main"] = out["count"] = sum((e["counted"] for e in out["entities"]))
    assert _membership(out) == _membership(base)
    before = {
        **base["body_observation_to_entity"],
        **base.get("secondary_observation_to_entity", {}),
    }
    after = {
        **out["body_observation_to_entity"],
        **out.get("secondary_observation_to_entity", {}),
    }
    assert all(
        (before.get(i) == after.get(i) for i in ledger["canonical_observation_ids"])
    )
    assert out.get("face_node_to_entities") == base.get("face_node_to_entities")
    return out


def repair(base, ledger, rescope, materialize, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    (result_path, ledger_path) = (out / "input_result.json", out / "input_ledger.json")
    canonical_repair_save(result_path, base)
    canonical_repair_save(ledger_path, ledger)
    candidates = plan(base, ledger)
    if not candidates:
        canonical_repair_save(out / "result.json", base)
        canonical_repair_save(out / "ledger.json", ledger)
        canonical_repair_save(
            out / "REPAIR.json",
            dict(changed=False, reason="No counted alias-only entity"),
        )
        return (base, ledger)
    observations = {o["id"]: o for o in ledger["observations"]}
    candidate = (
        reassign_alias_members(base, candidates, ledger)
        if any((c["b"] is None for c in candidates))
        else materialize_union(
            base,
            candidates,
            observations,
            canonical_ids=set(ledger["canonical_observation_ids"]),
        )
    )
    final = rescope(candidate)
    _require(isinstance(final, dict), "rescope must return the scoped result")
    final["version"] = base["version"]
    final["formal_replaced"] = False
    final["canonical_export_repair"] = dict(
        version="alias-only-observation-materialization",
        base_path=str(result_path),
        base_sha256=sha(result_path),
        ledger_path=str(ledger_path),
        ledger_sha256=sha(ledger_path),
        folds=candidates,
        scope=deepcopy(final.get("scope", [])),
        no_new_alias_decisions=True,
        raw_observations_preserved=True,
        labels_used=False,
        target_used=False,
        reference_used=False,
    )
    fresh = materialize(final)
    _require(
        isinstance(fresh, dict), "materialize must return a fresh ledger, not a tuple"
    )
    for key in (
        "canonical_observation_ids",
        "canonical_observation_map",
        "canonical_alias_receipt",
    ):
        fresh[key] = deepcopy(ledger[key])
    assert not plan(final, fresh), "Counted alias-only entities remain after repair"
    assert Counter((o["id"] for o in fresh["observations"])) == Counter(
        (o["id"] for o in ledger["observations"])
    )
    for observation in fresh["observations"]:
        for key in (
            "frame",
            "box",
            "pose",
            "raw_box",
            "raw_pose",
            "visible_region",
            "effective_feature",
        ):
            assert observation.get(key) == observations[observation["id"]].get(key), (
                observation["id"],
                key,
            )
    assert _membership(final) == _membership(base)
    assert fresh.get("raw_candidates") == ledger.get("raw_candidates")
    assert final["N_all"] == base["N_all"] - len(candidates)
    assert not fresh["feature_receipt"]["states"].get("needs_refresh", 0)
    canonical_repair_save(out / "result.json", final)
    canonical_repair_save(out / "ledger.json", fresh)
    canonical_repair_save(
        out / "REPAIR.json",
        dict(
            changed=True,
            before=base["count"],
            after=final["count"],
            folds=candidates,
            all_raw_observations_retained=True,
        ),
    )
    return (final, fresh)


from evaluation.detection.observations import Regions
from evaluation.detection.observations import body_features
from evaluation.detection.observations import geometry
from evaluation.detection.observations import validate_override
from evaluation.detection.observations import read
from evaluation.detection.observations import save
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation import save as canonical_repair_save
