from pathlib import Path
import copy
import itertools
import numpy as np
import time

from evaluation.ops import box_area as area

from evaluation.ops import intersection_area as inter


def iou(a, b):
    return inter(a, b) / max(1, area(a) + area(b) - inter(a, b))


def face_evidence(o, e):
    ev = {p["person_id"]: [] for p in o["persons"]}
    for r in e.get("frames", []):
        for p in r["people"]:
            box = p["box"]
            faces = []
            for i, fa in enumerate(r["faces"]):
                (H, W) = r["shape"]
                visible = inter(fa["box"], [0, 0, W, H]) / max(1, area(fa["box"]))
                if visible < 0.8:
                    continue
                support = p.get("mask_face_support", [])
                covered = (
                    support[i] >= 0.6
                    if support
                    else inter(box, fa["box"]) / max(1, area(fa["box"])) >= 0.85
                )
                if covered and (fa["box"][1] + fa["box"][3]) / 2 < box[1] + 0.65 * (
                    box[3] - box[1]
                ):
                    faces.append(fa)
            if len(faces) == 1:
                ev[p["pid"]].append(dict(frame=r["frame"], **faces[0]))
    return ev


def similarity(a, b):
    if not a or not b:
        return None
    a = [a[i] for i in np.linspace(0, len(a) - 1, min(12, len(a))).astype(int)]
    b = [b[i] for i in np.linspace(0, len(b) - 1, min(12, len(b))).astype(int)]
    aa = np.array([x["vector"] for x in a])
    bb = np.array([x["vector"] for x in b])
    ss = np.einsum("ik,jk->ij", aa, bb)
    return float(min(np.median(ss.max(0)), np.median(ss.max(1))))


def apply_candidates(o, ev, surface=None, body=None, anatomy=None, mixed=None):
    o = copy.deepcopy(o)
    actions = []
    ps = {p["person_id"]: p for p in o["persons"]}
    fe = face_evidence(o, ev)
    index = o.get("candidate_region_index", {})
    for pid, p in list(ps.items()):
        if p.get("role", "main") != "main":
            continue
        fs = sorted(map(int, p["frames"]))
        for left, right in zip(fs, fs[1:]):
            if right - left < 10:
                continue
            a = sorted(
                [x for x in fe[pid] if x["frame"] <= left], key=lambda x: x["frame"]
            )[-6:]
            b = sorted(
                [x for x in fe[pid] if x["frame"] >= right], key=lambda x: x["frame"]
            )[:6]
            if min(len(a), len(b)) < 3:
                continue

            def intra(v):
                aa = np.array([x["vector"] for x in v])
                ss = np.einsum("ik,jk->ij", aa, aa)
                return float(np.median(ss[np.triu_indices(len(v), 1)]))

            cross = similarity(a, b)
            if intra(a) < 0.55 or intra(b) < 0.55 or cross is None or (cross >= 0.3):
                continue
            ba = [
                x
                for x in (body or {}).get("rows", [])
                if x["pid"] == pid and x["frame"] <= left
            ][-6:]
            bb = [
                x
                for x in (body or {}).get("rows", [])
                if x["pid"] == pid and x["frame"] >= right
            ][:6]
            clothing = similarity(ba, bb)
            if (
                clothing is not None
                and clothing >= 0.6
                and (iou(p["frames"][str(left)], p["frames"][str(right)]) >= 0.1)
            ):
                continue
            q = copy.deepcopy(p)
            newid = max(ps) + 1
            q["person_id"] = newid
            after = {f for f in p["frames"] if int(f) >= right}
            for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
                if isinstance(p.get(field), dict):
                    q[field] = {f: p[field].pop(f) for f in after if f in p[field]}
            for f in after:
                if f"{pid}/{f}" in index:
                    index[f"{newid}/{f}"] = index.pop(f"{pid}/{f}")
            ps[newid] = q
            fe[newid] = [x for x in fe[pid] if x["frame"] >= right]
            fe[pid] = [x for x in fe[pid] if x["frame"] < right]
            if body:
                body = copy.deepcopy(body)
                for x in body.get("rows", []):
                    if x["pid"] == pid and x["frame"] >= right:
                        x["pid"] = newid
            actions.append(
                dict(
                    type="disappearance_identity_split",
                    person=pid,
                    new_person=newid,
                    boundary=right,
                    gap=right - left,
                    within_before=intra(a),
                    within_after=intra(b),
                    cross_similarity=cross,
                )
            )
            break
    for pid, p in ps.items():
        evidence = [r for r in (surface or {}).get("evidence", []) if r["pid"] == pid]
        hits = [
            r
            for r in evidence
            if r["coverage"]["drawing of a person"] >= 0.4
            and r["coverage"]["sheet of paper"] >= 0.8
        ]
        if p.get("role", "main") == "main" and len(hits) >= 2:
            p["role"] = "nonphysical_surface_candidate"
            actions.append(dict(type="drawing_on_paper", person=pid, evidence=hits))
    heights = {
        pid: float(np.quantile([b[3] - b[1] for b in p["frames"].values()], 0.9))
        for (pid, p) in ps.items()
    }
    top = float(
        np.median(
            sorted(
                [
                    heights[pid]
                    for (pid, p) in ps.items()
                    if p.get("role", "main") == "main"
                ]
            )[-3:]
        )
    )
    for pid, p in ps.items():
        if (
            p.get("role", "main") == "main"
            and (
                p.get("new_track_evidence")
                or (
                    not fe[pid]
                    and len(p["frames"]) <= 0.1 * o["frame_count"]
                    and all(
                        (
                            b[0] > 3
                            and b[1] > 3
                            and (b[2] < ev["frames"][0]["shape"][1] - 3)
                            and (b[3] < ev["frames"][0]["shape"][0] - 3)
                            for b in p["frames"].values()
                        )
                    )
                )
            )
            and (heights[pid] < 0.35 * top)
            and (len(p["frames"]) < 0.5 * o["frame_count"])
        ):
            p["role"] = "background"
            actions.append(
                dict(
                    type="short_small_recovered_candidate",
                    person=pid,
                    relative_height=heights[pid] / max(1, top),
                    duration_fraction=len(p["frames"]) / o["frame_count"],
                )
            )
    for pid, p in ps.items():
        aa = [r for r in (anatomy or {}).get("evidence", []) if r["pid"] == pid]
        if not aa:
            continue
        votes = []
        headvotes = []
        for r in aa:
            heads = [
                v
                for v in r["parts"]["head"]
                if v["inside_fraction"] >= 0.8 and v["box_coverage"] >= 0.08
            ]
            hands = [
                v
                for v in r["parts"]["hand"]
                if v["inside_fraction"] >= 0.8 and v["box_coverage"] >= 0.08
            ]
            votes.append(bool(hands and (not heads)))
            headvotes.append(bool(heads))
        if (
            p.get("role", "main") == "main"
            and p.get("new_track_evidence")
            and (len(votes) >= 2)
            and (sum(votes) >= 2)
        ):
            p["role"] = "unattributed_limb"
            actions.append(
                dict(type="detached_hand_observation", person=pid, evidence=aa)
            )
        (H, W) = ev["frames"][0]["shape"] if ev.get("frames") else (1, 1)
        complete_heads = [
            any(
                (
                    v["inside_fraction"] >= 0.8
                    and v["box"][1] > 2
                    and (v["box"][3] < H - 2)
                    for v in r["parts"]["head"]
                )
            )
            for r in aa
        ]
        edge = np.mean(
            [
                b[0] < 3 or b[1] < 3 or b[2] > W - 3 or (b[3] > H - 3)
                for b in p["frames"].values()
            ]
        )
        cropped_head_support = sum(
            (
                any(
                    (
                        h["inside_fraction"] >= 0.8
                        and h["box_coverage"] >= 0.015
                        and (h["box"][1] <= 2)
                        for h in r["parts"]["head"]
                    )
                )
                and any(
                    (
                        v["inside_fraction"] >= 0.8 and v["box_coverage"] >= 0.4
                        for v in r["parts"]["person"]
                    )
                )
                for r in aa
            )
        )
        independent_body_votes = []
        for rr in aa:
            supports = []
            for v in rr["parts"]["person"]:
                if v["inside_fraction"] < 0.9 or v["box_coverage"] < 0.2:
                    continue
                others = [
                    q["frames"][str(rr["frame"])]
                    for (qid, q) in ps.items()
                    if qid != pid
                    and q.get("role", "main") == "main"
                    and (str(rr["frame"]) in q["frames"])
                ]
                if (
                    max(
                        [inter(v["box"], b) / max(1, area(v["box"])) for b in others]
                        + [0]
                    )
                    < 0.6
                ):
                    supports.append(v)
            hands = [
                h
                for h in rr["parts"]["hand"]
                if h["inside_fraction"] >= 0.8 and h["box_coverage"] >= 0.01
            ]
            independent_body_votes.append(bool(supports and hands))
        partial_head_votes = sum(
            (
                any(
                    (
                        h["inside_fraction"] >= 0.4 and h["box_coverage"] >= 0.015
                        for h in rr["parts"]["head"]
                    )
                )
                for rr in aa
            )
        )
        occupancy = len(p["frames"]) / max(
            1, max(map(int, p["frames"])) - min(map(int, p["frames"])) + 1
        )
        independent_body = (
            sum(independent_body_votes) >= 3
            and occupancy >= 0.8
            and (len(p["frames"]) >= 5 or partial_head_votes >= 2)
        )
        sparse = (
            len(p["frames"]) <= 4
            and max(map(int, p["frames"])) - min(map(int, p["frames"]))
            > 0.25 * o["frame_count"]
        )
        if (
            p.get("role", "main") == "main"
            and (not fe[pid])
            and (len(aa) >= 3)
            and (not any(complete_heads))
            and (sum(headvotes) < 2)
            and (
                not (
                    cropped_head_support >= 2
                    and len(p["frames"]) >= 0.8 * o["frame_count"]
                )
            )
            and (not independent_body)
            and (edge > 0.9 or sparse)
        ):
            p["role"] = "partial_unattributed"
            actions.append(
                dict(
                    type="edge_torso_without_independent_head", person=pid, evidence=aa
                )
            )
        if (
            p.get("role") == "partial_unattributed"
            and len(p["frames"]) >= 8
            and (len(headvotes) >= 3)
            and all(headvotes)
            and (
                max(
                    [
                        similarity(fe[pid], fe[qid]) or -1
                        for (qid, q) in ps.items()
                        if qid != pid and q.get("role", "main") == "main"
                    ]
                    + [-1]
                )
                < 0.45
            )
        ):
            p["role"] = "main"
            actions.append(
                dict(type="restore_head_supported_edge_person", person=pid, evidence=aa)
            )
    for pid, p in ps.items():
        if (
            p.get("role") == "partial_unattributed"
            and len(p["frames"]) >= 8
            and (len(fe[pid]) >= 3)
            and (
                max(
                    [
                        similarity(fe[pid], fe[qid]) or -1
                        for (qid, q) in ps.items()
                        if qid != pid and q.get("role", "main") == "main"
                    ]
                    + [-1]
                )
                < 0.45
            )
        ):
            p["role"] = "main"
            actions.append(
                dict(
                    type="restore_face_supported_edge_person",
                    person=pid,
                    frames=[x["frame"] for x in fe[pid]],
                )
            )
    for pid, p in list(ps.items()):
        if p.get("role", "main") != "main" or len(p["frames"]) > 4 or fe[pid]:
            continue
        pf = sorted(map(int, p["frames"]))
        for qid, q in list(ps.items()):
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or len(q["frames"]) <= len(p["frames"])
                or set(q["frames"]) & set(p["frames"])
            ):
                continue
            qf = sorted(map(int, q["frames"]))
            if not min(pf) < min(qf) < max(pf):
                continue
            match = [
                max(
                    [
                        iou(p["frames"][str(f)], q["frames"][str(g)])
                        for g in qf
                        if abs(g - f) <= 2
                    ]
                    + [0]
                )
                for f in pf
            ]
            if min(match) < 0.92:
                continue
            o.setdefault("archived_persons", []).append(copy.deepcopy(p))
            for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
                if isinstance(p.get(field), dict):
                    q.setdefault(field, {}).update(p[field])
            for f in p["frames"]:
                if f"{pid}/{f}" in index:
                    index[f"{qid}/{f}"] = index.pop(f"{pid}/{f}")
            del ps[pid]
            actions.append(
                dict(
                    type="interleaved_geometry_fragment",
                    source=pid,
                    target=qid,
                    overlaps=match,
                )
            )
            break
    duplicate_candidates = []
    be = {
        pid: [r for r in (body or {}).get("rows", []) if r["pid"] == pid] for pid in ps
    }
    for a, b in itertools.combinations(list(ps.values()), 2):
        (aid, bid) = (a["person_id"], b["person_id"])
        if a.get("role", "main") != "main" or b.get("role", "main") != "main":
            continue
        common = set(a["frames"]) & set(b["frames"])
        fa = {r["frame"]: r for r in fe[aid]}
        fb = {r["frame"]: r for r in fe[bid]}
        shared = []
        distinct = []
        for f in fa.keys() & fb.keys():
            same = (
                inter(fa[f]["box"], fb[f]["box"])
                / max(1, min(area(fa[f]["box"]), area(fb[f]["box"])))
                > 0.8
            )
            (shared if same else distinct).append(f)
        sf = similarity(fe[aid], fe[bid])
        sb = similarity(be[aid], be[bid])
        reason = None
        if len(shared) >= 3 and (not distinct):
            reason = dict(type="shared_native_face_duplicate", shared_frames=shared)
        elif (
            not common
            and min(len(fe[aid]), len(fe[bid])) >= 2
            and (sf is not None)
            and (sf >= 0.8)
            and (sb is not None)
            and (sb >= 0.55)
        ):
            reason = dict(
                type="fragment_identity_bridge", face_similarity=sf, body_similarity=sb
            )
        elif common:
            (small, large) = (a, b) if len(a["frames"]) < len(b["frames"]) else (b, a)
            cover = [
                inter(small["frames"][f], large["frames"][f])
                / max(1, area(small["frames"][f]))
                for f in common
            ]
            if (
                small.get("new_track_evidence")
                and (not fe[small["person_id"]])
                and (len(common) >= 3)
                and (len(common) >= 0.5 * len(small["frames"]))
                and (np.median(cover) >= 0.85)
            ):
                reason = dict(
                    type="head_body_containment_alias",
                    frames=len(common),
                    containment=float(np.median(cover)),
                )
        if reason:
            (target, source) = (
                (aid, bid) if len(a["frames"]) >= len(b["frames"]) else (bid, aid)
            )
            duplicate_candidates.append((target, source, reason))
    for aid, bid, proof in duplicate_candidates:
        if aid not in ps or bid not in ps:
            continue
        (a, b) = (ps[aid], ps[bid])
        o.setdefault("archived_persons", []).append(copy.deepcopy(b))
        for f, box in b["frames"].items():
            if f not in a["frames"]:
                a["frames"][f] = box
                for field in ["frame_sources", "observation_ids", "region_keys"]:
                    if f in b.get(field, {}):
                        a.setdefault(field, {})[f] = b[field][f]
                if f"{bid}/{f}" in index:
                    index[f"{aid}/{f}"] = index[f"{bid}/{f}"]
            index.pop(f"{bid}/{f}", None)
        del ps[bid]
        actions.append(dict(source=bid, target=aid, **proof))
    candidates = []
    for a, b in itertools.combinations(list(ps.values()), 2):
        if a.get("role", "main") != "main" or b.get("role", "main") != "main":
            continue
        af = sorted(map(int, a["frames"]))
        bf = sorted(map(int, b["frames"]))
        if set(af) & set(bf):
            continue
        if min(af) > min(bf):
            (a, b) = (b, a)
            (af, bf) = (bf, af)
        gap = min(bf) - max(af)
        over = iou(a["frames"][str(max(af))], b["frames"][str(min(bf))])
        sim = similarity(fe[a["person_id"]], fe[b["person_id"]])
        if (
            a.get("source_person_id") is not None
            and a.get("source_person_id") == b.get("source_person_id")
            and (a.get("source_interval") == b.get("source_interval"))
            and (0 < gap <= 4)
            and (over >= 0.6)
            and (len(fe[a["person_id"]]) >= 3)
            and (len(fe[b["person_id"]]) >= 3)
            and (sim is not None)
            and (sim >= 0.6)
        ):
            candidates.append(
                (
                    a["person_id"],
                    b["person_id"],
                    dict(gap=gap, iou=over, face_similarity=sim),
                )
            )
    for aid, bid, proof in candidates:
        if aid not in ps or bid not in ps:
            continue
        (a, b) = (ps[aid], ps[bid])
        if set(a["frames"]) & set(b["frames"]):
            continue
        o.setdefault("archived_persons", []).append(copy.deepcopy(b))
        for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
            if isinstance(b.get(field), dict):
                a.setdefault(field, {}).update(b[field])
        for f in b["frames"]:
            old = f"{bid}/{f}"
            new = f"{aid}/{f}"
            if old in index:
                index[new] = index.pop(old)
        del ps[bid]
        actions.append(
            dict(type="continuous_identity_merge", source=bid, target=aid, proof=proof)
        )
    for a in (mixed or {}).get("actions", []):
        pid = a["person"]
        if pid not in ps or ps[pid].get("role", "main") != "main":
            continue
        o.setdefault("archived_persons", []).append(copy.deepcopy(ps[pid]))
        del ps[pid]
        for k in list(index):
            if k.startswith(str(pid) + "/"):
                del index[k]
        attached = []
        for r in (mixed or {}).get("regions", []):
            if r["source_person"] != pid or r["person"] not in ps:
                continue
            owner = r["person"]
            f = str(r["frame"])
            q = ps[owner]
            if f in q["frames"]:
                continue
            q["frames"][f] = r["box"]
            q.setdefault("frame_sources", {})[f] = [
                dict(
                    fresh_mask=mixed["bundle"],
                    index=r["row"],
                    reason="native_component_face_ownership",
                )
            ]
            index[f"{owner}/{f}"] = dict(row=r["row"], extra_bundle=mixed["bundle"])
            attached.append(r)
        actions.append(
            dict(
                type="mixed_known_person_decomposition",
                source=pid,
                proof=a["evidence"],
                attached=attached,
            )
        )
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["algorithm_version"] = "groupref-eval"
    o["candidate_revision"] = "canonical"
    o["candidate_actions"] = actions
    o["candidate_only_not_formal_metrics"] = True
    return o


def filter_small_regions(o, dense, areas):
    o = copy.deepcopy(o)
    ps = o["persons"]
    rows = {r["pid"]: r["stats"] for r in areas.get("rows", []) if r["stats"]}
    mass = {
        pid: float(np.median([v["pixels"] for v in ss])) for (pid, ss) in rows.items()
    }
    top = float(
        np.median(
            sorted(
                [
                    mass[p["person_id"]]
                    for p in ps
                    if p.get("role", "main") == "main" and p["person_id"] in mass
                ]
            )[-3:]
        )
    )
    (H, W) = dense["frames"][0]["shape"]
    actions = []
    for p in ps:
        pid = p["person_id"]
        if p.get("role", "main") != "main" or pid not in mass or mass[pid] >= 0.2 * top:
            continue
        edge = np.mean(
            [
                b[0] <= 3 or b[1] <= 3 or b[2] >= W - 3 or (b[3] >= H - 3)
                for b in p["frames"].values()
            ]
        )
        if edge >= 0.5:
            continue
        faces = []
        for r in dense["frames"]:
            b = p["frames"].get(str(r["frame"]))
            if b:
                for fa in r["faces"]:
                    v = fa["box"]
                    vis = inter(v, [0, 0, W, H]) / max(1, area(v))
                    cy = (max(v[1], 0) + min(H, v[3])) / 2
                    if (
                        vis >= 0.4
                        and inter(v, b) / max(1, inter(v, [0, 0, W, H])) >= 0.8
                        and (cy < b[1] + 0.65 * (b[3] - b[1]))
                    ):
                        faces.append(r["frame"])
        if len(set(faces)) >= 1:
            continue
        p["role"] = "background_low_visual_support"
        actions.append(
            dict(
                type="mask_area_background_evidence",
                person=pid,
                relative_pixels=mass[pid] / max(1, top),
                area_frames=rows[pid],
                face_frames=faces,
                edge_fraction=float(edge),
            )
        )
    o.setdefault("base_actions", []).extend(actions)
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps))
    return o


def clean_fragments(o, dense):
    o = copy.deepcopy(o)
    ps = o["persons"]
    acts = []
    index = o.get("candidate_region_index", {})
    for p in ps:
        fs = sorted(map(int, p["frames"]))
        groups = []
        for f in fs:
            if not groups or f - groups[-1][-1] > 8:
                groups.append([])
            groups[-1].append(f)
        for g in groups:
            if len(g) > 2 or len(fs) < 10:
                continue
            f = g[0]
            r = next((r for r in dense["frames"] if r["frame"] == f), None)
            if not r or len(r["faces"]) != 1:
                continue
            (H, W) = r["shape"]
            face = r["faces"][0]["box"]
            face = [max(0, face[0]), max(0, face[1]), min(W, face[2]), min(H, face[3])]
            b = p["frames"][str(f)]
            if inter(face, b) / max(1, area(face)) < 0.4:
                continue
            qs = []
            for q in ps:
                if (
                    q is p
                    or len(q["frames"]) < 10
                    or (
                        not all(
                            (
                                str(t) in q["frames"]
                                for t in range(max(0, f - 3), g[-1] + 4)
                            )
                        )
                    )
                ):
                    continue
                qb = q["frames"][str(f)]
                if (
                    inter(face, qb) / max(1, area(face)) >= 0.4
                    and inter(b, qb) / max(1, min(area(b), area(qb))) >= 0.4
                ):
                    qs.append(q)
            if len(qs) != 1:
                continue
            q = qs[0]
            arch = dict(
                person_id=p["person_id"],
                frames={str(t): p["frames"][str(t)] for t in g},
            )
            o.setdefault("base_archive", []).append(arch)
            for t in g:
                key = str(t)
                src = str(p["person_id"]) + "/" + key
                dst = str(q["person_id"]) + "/" + key
                if src in index and inter(face, p["frames"][key]) > inter(
                    face, q["frames"][key]
                ):
                    q["frames"][key] = p["frames"][key]
                    index[dst] = copy.deepcopy(index[src])
                    q.setdefault("frame_sources", {})[key] = copy.deepcopy(
                        p.get("frame_sources", {}).get(key, [])
                    )
                for fld in [
                    "frames",
                    "frame_sources",
                    "observation_ids",
                    "region_keys",
                ]:
                    if isinstance(p.get(fld), dict):
                        p[fld].pop(key, None)
                index.pop(src, None)
            acts.append(
                dict(
                    type="isolated_duplicate_fragment",
                    source=p["person_id"],
                    target=q["person_id"],
                    frames=g,
                    face=face,
                )
            )
    o.setdefault("base_actions", []).extend(acts)
    return o


def merge_head_aliases(o, an, native):
    o = copy.deepcopy(o)
    ps = {p["person_id"]: p for p in o["persons"]}
    actions = []
    hs = {}
    for r in native.get("frames", []):
        for p in r.get("people", []):
            if p.get("hist"):
                hs.setdefault(p["pid"], []).append(p["hist"])
    hist = {p: np.mean(v, 0) for (p, v) in hs.items()}
    for pid, p in list(ps.items()):
        if p.get("role", "main") != "main" or len(p["frames"]) > 2 or pid not in hist:
            continue
        heads = [
            (r["frame"], h["box"])
            for r in an.get("evidence", [])
            if r["pid"] == pid
            for h in r["parts"].get("head", [])
            if h["inside_fraction"] >= 0.8
        ]
        if not heads:
            continue
        candidates = []
        for qid, q in ps.items():
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or len(q["frames"]) < 6
                or (qid not in hist)
                or (not set(p["frames"]).issubset(q["frames"]))
            ):
                continue
            if not all(
                (
                    inter(q["frames"][str(f)], h) / max(1, area(h)) >= 0.8
                    for (f, h) in heads
                )
            ):
                continue
            (x, y) = (hist[pid], hist[qid])
            score = float(x @ y / max(1e-09, np.linalg.norm(x) * np.linalg.norm(y)))
            candidates.append((score, qid))
        candidates.sort(reverse=True)
        if (
            not candidates
            or candidates[0][0] < 0.8
            or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.15)
        ):
            continue
        (score, qid) = candidates[0]
        o.setdefault("base_archive", []).append(p)
        del ps[pid]
        actions.append(
            dict(
                type="shared_head_duplicate_observation",
                source=pid,
                target=qid,
                heads=heads,
                color=score,
                alternatives=candidates,
            )
        )
    o["persons"] = list(ps.values())
    o.setdefault("base_actions", []).extend(actions)
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    return o


def merge_cropped_faces(o, dense, body):
    o = copy.deepcopy(o)
    ps = {p["person_id"]: p for p in o["persons"]}
    fe = {pid: [] for pid in ps}
    actions = []
    for r in dense.get("frames", []):
        (H, W) = r["shape"]
        f = str(r["frame"])
        for pid, p in ps.items():
            box = p["frames"].get(f)
            if not box:
                continue
            faces = []
            for fa in r["faces"]:
                b = fa["box"]
                v = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
                vis = area(v) / max(1, area(b))
                cy = (v[1] + v[3]) / 2
                if (
                    vis >= 0.4
                    and inter(v, box) / max(1, area(v)) >= 0.8
                    and (cy < box[1] + 0.65 * (box[3] - box[1]))
                ):
                    faces.append(dict(frame=r["frame"], visible=vis, **fa))
            if len(faces) == 1:
                fe[pid].append(faces[0])
    pairs = []
    for pid, p in ps.items():
        if (
            p.get("role", "main") != "main"
            or len(fe[pid]) < 6
            or np.median([x["visible"] for x in fe[pid]]) >= 0.8
        ):
            continue
        candidates = []
        for qid, q in ps.items():
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or set(p["frames"]) & set(q["frames"])
                or (len(fe[qid]) < 6)
            ):
                continue
            sf = similarity(fe[pid], fe[qid])
            sb = similarity(
                [x for x in body.get("rows", []) if x["pid"] == pid],
                [x for x in body.get("rows", []) if x["pid"] == qid],
            )
            candidates.append((sf or -1, qid, sb))
        candidates.sort(reverse=True)
        if not candidates:
            continue
        (sf, qid, sb) = candidates[0]
        margin = sf - (candidates[1][0] if len(candidates) > 1 else 0)
        if sf >= 0.35 and margin >= 0.15 and (sb is not None) and (sb >= 0.3):
            pairs.append((pid, qid, dict(face=sf, body=sb, margin=margin)))
    index = o.get("candidate_region_index", {})
    for pid, qid, proof in pairs:
        if pid not in ps or qid not in ps:
            continue
        (p, q) = (ps[pid], ps[qid])
        if set(p["frames"]) & set(q["frames"]):
            continue
        o.setdefault("base_archive", []).append(copy.deepcopy(p))
        for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
            if isinstance(p.get(field), dict):
                q.setdefault(field, {}).update(p[field])
        for f in p["frames"]:
            if str(pid) + "/" + f in index:
                index[str(qid) + "/" + f] = index.pop(str(pid) + "/" + f)
        del ps[pid]
        actions.append(
            dict(type="cropped_face_body_bridge", source=pid, target=qid, proof=proof)
        )
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["base_actions"] = actions
    return o


def merge_color_supported_faces(o, dense, body, native=None, areas=None):
    o = copy.deepcopy(o)
    ps = {p["person_id"]: p for p in o["persons"]}
    fe = {pid: [] for pid in ps}
    actions = []
    for r in dense.get("frames", []):
        (H, W) = r["shape"]
        f = str(r["frame"])
        for pid, p in ps.items():
            box = p["frames"].get(f)
            if not box:
                continue
            faces = []
            for fa in r["faces"]:
                b = fa["box"]
                v = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
                vis = area(v) / max(1, area(b))
                cy = (v[1] + v[3]) / 2
                if (
                    vis >= 0.4
                    and inter(v, box) / max(1, area(v)) >= 0.8
                    and (cy < box[1] + 0.65 * (box[3] - box[1]))
                ):
                    faces.append(dict(frame=r["frame"], visible=vis, **fa))
            if len(faces) == 1:
                fe[pid].append(faces[0])
    pairs = []
    for pid, p in ps.items():
        if (
            p.get("role", "main") != "main"
            or len(fe[pid]) < 6
            or np.median([x["visible"] for x in fe[pid]]) >= 0.8
        ):
            continue
        candidates = []
        for qid, q in ps.items():
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or set(p["frames"]) & set(q["frames"])
                or (len(fe[qid]) < 6)
            ):
                continue
            sf = similarity(fe[pid], fe[qid])
            sb = similarity(
                [x for x in body.get("rows", []) if x["pid"] == pid],
                [x for x in body.get("rows", []) if x["pid"] == qid],
            )
            candidates.append((sf or -1, qid, sb))
        candidates.sort(reverse=True)
        if not candidates:
            continue
        (sf, qid, sb) = candidates[0]
        margin = sf - (candidates[1][0] if len(candidates) > 1 else 0)
        if sf >= 0.35 and margin >= 0.15 and (sb is not None) and (sb >= 0.3):
            pairs.append((pid, qid, dict(face=sf, body=sb, margin=margin)))
    hist = {}
    for r in (native or {}).get("frames", []):
        for p in r.get("people", []):
            if p.get("hist"):
                hist.setdefault(p["pid"], []).append(p["hist"])
    color = {pid: np.mean(v, 0) for (pid, v) in hist.items()}
    edges = []
    for pid, p in ps.items():
        if p.get("role", "main") != "main" or len(fe[pid]) < 6 or pid not in color:
            continue
        candidates = []
        for qid, q in ps.items():
            if (
                pid == qid
                or q.get("role", "main") != "main"
                or qid not in color
                or (len(fe[qid]) < 6)
                or set(p["frames"]) & set(q["frames"])
            ):
                continue
            ap = float(np.median([area(b) for b in p["frames"].values()]))
            aq = float(np.median([area(b) for b in q["frames"].values()]))
            if min(ap, aq) / max(1, ap, aq) > 0.35:
                continue
            sf = similarity(fe[pid], fe[qid])
            sb = similarity(
                [x for x in body.get("rows", []) if x["pid"] == pid],
                [x for x in body.get("rows", []) if x["pid"] == qid],
            )
            (x, y) = (color[pid], color[qid])
            sc = float(x @ y / max(1e-09, np.linalg.norm(x) * np.linalg.norm(y)))
            if sf is None or (sb is not None and sb < 0.45):
                continue
            if not (sf >= 0.3 and sc >= 0.8 or (sf >= 0.2 and sc >= 0.9)):
                continue
            candidates.append((sc, qid, sf, sb))
        candidates.sort(reverse=True)
        if candidates and (
            len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.05
        ):
            edges.append((pid, candidates[0]))
    chosen = {pid: v[1] for (pid, v) in edges}
    for pid, (sc, qid, sf, sb) in edges:
        if pid < qid and chosen.get(qid) == pid:
            pairs.append(
                (
                    pid,
                    qid,
                    dict(
                        type="distinctive_color_face_body_bridge",
                        face=sf,
                        body=sb,
                        color=sc,
                    ),
                )
            )
    index = o.get("candidate_region_index", {})
    for pid, qid, proof in pairs:
        if pid not in ps or qid not in ps:
            continue
        (p, q) = (ps[pid], ps[qid])
        if set(p["frames"]) & set(q["frames"]):
            continue
        o.setdefault("base_archive", []).append(copy.deepcopy(p))
        for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
            if isinstance(p.get(field), dict):
                q.setdefault(field, {}).update(p[field])
        for f in p["frames"]:
            if str(pid) + "/" + f in index:
                index[str(qid) + "/" + f] = index.pop(str(pid) + "/" + f)
        del ps[pid]
        actions.append(
            dict(type="cropped_face_body_bridge", source=pid, target=qid, proof=proof)
        )
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["base_actions"] = actions
    return o


def proposals(observations, dense):
    result = []
    frames = dense["frames"]
    for i, row in enumerate(frames):
        if row["pixel_change"] < 35 or i < 4 or i + 4 >= len(frames):
            continue
        (before, after) = (frames[i - 4 : i], frames[i : i + 5])
        if not all((len(x["faces"]) == 1 for x in before + after)):
            continue
        aa = [dict(frame=x["frame"], **x["faces"][0]) for x in before]
        bb = [dict(frame=x["frame"], **x["faces"][0]) for x in after]

        def intra(xs):
            vectors = np.asarray([x["vector"] for x in xs])
            scores = vectors @ vectors.T
            return float(np.median(scores[np.triu_indices(len(xs), 1)]))

        (pre, post, cross) = (intra(aa), intra(bb), similarity(aa, bb))
        if pre < 0.7 or post < 0.7 or cross is None or (cross >= 0.2):
            continue
        (boundary, eligible) = (row["frame"], [])
        for person in observations["persons"]:
            fs = sorted(map(int, person["frames"]))
            if person.get("role", "main") != "main" or not fs:
                continue
            if not min(fs) < boundary <= max(fs):
                continue
            if (
                sum((boundary - 12 <= f < boundary for f in fs)) >= 4
                and sum((boundary <= f < boundary + 20 for f in fs)) >= 3
            ):
                eligible.append(person["person_id"])
        if len(eligible) == 1:
            result.append(
                dict(
                    person=eligible[0],
                    boundary=boundary,
                    pre_intra=pre,
                    post_intra=post,
                    cross=cross,
                    pixel_change=row["pixel_change"],
                    face_after=[dict(frame=x["frame"], box=x["box"]) for x in bb],
                )
            )
    return result


from evaluation.video import read_frames


def _semantic_frames(video, runtime, output):
    from evaluation.detection.segmentation import SemanticFrames

    return SemanticFrames(video, runtime, output, sequential=True, png=True)


def _failed(output, error):
    save(
        output / "FAILED.json",
        dict(state="failed", error_type=type(error).__name__, error=str(error)),
    )


def recover(observations, dense, proposal, infer, output, before=False):
    folder = "cut_before_regions" if before else "cut_regions"
    out = Path(output).resolve() / folder / str(proposal["boundary"])
    out.mkdir(parents=True, exist_ok=False)
    try:
        frames = dense["frames"]
        start = proposal["boundary"]
        end = max((r["frame"] for r in frames))
        later = [
            r["frame"]
            for r in frames
            if r["frame"] > start and r.get("pixel_change", 0) > 35
        ]
        if later:
            end = min(later) - 1
        if before:
            previous = [
                r["frame"]
                for r in frames
                if r["frame"] < start and r.get("pixel_change", 0) > 35
            ]
            (end, start) = (start - 1, max(previous) if previous else 0)
        images = read_frames(observations["video"], range(start, end + 1))
        (masks, rows, shape) = ([], [], None)
        for frame, image in images.items():
            near = min(frames, key=lambda r: abs(r["frame"] - frame))
            if len(near["faces"]) != 1:
                continue
            (height, width) = image.shape[:2]
            (x, y, right, bottom) = np.rint(near["faces"][0]["box"]).astype(int)
            (x, y, right, bottom) = (
                max(0, x),
                max(0, y),
                min(width, right),
                min(height, bottom),
            )
            if right <= x or bottom <= y:
                continue
            (actual, _) = infer(frame, "person", image=image)
            actual = np.asarray(actual, dtype=bool)
            if actual.ndim != 3 or actual.shape[1:] != (height, width):
                raise ValueError("Semantic mask shape differs")
            scores = [float(mask[y:bottom, x:right].mean()) for mask in actual]
            best = int(np.argmax(scores)) if scores else -1
            if best < 0 or scores[best] < 0.5:
                continue
            mask = actual[best]
            if shape is not None and shape != (height, width):
                raise ValueError("Recovered frame dimensions differ")
            shape = (height, width)
            (ys, xs) = np.where(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
            rows.append(
                dict(frame=frame, row=len(masks), box=box, face_coverage=scores[best])
            )
            masks.append(np.packbits(mask, axis=-1))
        if len(masks) < 8:
            raise RuntimeError(
                "Insufficient actual cut region evidence: " + str(proposal["boundary"])
            )
        bundle = out / "regions.npz"
        np.savez_compressed(bundle, packed=np.stack(masks), shape=[len(masks), *shape])
        evidence = dict(
            proposal=proposal, start=start, end=end, rows=rows, bundle=str(bundle)
        )
        save(out / "evidence.json", evidence)
        return evidence
    except Exception as error:
        _failed(out, error)
        raise


def _original_input(observations):
    if (
        "candidate_actions" in observations
        or "base_actions" in observations
        or observations.get("algorithm_version") in ("groupref-eval", "base")
        or (observations.get("candidate_revision") == "canonical")
    ):
        raise ValueError(
            "Expected native_pipeline original input, not reconciled/final observations"
        )


def _consolidate(observations, output):
    index = observations.get("candidate_region_index", {})
    with np.load(
        observations["candidate_region_bundle"], allow_pickle=False
    ) as original:
        packed = list(original["packed"])
        (height, width) = map(int, original["shape"][-2:])
    cache = {}
    for entry in index.values():
        if "extra_bundle" not in entry:
            continue
        name = entry["extra_bundle"]
        if name not in cache:
            with np.load(name, allow_pickle=False) as extra:
                if tuple(extra["shape"][-2:]) != (height, width):
                    raise ValueError("Extra bundle dimensions differ")
                cache[name] = extra["packed"]
        packed.append(cache[name][entry["row"]])
        entry["row"] = len(packed) - 1
        del entry["extra_bundle"]
    bundle = output / "regions.npz"
    np.savez_compressed(
        bundle,
        packed=np.asarray(packed, dtype=np.uint8),
        shape=[len(packed), height, width],
    )
    observations["candidate_region_bundle"] = str(bundle)


def refine(
    observations, native, body, surface, anatomy, mixed, dense, areas, infer, output
):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        _original_input(observations)
        n = apply_candidates(observations, native, surface, body, anatomy, mixed)
        dense = dense(n) if callable(dense) else dense
        areas = areas(n) if callable(areas) else areas
        save(out / "DENSE.json", dense)
        save(out / "AREAS.json", areas)
        cuts = proposals(merge_cropped_faces(n, dense, body), dense)
        save(out / "PROPOSALS.json", cuts)
        n = merge_color_supported_faces(n, dense, body, native)
        n = filter_small_regions(n, dense, areas)
        n = merge_head_aliases(n, anatomy, native)
        before = []
        for cut in cuts:
            evidence = recover(observations, dense, cut, infer, out)
            old = next(
                (p for p in n["persons"] if p["person_id"] == cut["person"]), None
            )
            if old is None:
                raise RuntimeError("Cut owner changed before recovery")
            new = copy.deepcopy(old)
            pid = max((p["person_id"] for p in n["persons"])) + 1
            n.setdefault("base_archive", []).append(copy.deepcopy(old))
            new.update(person_id=pid, frames={}, frame_sources={})
            index = n["candidate_region_index"]
            for field in ("observation_ids", "region_keys"):
                new.pop(field, None)
            for frame in list(old["frames"]):
                if evidence["start"] <= int(frame) <= evidence["end"]:
                    for field in (
                        "frames",
                        "frame_sources",
                        "observation_ids",
                        "region_keys",
                    ):
                        if isinstance(old.get(field), dict):
                            old[field].pop(frame, None)
                    index.pop(str(old["person_id"]) + "/" + frame, None)
            _install(new, index, evidence, "scene_cut_new_identity")
            n["persons"].append(new)
            n.setdefault("base_actions", []).append(
                dict(
                    type="scene_cut_identity_change_actual_mask_recovery",
                    source=old["person_id"],
                    new=pid,
                    evidence=evidence,
                )
            )
            before.append(recover(observations, dense, cut, infer, out, before=True))
        n = clean_fragments(n, dense)
        for evidence in before:
            person = next(
                (
                    p
                    for p in n["persons"]
                    if p["person_id"] == evidence["proposal"]["person"]
                )
            )
            _install(
                person, n["candidate_region_index"], evidence, "complete_pre_cut_body"
            )
            n["base_actions"].append(
                dict(
                    type="complete_pre_cut_body",
                    person=person["person_id"],
                    evidence=evidence,
                )
            )
        n["person_count"] = sum((p.get("role", "main") == "main" for p in n["persons"]))
        ps = n["persons"]
        if len(ps) != len({p["person_id"] for p in ps}):
            raise ValueError("Duplicate person IDs")
        if any((not p["frames"] for p in ps)):
            raise ValueError("Empty entity after late refinement")
        _consolidate(n, out)
        n.update(
            algorithm_version="base",
            count_release="base_refined",
            candidate_only_not_formal_metrics=False,
        )
        save(out / "observations.json", n)
        return n
    except Exception as error:
        _failed(out, error)
        raise


def _install(person, index, evidence, reason):
    for row in evidence["rows"]:
        frame = str(row["frame"])
        person["frames"][frame] = row["box"]
        person.setdefault("frame_sources", {})[frame] = [
            dict(fresh_mask=evidence["bundle"], index=row["row"], reason=reason)
        ]
        index[str(person["person_id"]) + "/" + frame] = dict(
            row=row["row"], extra_bundle=evidence["bundle"]
        )


def run(source, native_evidence_directory, runtime, output):
    (source, evidence_dir, out) = (
        Path(p).resolve() for p in (source, native_evidence_directory, output)
    )
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        if source == evidence_dir / "final":
            raise ValueError("source must be native_pipeline original input, not final")
        observations = read(source / "observations.json")
        _original_input(observations)
        bare_native = read(evidence_dir / "NATIVE.json")
        native = read(evidence_dir / "MASK_SUPPORT.json")
        if [r["frame"] for r in bare_native["frames"]] != [
            r["frame"] for r in native["frames"]
        ]:
            raise ValueError("NATIVE and MASK_SUPPORT frames differ")
        body = read(evidence_dir / "BODY.json")
        surface = read(evidence_dir / "SURFACES.json")
        anatomy = read(evidence_dir / "ANATOMY.json")
        mixed = read(evidence_dir / "MIXED.json")
        infer = _semantic_frames(
            observations["video"], runtime, out / "semantic_frames"
        )

        def fresh_dense(n):
            models = runtime.video_models()
            return late_video_evidence.dense_faces(n, models["det"], models["ada"])

        final = out / "final"
        n = refine(
            observations,
            native,
            body,
            surface,
            anatomy,
            mixed,
            fresh_dense,
            area_evidence,
            infer,
            final,
        )
        keys = {
            str(p["person_id"]) + "/" + str(f)
            for p in n["persons"]
            for f in p["frames"]
        }
        receipt = dict(
            state="complete",
            version="base_refined",
            count=n["person_count"],
            seconds=time.monotonic() - started,
            finished=time.time(),
            source=str(source),
            native_evidence_directory=str(evidence_dir),
            output=str(final),
            observations=str(final / "observations.json"),
            geometry_missing=len(keys - set(n.get("candidate_region_index", {}))),
            reference_count_used=False,
            human_count_used=False,
            reference_used=False,
            labels_used=False,
        )
        save(final / "COUNT_COMPLETE.json", receipt)
        save(out / "COMPLETE.json", receipt)
        return final
    except Exception as error:
        _failed(out, error)
        raise


from evaluation import read
from evaluation import save
from evaluation import video as late_video_evidence

from evaluation.ops import area_evidence
