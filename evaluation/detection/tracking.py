from bisect import bisect_left
from bisect import bisect_right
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
import statistics
import sys

POLICY = dict(
    reciprocal_iou=0.6,
    reciprocal_margin=0.2,
    face_coverage=0.5,
    minimum_independent_anchors=3,
    component_temporal_iou=0.2,
    max_component_scale_change=4.0,
    minimum_fragment_entities=3,
    minimum_entity_support_fraction=0.8,
    minimum_entity_supported_frames=3,
)


def infer(base, ledger, out, native_root, checkpoint_sha256):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nat = NativeMasks(native_root, ledger["video_sha256"], checkpoint_sha256)
    faces = collections.defaultdict(list)
    obs = collections.defaultdict(list)
    owners = {
        str(k): int(v)
        for (k, v) in {
            **base["body_observation_to_entity"],
            **base.get("secondary_observation_to_entity", {}),
        }.items()
    }
    canon = set(ledger["canonical_observation_ids"])
    for f in ledger["faces"].values():
        if not any(
            (np.allclose(f["face_box"], x["face_box"]) for x in faces[f["frame"]])
        ):
            faces[f["frame"]].append(f)
    for o in ledger["observations"]:
        if o["id"] in canon:
            obs[o["frame"]].append(o)
    paths = collections.defaultdict(dict)
    temporal_conflicts = []
    anchor_counts = collections.Counter()
    ambiguous = []
    votes = collections.defaultdict(collections.Counter)
    evidence = []
    nf = max([r["source"]["frame"] for r in ledger["raw_candidates"]]) + 1
    maskdir = out / "masks"
    maskdir.mkdir(exist_ok=True)
    component_unions = []
    for f in range(nf):
        fm = nat.load("forward", f)
        bm = nat.load("backward", f)
        owned = {}
        frameev = []
        for a, m in fm.items():
            rank = sorted([(iou(m, n), b) for (b, n) in bm.items()], reverse=True)
            if not rank:
                continue
            (score, b) = rank[0]
            rev = sorted([(iou(bm[b], n), k) for (k, n) in fm.items()], reverse=True)
            margin = min(
                score - (rank[1][0] if len(rank) > 1 else 0),
                rev[0][0] - (rev[1][0] if len(rev) > 1 else 0),
            )
            if score < 0.6 or margin < 0.2 or rev[0][1] != a:
                continue
            key = f"{a}:{b}"
            mask = m & bm[b]
            (num, labels, stats, cent) = cv2.connectedComponentsWithStats(
                mask.astype("uint8")
            )
            components = []
            for j in range(1, num):
                if stats[j, 4] < 16:
                    continue
                comp = labels == j
                anchors = [
                    face
                    for face in faces[f]
                    if face_support(comp, face["face_box"]) >= 0.5
                ]
                components.append((j, comp, anchors))
            allanchors = [(j, face) for (j, _, ff) in components for face in ff]
            if len(allanchors) > 1:
                ambiguous.append(
                    dict(frame=f, path=key, reason="multiple_independent_face_anchors")
                )
                continue
            selected = None
            kind = None
            if len(allanchors) == 1:
                selected = next((x for x in components if x[0] == allanchors[0][0]))
                kind = "independent_face_component"
                anchor_counts[key] += 1
            elif f - 1 in paths[key]:
                prev = paths[key][f - 1]["_mask"]
                rank2 = sorted(
                    [(iou(prev, c), j) for (j, c, _) in components], reverse=True
                )
                if rank2 and rank2[0][0] >= 0.2:
                    selected = next((x for x in components if x[0] == rank2[0][1]))
                    ratio = selected[1].sum() / max(1, prev.sum())
                    if not 0.25 <= ratio <= 4:
                        selected = None
                    else:
                        kind = "adjacent_observed_component"
            if not allanchors:
                body_candidates = []
                for cj, cm, cf in components:
                    for ob in obs[f]:
                        whole = support(cm, ob["pose"], range(17))
                        torso = support(cm, ob["pose"], [5, 6, 11, 12])
                        if (
                            whole["supported"] >= 6
                            and (whole["fraction"] or 0) >= 0.75
                            and (torso["supported"] >= 3)
                            and ((torso["fraction"] or 0) >= 0.75)
                        ):
                            body_candidates.append(
                                (whole["fraction"], whole["supported"], cj, ob["id"])
                            )
                if body_candidates:
                    body_candidates.sort(reverse=True)
                    best = body_candidates[0]
                    competitors = [z for z in body_candidates if z[2] != best[2]]
                    if not competitors or best[0] - competitors[0][0] >= 0.2:
                        selected = next((c for c in components if c[0] == best[2]))
                        kind = "independent_pose_component"
                        anchor_counts[key] += 1
            if selected is None:
                continue
            (j, component, ff) = selected
            candidates = []
            for ob in obs[f]:
                if support(component, ob["pose"], range(17))["supported"] < 3:
                    continue
                parts = []
                for cj, cm, cf in components:
                    hs = support(cm, ob["pose"], range(5))
                    bs = support(cm, ob["pose"], range(5, 17))
                    if cj == j or hs["supported"] >= 2 or bs["supported"] >= 3:
                        parts.append((cj, cm, cf))
                if len(parts) < 2:
                    continue
                union = np.logical_or.reduce([cm for (_, cm, _) in parts])
                hs = support(union, ob["pose"], range(5))
                bs = support(union, ob["pose"], range(5, 17))
                if (
                    hs["supported"] < 2
                    or bs["supported"] < 3
                    or hs["supported"] + bs["supported"] < 6
                ):
                    continue
                conflict = False
                for other in obs[f]:
                    if other["id"] == ob["id"]:
                        continue
                    oh = support(union, other["pose"], range(5))
                    own = np.asarray(ob["pose"])
                    oth = np.asarray(other["pose"])
                    good = (own[:5, 2] >= 0.5) & (oth[:5, 2] >= 0.5)
                    same = bool(
                        good.sum() >= 2
                        and np.median(
                            np.linalg.norm(
                                own[:5, :2][good] - oth[:5, :2][good], axis=1
                            )
                        )
                        <= 0.035 * max(1, ob["box"][3] - ob["box"][1])
                    )
                    if (
                        oh["supported"] >= 3
                        and (oh["fraction"] or 0) >= 0.75
                        and (not same)
                    ):
                        conflict = True
                if not conflict:
                    candidates.append(
                        (
                            hs["supported"] + bs["supported"],
                            ob["id"],
                            union,
                            [cj for (cj, _, _) in parts],
                        )
                    )
            if candidates:
                candidates.sort(key=lambda x: (-x[0], str(x[1])))
                (_, oid, component, partids) = candidates[0]
                component_unions.append(
                    dict(
                        frame=f,
                        path=key,
                        observation=oid,
                        components=partids,
                        pixels=int(component.sum()),
                        basis="same_observed_skeleton_disconnected_head_and_body",
                    )
                )
            if f - 1 in paths[key]:
                prev = paths[key][f - 1]["_mask"]
                agreement = iou(prev, component)
                if agreement < 0.2:
                    temporal_conflicts.append(
                        dict(
                            frame=f,
                            path=key,
                            reason="component_path_discontinuity",
                            iou=agreement,
                        )
                    )
            owned[key] = component
            paths[key][f] = dict(
                frame=f,
                box=bbox(component),
                basis=kind,
                component=j,
                pixels=int(component.sum()),
                anchors=[x["face_box"] for x in ff],
                _mask=component,
            )
            frameev.append(
                dict(
                    path=key,
                    frame=f,
                    component=j,
                    reciprocal_iou=score,
                    margin=margin,
                    basis=kind,
                    total_components=len(components),
                    pose_anchor_observation=(
                        best[3] if kind == "independent_pose_component" else None
                    ),
                )
            )
        arrays = {}
        for key, mask in owned.items():
            arrays["p" + key.replace(":", "_")] = np.packbits(mask, axis=1)
        arrays["shape"] = np.array([ledger["height"], ledger["width"]])
        np.savez_compressed(maskdir / f"{f:05d}.npz", **arrays)
        for o in obs[f]:
            pp = np.array(o["pose"])
            headgood = pp[:5, 2] >= 0.5
            rank = []
            for key, mask in owned.items():
                ss = support(mask, o["pose"], range(17))
                hs = support(mask, o["pose"], range(5))
                rank.append(
                    (hs["fraction"] or 0, hs["points"], ss["fraction"] or 0, key)
                )
            rank.sort(reverse=True)
            selected = None
            if (
                rank
                and rank[0][1] >= 3
                and (rank[0][0] >= 0.75)
                and (len(rank) == 1 or rank[0][0] - rank[1][0] >= 0.2)
            ):
                selected = rank[0][3]
            if selected and o["id"] in owners:
                votes[owners[o["id"]]][selected] += 1
            evidence.append(
                dict(
                    frame=f,
                    observation=o["id"],
                    source_entity=owners.get(o["id"]),
                    head_owner=selected,
                    candidates=rank,
                )
            )
    backward_fills = []
    for key, track in paths.items():
        if not track or anchor_counts[key] < 3:
            continue
        (a, b) = map(int, key.split(":"))
        start = min(track)
        for f in range(start - 1, -1, -1):
            fm = nat.load("forward", f)
            bm = nat.load("backward", f)
            if a not in fm or b not in bm:
                break
            score = iou(fm[a], bm[b])
            alt = max([iou(fm[a], m) for (k, m) in bm.items() if k != b] or [0])
            rev = max([iou(bm[b], m) for (k, m) in fm.items() if k != a] or [0])
            if score < 0.6 or min(score - alt, score - rev) < 0.2:
                break
            mask = fm[a] & bm[b]
            (num, lab, stats, _) = cv2.connectedComponentsWithStats(
                mask.astype("uint8")
            )
            prev = track[f + 1]["_mask"]
            rank = sorted(
                [(iou(prev, lab == j), j) for j in range(1, num) if stats[j, 4] >= 16],
                reverse=True,
            )
            if not rank or rank[0][0] < 0.2:
                break
            j = rank[0][1]
            component = lab == j
            ratio = component.sum() / max(1, prev.sum())
            ff = [
                face
                for face in faces[f]
                if face_support(component, face["face_box"]) >= 0.5
            ]
            if not 0.25 <= ratio <= 4 or len(ff) > 1:
                break
            track[f] = dict(
                frame=f,
                box=bbox(component),
                basis="backward_adjacent_observed_component",
                component=j,
                pixels=int(component.sum()),
                anchors=[x["face_box"] for x in ff],
                _mask=component,
            )
            mp = maskdir / f"{f:05d}.npz"
            with np.load(mp) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["p" + key.replace(":", "_")] = np.packbits(component, axis=1)
            np.savez_compressed(mp, **arrays)
            backward_fills.append(dict(frame=f, path=key, iou=rank[0][0]))
    eligible = {k for (k, n) in anchor_counts.items() if n >= 3}
    membership = {
        e: {k: n for (k, n) in vv.items() if k in eligible} for (e, vv) in votes.items()
    }
    fragments = collections.defaultdict(list)
    for e, counts in membership.items():
        if not counts:
            continue
        k = max(counts, key=counts.get)
        total = sum(counts.values())
        if counts[k] >= 3 and counts[k] >= 0.8 * total:
            fragments[k].append(e)
    trigger = any((len(es) >= 3 for es in fragments.values()))
    result = dict(
        policy=POLICY,
        trigger=trigger,
        anchor_counts=dict(anchor_counts),
        paths={
            k: {
                str(f): {x: y for (x, y) in z.items() if x != "_mask"}
                for (f, z) in ff.items()
            }
            for (k, ff) in paths.items()
            if k in eligible
        },
        membership=membership,
        fragment_sources=dict(fragments),
        observations=evidence,
        component_unions=component_unions,
        backward_fills=backward_fills,
        ambiguities=ambiguous,
        temporal_conflicts=temporal_conflicts,
        reference_used=False,
        target_used=False,
        labels_used=False,
        formal_replaced=False,
        native_receipts=nat.runs,
    )
    (out / "EVIDENCE.json").write_text(json.dumps(result))
    return result


CONFIG = dict(
    max_node_frames=8,
    kp_conf=0.5,
    duplicate_median=0.035,
    duplicate_max=0.07,
    duplicate_containment=0.8,
    distinct_joint_distance=0.1,
    distinct_head_distance=0.15,
    near_gap=24,
    near_distance=1.0,
    body_positive=0.7,
    body_strong=0.8,
    face_positive=0.45,
    secondary_margin=0.08,
    secondary_min_frames=2,
    quality_aware=True,
    base_prior=True,
    partial_alias=True,
    temporal_alias=True,
    structural_torso=True,
)


def area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


from evaluation.ops import intersection_area as intersection


def body_graph_iou(a, b):
    return intersection(a, b) / max(1, area(a) + area(b) - intersection(a, b))


def distance(a, b):
    return math.hypot(
        (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    ) / max(1, min(a[3] - a[1], b[3] - b[1]))


def pose_distance(a, b):
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    ok = (ka[:, 2] >= CONFIG["kp_conf"]) & (kb[:, 2] >= CONFIG["kp_conf"])
    scale = max(1, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
    dd = np.linalg.norm(ka[ok, :2] - kb[ok, :2], axis=1) / scale
    return (
        len(dd),
        float(np.median(dd)) if len(dd) else None,
        float(max(dd)) if len(dd) else None,
    )


def relation(a, b, aa, bb, face_nodes, partial=None):
    (nc, med, mx) = pose_distance(a, b)
    small = intersection(a["box"], b["box"]) / min(area(a["box"]), area(b["box"]))
    evidence = dict(common_joints=nc, joint_median=med, joint_max=mx, containment=small)
    duplicate = nc >= 3 and med <= 0.035 and (mx <= 0.07) and (small >= 0.8)
    (fa, fb) = (aa.get("face_node"), bb.get("face_node"))
    if fa is not None and fb is not None and (fa != fb):
        (ba, bc) = (face_nodes[fa]["face_box"], face_nodes[fb]["face_box"])
        fcontain = intersection(ba, bc) / min(area(ba), area(bc))
        evidence["face_containment"] = fcontain
        if fcontain < 0.1 and distance(ba, bc) > 0.5:
            return ("distinct_face", evidence)
    if duplicate:
        return ("duplicate", evidence)
    if partial is not None:
        return ("duplicate", dict(**evidence, partial_alias=partial))
    (ha, hb) = (np.asarray(a["keypoints"])[:3], np.asarray(b["keypoints"])[:3])
    ha = ha[ha[:, 2] >= 0.5, :2]
    hb = hb[hb[:, 2] >= 0.5, :2]
    hd = None
    if len(ha) >= 2 and len(hb) >= 2:
        hd = float(
            np.linalg.norm(np.median(ha, axis=0) - np.median(hb, axis=0))
            / max(1, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
        )
    evidence["head_distance"] = hd
    if nc >= 3 and med > 0.1 and (hd is not None and hd > 0.15 or med > 0.5):
        return ("distinct_skeleton/mask", evidence)
    return ("unresolved", evidence)


def process(base, region, source, ledger, cuts, face_pairs, frows, vv, mask_root):
    lookup = {tuple(sorted((x["a"], x["b"]))): x for x in face_pairs}
    face_nodes = {n["node"]: n for n in source["regions"]}
    anchors = {a["index"]: a for a in base["body_anchors"]}
    raw = {
        x["body_observation_index"]: x["detection"]
        for x in ledger["observation_ledger"]
        if x["role"] == "primary"
    }
    assert set(raw) == set(anchors)
    rows = {r["observation_id"]: r for r in region["observations"]}
    if isinstance(frows, dict):
        frows = frows["rows"]
    vectors = {r["observation_id"]: vv[r["feature_index"]] for r in frows}
    shot = lambda f: bisect_right(cuts, f)
    frame = {i: a["frame"] for (i, a) in anchors.items()}
    byframe = defaultdict(list)
    for i, f in frame.items():
        byframe[f].append(i)
    partial_alias = {}
    alias_trials = []
    if CONFIG["partial_alias"]:
        for f, ii in sorted(byframe.items()):
            maskpath = Path(mask_root) / "masks" / "current" / f"{f:05d}.npz"
            archive = None
            for i in ii:
                child = raw[i]
                ck = np.asarray(child["keypoints"])
                head_n = int((ck[:5, 2] >= 0.5).sum())
                torso_n = int((ck[[5, 6, 11, 12], 2] >= 0.5).sum())
                torso_limit = 2 if CONFIG["structural_torso"] else 1
                if head_n or torso_n >= torso_limit:
                    continue
                chains = [
                    ch for ch in [(7, 9), (8, 10)] if all((ck[t, 2] >= 0.5 for t in ch))
                ]
                if not chains:
                    continue
                candidates = []
                for j in ii:
                    if i == j:
                        continue
                    parent = raw[j]
                    pk = np.asarray(parent["keypoints"])
                    ratio = area(child["box"]) / area(parent["box"])
                    contain = intersection(child["box"], parent["box"]) / area(
                        child["box"]
                    )
                    if ratio >= 0.8 or contain < 0.95:
                        continue
                    scale = max(1, parent["box"][3] - parent["box"][1])
                    matched = []
                    for ch in chains:
                        if not all((pk[t, 2] >= 0.5 for t in ch)):
                            continue
                        ds = (
                            np.linalg.norm(ck[list(ch), :2] - pk[list(ch), :2], axis=1)
                            / scale
                        )
                        if max(ds) <= 0.07:
                            matched.append(dict(joints=list(ch), distances=ds.tolist()))
                    if not matched:
                        continue
                    if rows[j]["status"] != "accepted_region":
                        if (
                            CONFIG["temporal_alias"]
                            and int((pk[[5, 6, 11, 12], 2] >= 0.5).sum()) >= 2
                        ):
                            candidates.append(
                                dict(
                                    parent=j,
                                    containment=contain,
                                    area_ratio=ratio,
                                    chains=matched,
                                    mask_support=None,
                                    mask_source=None,
                                    pending_temporal=True,
                                )
                            )
                        continue
                    if archive is None:
                        if not maskpath.exists():
                            continue
                        with np.load(maskpath) as z:
                            archive = {k: z[k].copy() for k in z.files}
                    q = rows[j]["region"]
                    (x, y, X, Y) = q["crop_box"]
                    (h, w) = q["mask_shape"]
                    mask = np.unpackbits(archive[f"m{q['mask_index']}"], axis=-1)[
                        :, :w
                    ].astype(bool)
                    pts = ck[ck[:, 2] >= 0.5, :2].round().astype(int) - np.array([x, y])
                    hits = []
                    for px, py in pts:
                        inside = 0 <= px < w and 0 <= py < h
                        hits.append(
                            bool(
                                mask[
                                    max(0, py - 3) : min(h, py + 4),
                                    max(0, px - 3) : min(w, px + 4),
                                ].any()
                            )
                            if inside
                            else False
                        )
                    support = float(np.mean(hits)) if hits else 0.0
                    if support >= 0.75:
                        candidates.append(
                            dict(
                                parent=j,
                                containment=contain,
                                area_ratio=ratio,
                                chains=matched,
                                mask_support=support,
                                mask_source=q["mask_source"],
                            )
                        )
                accept = len(candidates) == 1 and (
                    not candidates[0].get("pending_temporal", False)
                )
                alias_trials.append(
                    dict(child=i, frame=f, candidates=candidates, accepted=accept)
                )
                if accept:
                    partial_alias[i] = candidates[0]
        if CONFIG["temporal_alias"]:
            pending = defaultdict(list)
            for trial in alias_trials:
                if len(trial["candidates"]) == 1:
                    q = trial["candidates"][0]
                    i = trial["child"]
                    j = q["parent"]
                    pending[
                        anchors[i]["pid"], anchors[j]["pid"], shot(frame[i])
                    ].append(trial)
            for key, tt in pending.items():
                chunks = []
                current = []
                for trial in sorted(tt, key=lambda t: t["frame"]):
                    if current and trial["frame"] - current[-1]["frame"] > 2:
                        chunks.append(current)
                        current = []
                    current.append(trial)
                if current:
                    chunks.append(current)
                for chunk in chunks:
                    if len({t["frame"] for t in chunk}) < 3:
                        continue
                    if CONFIG["structural_torso"]:
                        common_chains = set.intersection(
                            *[
                                {
                                    tuple(ch["joints"])
                                    for ch in t["candidates"][0]["chains"]
                                }
                                for t in chunk
                            ]
                        )
                        if not common_chains:
                            continue
                    for trial in chunk:
                        q = dict(trial["candidates"][0])
                        q["temporal_frames"] = [t["frame"] for t in chunk]
                        trial["accepted"] = True
                        trial["temporal_frames"] = q["temporal_frames"]
                        partial_alias[trial["child"]] = q
    relations = []
    rel = {}
    for f, ii in sorted(byframe.items()):
        for a, b in itertools.combinations(sorted(ii), 2):
            partial = (
                partial_alias.get(a)
                if partial_alias.get(a, {}).get("parent") == b
                else (
                    partial_alias.get(b)
                    if partial_alias.get(b, {}).get("parent") == a
                    else None
                )
            )
            (kind, ev) = relation(
                raw[a], raw[b], anchors[a], anchors[b], face_nodes, partial
            )
            rel[a, b] = kind
            relations.append(dict(a=a, b=b, frame=f, kind=kind, **ev))
    runs = defaultdict(list)
    for i, a in anchors.items():
        runs[a["pid"], shot(a["frame"])].append(i)
    nodes = []
    owner = {}
    for (pid, sh), ii in sorted(runs.items()):
        current = []
        previous = None
        for i in sorted(ii, key=lambda k: (frame[k], k)):
            a = anchors[i]
            face_state = lambda k: (
                face_nodes[anchors[k]["face_node"]]["tracklet"]
                if anchors[k]["face_node"] is not None
                else None
            )
            alias_state = lambda k: (
                anchors[partial_alias[k]["parent"]]["pid"]
                if k in partial_alias
                else None
            )
            boundary = bool(current) and (
                frame[i] != frame[previous] + 1
                or len(current) >= CONFIG["max_node_frames"]
                or a["face_group"] != anchors[previous]["face_group"]
                or (CONFIG["quality_aware"] and face_state(i) != face_state(previous))
                or (CONFIG["partial_alias"] and alias_state(i) != alias_state(previous))
            )
            if boundary:
                nodes.append(
                    dict(id=len(nodes), observations=current, pid=pid, shot=sh)
                )
                current = []
            current.append(i)
            previous = i
        if current:
            nodes.append(dict(id=len(nodes), observations=current, pid=pid, shot=sh))
    for n in nodes:
        oo = n["observations"]
        n.update(
            start=min((frame[i] for i in oo)),
            end=max((frame[i] for i in oo)),
            face_groups=sorted(
                {
                    anchors[i]["face_group"]
                    for i in oo
                    if anchors[i]["face_group"] is not None
                }
            ),
            face_tracklets=sorted(
                {
                    face_nodes[anchors[i]["face_node"]]["tracklet"]
                    for i in oo
                    if anchors[i]["face_node"] is not None
                }
            ),
            feature_count=sum((i in vectors for i in oo)),
        )
        for i in oo:
            owner[i] = n["id"]

    def pair_face(a, b):
        vals = []
        heads = []
        for i, j in itertools.product(a["face_tracklets"], b["face_tracklets"]):
            if i == j:
                continue
            q = lookup.get(tuple(sorted((i, j))))
            if q:
                if q.get("video_face_cos") is not None:
                    vals.append(q["video_face_cos"])
                if q.get("head") is not None:
                    heads.append(q["head"])
        return (
            float(np.median(vals)) if vals else None,
            float(np.median(heads)) if heads else None,
        )

    def body_sim(a, b):
        av = [vectors[i] for i in a["observations"] if i in vectors]
        bv = [vectors[i] for i in b["observations"] if i in vectors]
        if not av or not bv:
            return None
        return float(np.median(np.asarray(av) @ np.asarray(bv).T))

    n = len(nodes)
    weights = np.zeros((n, n))
    blocked = np.zeros((n, n), dtype=bool)
    edges = []
    vetoes = []
    for a, b in itertools.combinations(nodes, 2):
        (i, j) = (a["id"], b["id"])
        overlap = set((frame[k] for k in a["observations"])) & set(
            (frame[k] for k in b["observations"])
        )
        coincident = [
            (u, v)
            for u in a["observations"]
            for v in b["observations"]
            if frame[u] == frame[v]
        ]
        if overlap:
            kinds = [rel[tuple(sorted((u, v)))] for (u, v) in coincident]
            if any((k != "duplicate" for k in kinds)):
                blocked[i, j] = blocked[j, i] = True
                vetoes.append(
                    dict(
                        a=i,
                        b=j,
                        reason="independent_or_unresolved_cooccurrence",
                        kinds=sorted(set(kinds)),
                        frames=sorted(overlap),
                    )
                )
                continue
            score = 3.0
            weights[i, j] = weights[j, i] = score
            edges.append(
                dict(
                    a=i,
                    b=j,
                    weight=score,
                    kind="positive_duplicate",
                    frames=sorted(overlap),
                )
            )
            continue
        (u, v) = min(
            itertools.product(a["observations"], b["observations"]),
            key=lambda x: abs(frame[x[0]] - frame[x[1]]),
        )
        gap = abs(frame[u] - frame[v])
        dist = distance(raw[u]["box"], raw[v]["box"])
        (joint_count, jd, _) = pose_distance(raw[u], raw[v])
        same_shot = a["shot"] == b["shot"]
        body = body_sim(a, b)
        (face, head) = pair_face(a, b)
        shared = bool(set(a["face_groups"]) & set(b["face_groups"]))
        near = same_shot and gap <= 24 and (dist <= 1)
        geometric = (
            same_shot
            and gap <= 2
            and (joint_count >= 3)
            and (jd <= 0.12)
            and (body_graph_iou(raw[u]["box"], raw[v]["box"]) >= 0.3)
        )
        face_support = shared or (face is not None and face >= 0.45)
        appearance = body is not None and body >= 0.7
        eligible = (
            near
            and (geometric or (appearance and (face_support or body >= 0.8)))
            or (face_support and body is not None and (body >= 0.7))
        )
        if not same_shot:
            eligible = face_support and body is not None and (body >= 0.75)
        box_continuity = (
            CONFIG["quality_aware"]
            and same_shot
            and (gap <= 3)
            and (a["pid"] == b["pid"])
            and (dist <= 0.5)
            and (body_graph_iou(raw[u]["box"], raw[v]["box"]) >= 0.3)
            and (
                max(area(raw[u]["box"]), area(raw[v]["box"]))
                / min(area(raw[u]["box"]), area(raw[v]["box"]))
                <= 2
            )
        )
        face_continuity = (
            CONFIG["quality_aware"]
            and same_shot
            and shared
            and (body is None or body >= 0.6)
        )
        eligible = eligible or box_continuity or face_continuity
        evidence = dict(
            a=i,
            b=j,
            gap=gap,
            distance=dist,
            joint_distance=jd,
            body=body,
            face=face,
            head=head,
            shared_face_component=shared,
            geometric=geometric,
            box_continuity=box_continuity,
            face_continuity=face_continuity,
            same_shot=same_shot,
            same_pid=a["pid"] == b["pid"],
        )
        contradictory = (
            face is not None
            and face < 0.3
            and (head is not None)
            and (head < 0.65)
            and (body is not None)
            and (body < 0.7)
            and (not geometric)
        )
        if contradictory:
            blocked[i, j] = blocked[j, i] = True
            vetoes.append(dict(**evidence, reason="video_appearance_conflict"))
            continue
        prior = 0.0
        if CONFIG["base_prior"]:
            prior = 0.1 * np.mean(
                [
                    base["body_observation_to_entity"][str(x)]
                    == base["body_observation_to_entity"][str(y)]
                    for x in a["observations"]
                    for y in b["observations"]
                ]
            )
        if not eligible:
            if prior > 0:
                weights[i, j] = weights[j, i] = float(prior)
                edges.append(
                    dict(
                        **evidence,
                        weight=float(prior),
                        kind="weak_previous_video_group_prior",
                    )
                )
            continue
        score = (2.0 if geometric else 1.2 if box_continuity else 0.0) + (
            2.0 if shared else 0.0
        )
        if body is not None:
            score += float(np.clip((body - 0.7) * 4, -1.5, 1.2))
        if face is not None:
            score += float(np.clip((face - 0.35) * 3, -1.2, 1.2))
        if near:
            score += 0.2 * (1 - gap / 25)
        if a["pid"] == b["pid"]:
            score += 0.1
        score += prior
        if score > 0:
            weights[i, j] = weights[j, i] = score
            edges.append(dict(**evidence, weight=score, kind="video_association"))
    groups = {i: {i} for i in range(n)}
    merges = []
    rejected = []
    while True:
        best = None
        keys = sorted(groups)
        for pos, i in enumerate(keys):
            aa = sorted(groups[i])
            for j in keys[pos + 1 :]:
                bb = sorted(groups[j])
                gain = float(weights[np.ix_(aa, bb)].sum())
                if gain <= 0 or blocked[np.ix_(aa, bb)].any():
                    continue
                score = gain / (len(aa) * len(bb))
                choice = (score, gain, -i, -j)
                if best is None or choice > best[0]:
                    best = (choice, i, j, gain)
        if best is None:
            break
        (_, i, j, gain) = best
        merges.append(dict(a=sorted(groups[i]), b=sorted(groups[j]), gain=gain))
        groups[i] |= groups.pop(j)
    mapping = {}
    entities = []
    for ns in sorted(
        groups.values(),
        key=lambda ns: min((k for ni in ns for k in nodes[ni]["observations"])),
    ):
        oo = sorted((k for ni in ns for k in nodes[ni]["observations"]))
        ei = len(entities)
        entities.append(
            dict(
                id=ei,
                observations=oo,
                graph_nodes=sorted(ns),
                origin="unified_body_graph",
                secondary_observations=[],
            )
        )
        mapping.update({str(i): ei for i in oo})
    result = copy.deepcopy(base)
    result.update(
        entities=entities, count=len(entities), body_observation_to_entity=mapping
    )
    oldnew = defaultdict(set)
    for i, a in anchors.items():
        oldnew[base["body_observation_to_entity"][str(i)]].add(mapping[str(i)])
    for e in base["entities"]:
        if not e["observations"]:
            ee = copy.deepcopy(e)
            ee["id"] = len(result["entities"])
            result["entities"].append(ee)
            oldnew[e["id"]].add(ee["id"])
    result["count"] = len(result["entities"])
    result["face_node_to_entities"] = {
        k: sorted({v for e in es for v in oldnew[e]})
        for (k, es) in base["face_node_to_entities"].items()
    }
    for i, a in anchors.items():
        if a["face_node"] is not None:
            result["face_node_to_entities"][a["face_node"]] = [mapping[str(i)]]
    secondary = [k for k in rows if isinstance(k, str)]
    result["secondary_input_ids"] = secondary
    result["secondary_observation_to_entity"] = {}
    trials = []
    bysecondary = defaultdict(list)
    for k in secondary:
        bysecondary[rows[k]["source_physical_id"], shot(rows[k]["frame"])].append(k)
    for key, oo in bysecondary.items():
        supported = [i for i in oo if i in vectors]
        votes = []
        evidence = []
        for i in supported:
            f = rows[i]["frame"]
            scores = []
            for e in result["entities"]:
                candidates = [
                    j
                    for j in e["observations"]
                    if j in vectors
                    and shot(frame[j]) == shot(f)
                    and (abs(frame[j] - f) <= 24)
                    and (distance(raw[j]["box"], rows[i]["source_box"]) <= 1)
                ]
                if not candidates:
                    continue
                present = [j for j in e["observations"] if frame[j] == f]
                if present:
                    continue
                nearest = sorted(candidates, key=lambda j: abs(frame[j] - f))[:8]
                score = float(np.median([vectors[i] @ vectors[j] for j in nearest]))
                scores.append((score, e["id"]))
            scores.sort(reverse=True)
            if scores:
                (score, e) = scores[0]
                margin = score - scores[1][0] if len(scores) > 1 else 1.0
                ok = score >= 0.7 and margin >= 0.08
                evidence.append(
                    dict(
                        observation=i,
                        candidate=e,
                        score=score,
                        margin=margin,
                        accepted=ok,
                    )
                )
                if ok:
                    votes.append(e)
        (winner, nv) = Counter(votes).most_common(1)[0] if votes else (None, 0)
        accept = len(supported) >= 2 and nv / len(supported) >= 0.75
        if accept:
            for x in evidence:
                already_occupied = any(
                    (
                        e == winner
                        and rows[k]["frame"] == rows[x["observation"]]["frame"]
                        for (k, e) in result["secondary_observation_to_entity"].items()
                    )
                )
                if (
                    x["accepted"]
                    and x["candidate"] == winner
                    and (not already_occupied)
                ):
                    result["secondary_observation_to_entity"][x["observation"]] = winner
        trials.append(
            dict(
                source_pid=key[0],
                observations=oo,
                feature_count=len(supported),
                entity=winner,
                accepted=accept,
                evidence=evidence,
            )
        )
    result["secondary_unresolved"] = [
        k for k in secondary if k not in result["secondary_observation_to_entity"]
    ]
    result["observation_evidence"] = dict(
        raw_observations=len(ledger["observation_ledger"]),
        roles=dict(Counter((x["role"] for x in ledger["observation_ledger"]))),
        rejected_by_detector_status=dict(
            Counter(
                (
                    x["detector_status"]
                    for x in ledger["observation_ledger"]
                    if x["role"] == "rejected"
                )
            )
        ),
        primary_observations=len(raw),
        safe_mask_feature_observations=len(frows),
        secondary_assigned=len(result["secondary_observation_to_entity"]),
        secondary_unresolved=len(result["secondary_unresolved"]),
    )
    for e in result["entities"]:
        e["secondary_observations"] = [
            k
            for (k, v) in result["secondary_observation_to_entity"].items()
            if v == e["id"]
        ]
    violations = [
        x
        for x in relations
        if x["kind"].startswith("distinct")
        and mapping[str(x["a"])] == mapping[str(x["b"])]
    ]
    assert not violations, violations[:2]
    assert len(mapping) == len(raw) and sum(
        (len(e["observations"]) for e in entities)
    ) == len(raw)
    result["graph_summary"] = dict(
        nodes=n,
        edges=len(edges),
        vetoes=len(vetoes),
        merges=len(merges),
        known_physical_constraint_violations=len(violations),
        old_pid_is_hard_boundary=False,
        reference_used=False,
        target_count_used=False,
        config=CONFIG,
    )
    details = dict(
        video=region["video"],
        face_nodes=face_nodes,
        nodes=nodes,
        edges=edges,
        vetoes=vetoes,
        merges=merges,
        same_frame_relations=relations,
        partial_alias_trials=alias_trials,
        secondary_trials=trials,
        config=CONFIG,
        solver="deterministic constrained agglomeration; no global optimality claim",
    )
    return (result, details)


def recover(case, guard=False):
    nodes = S.segments(case)
    links = S.SELECTORS["star"](S.accepted_pairs(case, nodes))
    groups = {n["node"]: {n["node"]} for n in nodes}
    bounds = defaultdict(list)
    for node in nodes:
        bounds[node["pid"]].append(max(node["frames"]))
    by_node = defaultdict(list)
    for index, obs in enumerate(case.obs):
        pid = obs["person_id"]
        ends = sorted(bounds[pid])
        part = min(bisect_left(ends, obs["frame"]), len(ends) - 1) if ends else 0
        node_id = f"{pid}.{part}"
        by_node[node_id].append(index)
    blocked = []
    for link in links:
        (left, right) = (groups[link["a"]], groups[link["b"]])
        if guard:
            by_frame = defaultdict(list)
            for node in left:
                for i in by_node[node]:
                    o = case.obs[i]
                    by_frame[o["frame"]].append(o["box"])
            conflict = any(
                (
                    S.containment(box, case.obs[i]["box"]) == 0
                    for node in right
                    for i in by_node[node]
                    for box in by_frame.get(case.obs[i]["frame"], [])
                )
            )
            if conflict:
                blocked.append([link["a"], link["b"]])
                continue
        assert left.isdisjoint(right)
        union = left | right
        for name in union:
            groups[name] = union
    result = defaultdict(list)
    for node, indices in by_node.items():
        result[tuple(sorted(groups.get(node, {node})))].extend(indices)
    assert sorted((i for indices in result.values() for i in indices)) == list(
        range(len(case.obs))
    )
    assert {o["person_id"] for o in case.obs} == set(case.meta_person)
    for node in nodes:
        assert set(node["vs"]).issubset(result[tuple(sorted(groups[node["node"]]))])
    conflicts = []
    for group, indices in result.items():
        frames = defaultdict(set)
        for i in indices:
            o = case.obs[i]
            frames[o["frame"]].add(o["person_id"])
        overlap = [frame for (frame, ids) in frames.items() if len(ids) > 1]
        if overlap:
            conflicts.append(dict(group=group, frames=sorted(overlap)))
    return dict(
        count=len(result),
        blocked=blocked,
        restored_parents=sorted(set(case.meta_person) - {n["pid"] for n in nodes}),
        groups=[dict(nodes=g, obs=indices) for (g, indices) in result.items()],
        overlaps=conflicts,
    )


def group(features, cuts, geometry):
    case = regroup.Case(features, cuts, geometry.obs["shape"])
    events = [
        event
        for person in case.meta["persons"]
        for event in regroup.segment_person_full(case, person["person_id"])[1]
    ]
    ordinary = [event for event in events if not event.get("singleton")]
    required = {
        case.obs[i]["frame"]
        for event in ordinary
        for i in event["left_idx"] + event["right_idx"]
    }
    geometry.preload(required)
    (gates, probes) = ({}, [])
    try:
        for event in ordinary:
            observations = [case.obs[i] for i in event["left_idx"] + event["right_idx"]]
            anchor = torso.anchor_mode(observations)
            (sides, modes) = ({}, {})
            for name, indices in [("L", event["left_idx"]), ("R", event["right_idx"])]:
                (crops, selected_modes) = ([], [])
                for index in indices:
                    (crop, mode) = torso.crop_for(
                        geometry, case.obs[index], force=anchor
                    )
                    if crop is not None:
                        crops.append(crop)
                        selected_modes.append(mode)
                (sides[name], modes[name]) = (crops, selected_modes)
            colour = None
            if sides["L"] and sides["R"]:
                left = np.median([torso.hsv(crop) for crop in sides["L"]], axis=0)
                right = np.median([torso.hsv(crop) for crop in sides["R"]], axis=0)
                colour = torso.bh(left, right)
            accepted = bool(
                modes["L"].count("kp") >= 1
                and modes["R"].count("kp") >= 1
                and (colour is not None)
                and (colour >= 0.3)
            )
            gates[event["person_id"], event["before"]] = accepted
            probes.append(
                dict(
                    person_id=event["person_id"],
                    before=event["before"],
                    after=event["after"],
                    kp_l=modes["L"].count("kp"),
                    kp_r=modes["R"].count("kp"),
                    anchor=anchor,
                    torso_colour=colour,
                    accepted=accepted,
                )
            )
        case.split_evidence = gates
        result = recover(case, False)
        result.update(
            original_count=case.meta["n_persons"],
            torso_probes=probes,
            stage="body_regrouping_not_final_count",
            target_count_used=False,
            reference_identity_used=False,
        )
        return result
    finally:
        geometry.release()


body_memory_CONFIG = dict(
    endpoint_gap=24,
    endpoint_distance=1.0,
    body_strong=0.8,
    min_actual_frames=3,
    unique_margin=0.08,
    background_filter=False,
    reference_used=False,
    target_count_used=False,
    memory_reducer="median",
)


def runs(fs):
    out = []
    for f in sorted(set(fs)):
        if not out or f != out[-1][-1] + 1:
            out.append([])
        out[-1].append(f)
    return out


def body_memory_process(base, detail, ledger, cuts, rows, matrix):
    shot = lambda f: bisect_right(cuts, f)
    vectors = {r["observation_id"]: matrix[r["feature_index"]] for r in rows}
    aa = {a["index"]: a for a in base["body_anchors"]}
    raw = {
        r["body_observation_index"]: r
        for r in ledger["observation_ledger"]
        if r["role"] == "primary"
    }
    assert set(aa) == set(raw)
    entities = {e["id"]: e for e in base["entities"]}
    owner = base["body_observation_to_entity"]
    ns = {n["id"]: n for n in detail["nodes"]}
    node_e = {n["id"]: owner[str(n["observations"][0])] for n in detail["nodes"]}
    assert all(
        (len({owner[str(o)] for o in n["observations"]}) == 1 for n in detail["nodes"])
    )
    veto = defaultdict(list)
    for v in detail["vetoes"]:
        (a, b) = (node_e[v["a"]], node_e[v["b"]])
        if a != b:
            veto[tuple(sorted((a, b)))].append(v)
    info = {}
    memories = {}
    for eid, e in entities.items():
        oo = e["observations"]
        fs = sorted({aa[i]["frame"] for i in oo})
        if not fs:
            continue
        boxes = [raw[i]["detection"]["box"] for i in oo]
        info[eid] = dict(
            frames=fs,
            start=fs[0],
            end=fs[-1],
            height95=float(np.quantile([b[3] - b[1] for b in boxes], 0.95)),
        )
        windows = []
        for ni in e["graph_nodes"]:
            n = ns[ni]
            ids = [i for i in n["observations"] if i in vectors]
            if (
                len({aa[i]["frame"] for i in ids})
                < body_memory_CONFIG["min_actual_frames"]
            ):
                continue
            windows.append(
                dict(
                    node=ni,
                    ids=ids,
                    frames=[aa[i]["frame"] for i in ids],
                    shot=n["shot"],
                )
            )
        memories[eid] = windows
    support = defaultdict(lambda: defaultdict(list))
    support_all = []
    bypid = defaultdict(list)
    for i, r in raw.items():
        bypid[r["source_physical_id"]].append(i)
    for pid, oo in bypid.items():
        ev = raw[oo[0]]["selection_evidence"]
        assert all((raw[i]["selection_evidence"] == ev for i in oo))
        component = ev.get("component")
        if (
            component is None
            or ev.get("competing_frames") != 0
            or ev.get("directional_disagreement_frames")
        ):
            continue
        sub = defaultdict(list)
        for i in oo:
            if aa[i]["frame"] in ev.get("joint_frames", []):
                sub[owner[str(i)], shot(aa[i]["frame"])].append(i)
        for (eid, sh), ii in sub.items():
            ww = [
                w
                for w in runs((aa[i]["frame"] for i in ii))
                if len(w) >= body_memory_CONFIG["min_actual_frames"]
            ]
            if not ww:
                continue
            rec = dict(
                component=component,
                entity=eid,
                shot=sh,
                raw_pid=pid,
                original_track_accepted=ev.get("accepted"),
                windows=ww,
                observations=[i for i in ii if any((aa[i]["frame"] in w for w in ww))],
            )
            support[component][eid].append(rec)
            support_all.append(rec)
    candidates = {}
    for component, byentity in support.items():
        for a, b in itertools.combinations(sorted(byentity), 2):
            key = (a, b)
            if key not in candidates:
                candidates[key] = dict(a=a, b=b, sam_support=[], rejections=[])
            candidates[key]["sam_support"].append(
                dict(component=component, a=byentity[a], b=byentity[b])
            )
    for (a, b), trial in candidates.items():
        (ia, ib) = (info[a], info[b])
        overlap = sorted(set(ia["frames"]) & set(ib["frames"]))
        if overlap:
            trial["rejections"].append("overlapping_entities")
            trial["overlap_frames"] = overlap
        if veto[a, b]:
            trial["rejections"].append("original_g6_group_veto")
            trial["veto_count"] = len(veto[a, b])
        if overlap:
            continue
        if not (ia["end"] < ib["start"] or ib["end"] < ia["start"]):
            trial["rejections"].append("interleaved_entity_spans")
            continue
        (earlier, later) = (a, b) if ia["end"] < ib["start"] else (b, a)
        gap = info[later]["start"] - info[earlier]["end"]
        sh = shot(info[earlier]["end"])
        trial.update(earlier=earlier, later=later, gap=gap, shot=sh)
        if not 1 <= gap <= body_memory_CONFIG["endpoint_gap"]:
            trial["rejections"].append("endpoint_gap")
        if sh != shot(info[later]["start"]):
            trial["rejections"].append("shot_boundary")
        if not any(
            (
                any((s["shot"] == sh for s in z["a"]))
                and any((s["shot"] == sh for s in z["b"]))
                for z in trial["sam_support"]
            )
        ):
            trial["rejections"].append("no_same_shot_sam_support")
        p = max(entities[earlier]["observations"], key=lambda i: aa[i]["frame"])
        q = min(entities[later]["observations"], key=lambda i: aa[i]["frame"])
        (bx, by) = (raw[p]["detection"]["box"], raw[q]["detection"]["box"])
        scale = max(1.0, ia["height95"], ib["height95"])
        dist = (
            math.hypot(
                (bx[0] + bx[2] - by[0] - by[2]) / 2, (bx[1] + bx[3] - by[1] - by[3]) / 2
            )
            / scale
        )
        trial.update(
            endpoint_observations=[p, q], spatial_distance=dist, scale_height=scale
        )
        if dist > body_memory_CONFIG["endpoint_distance"]:
            trial["rejections"].append("spatial_gap")
        best = None
        for wa, wb in itertools.product(memories[a], memories[b]):
            if wa["shot"] != sh or wb["shot"] != sh:
                continue
            va = np.stack([vectors[i] for i in wa["ids"]])
            vb = np.stack([vectors[i] for i in wb["ids"]])
            sim = va @ vb.T
            minimum_frame = float(
                min(np.median(sim, axis=0).min(), np.median(sim, axis=1).min())
            )
            score = (
                float(np.median(sim))
                if body_memory_CONFIG["memory_reducer"] == "median"
                else minimum_frame
            )
            ev = dict(
                score=score,
                median=float(np.median(sim)),
                minimum_frame_median=minimum_frame,
                a=wa,
                b=wb,
                row_medians=np.median(sim, axis=1).tolist(),
                column_medians=np.median(sim, axis=0).tolist(),
            )
            if best is None or score > best["score"]:
                best = ev
        trial["appearance_memory"] = best
        if best is None:
            trial["rejections"].append("insufficient_real_mask_memory")
        elif best["score"] < body_memory_CONFIG["body_strong"]:
            trial["rejections"].append("appearance_memory_not_strong")
    neighbours = defaultdict(list)
    for key, tv in candidates.items():
        if any((r != "appearance_memory_not_strong" for r in tv["rejections"])):
            continue
        if tv.get("appearance_memory") is None:
            continue
        for e in key:
            neighbours[e].append((tv["appearance_memory"]["score"], key))
    for key, tv in candidates.items():
        if tv["rejections"]:
            continue
        margins = []
        for e in key:
            others = [s for (s, k) in neighbours[e] if k != key]
            margin = tv["appearance_memory"]["score"] - max(others) if others else 1.0
            margins.append(margin)
        tv["margins"] = margins
        if min(margins) < body_memory_CONFIG["unique_margin"]:
            tv["rejections"].append("ambiguous_competing_memory")
    groups = {e: {e} for e in entities}
    merged = []
    for key, tv in sorted(
        candidates.items(),
        key=lambda kv: -(kv[1].get("appearance_memory") or {}).get("score", -1),
    ):
        if tv["rejections"]:
            continue
        (a, b) = key
        ga = next((i for (i, g) in groups.items() if a in g))
        gb = next((i for (i, g) in groups.items() if b in g))
        if ga == gb:
            continue
        cross = list(itertools.product(groups[ga], groups[gb]))
        conflict = any(
            (
                veto[tuple(sorted((x, y)))]
                or set(info[x]["frames"]) & set(info[y]["frames"])
                for (x, y) in cross
            )
        )
        if conflict:
            tv["rejections"].append("merged_group_veto")
            continue
        merged.append(
            dict(
                source_entities=sorted(groups[ga] | groups[gb]),
                candidate=[a, b],
                score=tv["appearance_memory"]["score"],
            )
        )
        groups[ga] |= groups.pop(gb)
        tv["accepted"] = True
    oldnew = {}
    output = copy.deepcopy(base)
    newentities = []
    for new_id, old in enumerate(sorted(groups.values(), key=min)):
        oo = sorted((i for e in old for i in entities[e]["observations"]))
        gn = sorted((i for e in old for i in entities[e].get("graph_nodes", [])))
        newentities.append(
            dict(
                id=new_id,
                observations=oo,
                graph_nodes=gn,
                source_g6_entities=sorted(old),
                origin="body_memory_association",
                secondary_observations=[],
            )
        )
        oldnew.update({e: new_id for e in old})
    output.update(
        entities=newentities,
        count=len(newentities),
        body_observation_to_entity={i: oldnew[e] for (i, e) in owner.items()},
        face_node_to_entities={
            k: sorted({oldnew[e] for e in es})
            for (k, es) in base["face_node_to_entities"].items()
        },
        secondary_observation_to_entity={
            i: oldnew[e] for (i, e) in base["secondary_observation_to_entity"].items()
        },
    )
    for e in newentities:
        e["secondary_observations"] = [
            i
            for (i, v) in output["secondary_observation_to_entity"].items()
            if v == e["id"]
        ]
    output["memory_association"] = dict(
        config=body_memory_CONFIG,
        source_g6_count=base["count"],
        merges=merged,
        old_to_new_entity=oldnew,
    )
    output["graph_summary"] = dict(
        base["graph_summary"],
        post_association="sam_supported_real_body_memory",
        memory_merges=len(merged),
    )
    detail = copy.deepcopy(detail)
    detail["memory_association"] = dict(
        config=body_memory_CONFIG,
        support=support_all,
        candidates=list(candidates.values()),
        merges=merged,
        old_to_new_entity=oldnew,
    )
    assert set(output["body_observation_to_entity"]) == set(owner)
    assert sum((len(e["observations"]) for e in newentities)) == len(owner)
    for v in detail["vetoes"]:
        (x, y) = (node_e[v["a"]], node_e[v["b"]])
        if x != y:
            assert oldnew[x] != oldnew[y], ("veto bypass", v)
    for trow in detail["same_frame_relations"]:
        if trow["kind"].startswith("distinct"):
            assert (
                output["body_observation_to_entity"][str(trow["a"])]
                != output["body_observation_to_entity"][str(trow["b"])]
            )
    return (output, detail)


def head(o):
    kp = np.asarray(o["keypoints"])[:3]
    return kp[kp[:, 2] >= 0.5, :2]


def anchors(points, box):
    (x, y, X, Y) = box
    return (
        len(points) >= 2
        and sum((x <= p[0] <= X and y <= p[1] <= Y for p in points)) >= 2
    )


def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def rebuild(raw, regions, fgraph, pairs, cuts, grouping, meta):
    lookup = {tuple(sorted((q["a"], q["b"]))): q for q in pairs["pairs"]}
    node = {n["node"]: n for n in regions}
    gfaces = {i: set(group) for (i, group) in enumerate(fgraph["groups"])}
    facegroup = fgraph["node_to_person"]
    fframes = {
        g: {node[k]["frame"] for (k, v) in facegroup.items() if v == g} for g in gfaces
    }
    assert all(("frame" in row for row in raw))
    ranges = defaultdict(list)
    for gi, g in enumerate(grouping["groups"]):
        bypid = defaultdict(list)
        for i in g["obs"]:
            o = meta["observations"][i]
            bypid[o["person_id"]].append(o["frame"])
        for pid, fs in bypid.items():
            ranges[str(pid)].append([max(fs), gi])
    ranges = {k: sorted(v) for (k, v) in ranges.items()}
    group_count = grouping["count"]
    byframe = defaultdict(list)
    for n in regions:
        byframe[n["frame"]].append(n)
    obs = []
    bygroup = defaultdict(list)
    allanchors = defaultdict(list)
    for oi, o in enumerate(raw):
        rr = ranges[str(o["person_id"])]
        gi = rr[min(bisect_left([z[0] for z in rr], o["frame"]), len(rr) - 1)][1]
        pts = head(o)
        hits = [n for n in byframe[o["frame"]] if anchors(pts, n["face_box"])]
        n = hits[0] if len(hits) == 1 else None
        fg = facegroup[n["node"]] if n else None
        rec = dict(
            index=oi,
            frame=o["frame"],
            pid=o["person_id"],
            group=gi,
            face_node=n["node"] if n else None,
            face_group=fg,
            head=pts.tolist(),
        )
        obs.append(rec)
        bygroup[gi].append(oi)
        if fg is not None:
            allanchors[fg].append(oi)
    proposals = defaultdict(list)
    votes = defaultdict(set)
    for o in obs:
        pts = np.asarray(o["head"])
        for n in byframe[o["frame"]]:
            if anchors(pts, n["face_box"]):
                fg = facegroup[n["node"]]
                votes[o["group"], fg].add(o["frame"])
                bb = n["face_box"]
                ctr = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
                dist = float(
                    np.linalg.norm(np.median(pts, axis=0) - ctr) / max(1, bb[3] - bb[1])
                )
                proposals[o["frame"]].append((o["index"], n["node"], fg, dist))
        o["face_node"] = None
        o["face_group"] = None
    ownership_ties = []
    for f, pp in proposals.items():
        used_body = set()
        used_face = set()
        for oi, k, fg, dist in sorted(
            pp,
            key=lambda z: (-len(votes[obs[z[0]]["group"], z[2]]), z[3], z[0], z[1]),
        ):
            if oi in used_body or k in used_face:
                ownership_ties.append(dict(frame=f, observation=oi, face_node=k))
                continue
            obs[oi]["face_node"] = k
            obs[oi]["face_group"] = fg
            used_body.add(oi)
            used_face.add(k)
    conflicts = {}
    conflict_evidence = []
    for a, b in itertools.combinations(gfaces, 2):
        co = bool(fframes[a] & fframes[b])
        qs = [lookup[tuple(sorted((i, j)))] for i in gfaces[a] for j in gfaces[b]]
        face = [q["video_face_cos"] for q in qs if q["video_face_cos"] is not None]
        h = [q["head"] for q in qs]
        f = float(np.median(face)) if face else None
        hh = float(np.median(h))
        different = co or (f is not None and f < 0.3 and (hh < 0.65))
        conflicts[a, b] = different
        if different:
            conflict_evidence.append(dict(a=a, b=b, cooccur=co, face=f, head=hh))

    def conflict(a, b):
        return False if a == b else conflicts[tuple(sorted((a, b)))]

    strands = []
    assign = {}
    local_ambiguities = []
    for gi, ids in sorted(bygroup.items()):
        counts = defaultdict(set)
        for oi in ids:
            o = obs[oi]
            if o["face_group"] is not None:
                counts[o["face_group"]].add(o["frame"])
        strong = [f for (f, fs) in counts.items() if len(fs) >= 3]
        clusters = []
        for f in sorted(strong, key=lambda f: (-len(counts[f]), f)):
            target = next(
                (c for c in clusters if all((not conflict(f, h) for h in c))), None
            )
            if target is None:
                clusters.append({f})
            else:
                target.add(f)
        if not clusters:
            clusters = [set()]
        start = len(strands)
        for cc in clusters:
            strands.append(
                dict(
                    id=len(strands),
                    group=gi,
                    faces=sorted(cc),
                    observations=[],
                    strong_anchor_frames={str(f): len(counts[f]) for f in cc},
                )
            )
        direct = {f: start + i for (i, cc) in enumerate(clusters) for f in cc}
        anchored = [oi for oi in ids if obs[oi]["face_group"] in direct]
        for oi in ids:
            o = obs[oi]
            fg = o["face_group"]
            if fg in direct:
                choice = direct[fg]
                possible = [choice]
                method = "head_anchor"
            elif len(clusters) == 1:
                choice = start
                possible = [choice]
                method = "body_prior"
            else:
                samepid = [j for j in anchored if obs[j]["pid"] == o["pid"]]
                shot = bisect_left(cuts, o["frame"] + 1)
                same = [
                    j for j in samepid if bisect_left(cuts, obs[j]["frame"] + 1) == shot
                ]
                candidates = same or samepid or anchored
                nearest = min(
                    candidates,
                    key=lambda j: (abs(obs[j]["frame"] - o["frame"]), obs[j]["frame"]),
                )
                choice = direct[obs[nearest]["face_group"]]
                possible = sorted(
                    set((direct[obs[j]["face_group"]] for j in candidates))
                )
                method = "nearest_body_continuity"
                if len(possible) > 1:
                    local_ambiguities.append(
                        dict(observation=oi, chosen=choice, candidates=possible)
                    )
            assign[oi] = choice
            strands[choice]["observations"].append(oi)
    parent = list(range(len(strands)))
    members = {i: {i} for i in parent}
    merges = []
    blocked = []

    def independent_body_conflict(a, b):
        aa = defaultdict(list)
        bb = defaultdict(list)
        for si in a:
            for oi in strands[si]["observations"]:
                aa[obs[oi]["frame"]].append(oi)
        for si in b:
            for oi in strands[si]["observations"]:
                bb[obs[oi]["frame"]].append(oi)
        evidence = []
        for f in aa.keys() & bb.keys():
            for i in aa[f]:
                for j in bb[f]:
                    (x, y) = (obs[i], obs[j])
                    if (
                        x["face_node"]
                        and y["face_node"]
                        and (x["face_node"] != y["face_node"])
                    ):
                        evidence.append(f)
                        continue
                    ka = np.asarray(raw[i]["keypoints"])
                    kb = np.asarray(raw[j]["keypoints"])
                    ok = (ka[:, 2] >= 0.3) & (kb[:, 2] >= 0.3)
                    boxx = raw[i]["box"]
                    boxy = raw[j]["box"]
                    scale = max(1, min(boxx[3] - boxx[1], boxy[3] - boxy[1]))
                    dd = np.linalg.norm(ka[ok, :2] - kb[ok, :2], axis=1) / scale
                    inter = max(0, min(boxx[2], boxy[2]) - max(boxx[0], boxy[0])) * max(
                        0, min(boxx[3], boxy[3]) - max(boxx[1], boxy[1])
                    )
                    small = max(
                        1,
                        min(
                            (boxx[2] - boxx[0]) * (boxx[3] - boxx[1]),
                            (boxy[2] - boxy[0]) * (boxy[3] - boxy[1]),
                        ),
                    )
                    duplicate = (
                        len(dd) >= 3
                        and float(np.median(dd)) <= 0.035
                        and (float(max(dd)) <= 0.07)
                        and (inter / small >= 0.8)
                    )
                    if not duplicate:
                        evidence.append(f)
        return sorted(set(evidence))

    for i, j in itertools.combinations(range(len(strands)), 2):
        shared = set(strands[i]["faces"]) & set(strands[j]["faces"])
        if not shared:
            continue
        (a, b) = (root(parent, i), root(parent, j))
        if a == b:
            continue
        af = {f for k in members[a] for f in strands[k]["faces"]}
        bf = {f for k in members[b] for f in strands[k]["faces"]}
        badface = any((conflict(f, g) for f in af for g in bf))
        badframes = independent_body_conflict(members[a], members[b])
        if badface or len(badframes) >= 3:
            blocked.append(
                dict(a=i, b=j, face_conflict=badface, body_conflict_frames=badframes)
            )
            continue
        parent[b] = a
        members[a] |= members[b]
        merges.append(dict(a=i, b=j, shared_face_groups=sorted(shared)))
    grouped = defaultdict(list)
    for i in range(len(parent)):
        grouped[root(parent, i)].append(i)
    entities = []
    strand_entity = {}
    for si in grouped.values():
        ei = len(entities)
        oo = [oi for k in si for oi in strands[k]["observations"]]
        faces = sorted({f for k in si for f in strands[k]["faces"]})
        entities.append(
            dict(
                id=ei,
                strands=si,
                observations=sorted(oo),
                face_groups=faces,
                origin="body_backbone",
            )
        )
        for k in si:
            strand_entity[k] = ei
    represented = {f for e in entities for f in e["face_groups"]}
    face_only = []
    weak = []
    unresolved_face_candidates = {}
    body_byframe = defaultdict(list)
    for oi, o in enumerate(raw):
        body_byframe[o["frame"]].append(oi)
    for f in gfaces:
        if f in represented:
            continue
        outside = set()
        candidates = set()
        for k, fg in facegroup.items():
            if fg != f:
                continue
            n = node[k]
            b = n["face_box"]
            cx = (b[0] + b[2]) / 2
            cy = (b[1] + b[3]) / 2
            covers = [
                oi
                for oi in body_byframe[n["frame"]]
                if raw[oi]["box"][0] <= cx <= raw[oi]["box"][2]
                and raw[oi]["box"][1] <= cy <= raw[oi]["box"][3]
            ]
            if not covers:
                outside.add(n["frame"])
            candidates.update((strand_entity[assign[oi]] for oi in covers))
        if len(outside) >= 3:
            ei = len(entities)
            entities.append(
                dict(
                    id=ei,
                    strands=[],
                    observations=[],
                    face_groups=[f],
                    origin="face_only",
                )
            )
            face_only.append(f)
        else:
            weak.append(f)
            unresolved_face_candidates[f] = sorted(candidates)
    mapping = {str(oi): strand_entity[si] for (oi, si) in assign.items()}
    face_entities = defaultdict(set)
    for e in entities:
        for f in e["face_groups"]:
            face_entities[f].add(e["id"])
    nm = {k: sorted(face_entities.get(f, [])) for (k, f) in facegroup.items()}
    for k, f in facegroup.items():
        if f in unresolved_face_candidates:
            nm[k] = unresolved_face_candidates[f]
    exact_face_nodes = set()
    for o in obs:
        if o["face_node"] is not None:
            assert o["face_node"] not in exact_face_nodes
            exact_face_nodes.add(o["face_node"])
            nm[o["face_node"]] = [mapping[str(o["index"])]]
    assert len(mapping) == len(raw) and sum(
        (len(e["observations"]) for e in entities)
    ) == len(raw)
    result = dict(
        count=len(entities),
        group_count=group_count,
        entities=entities,
        body_observation_to_entity=mapping,
        face_node_to_entities=nm,
        strands=strands,
        body_anchors=obs,
        conflicts=conflict_evidence,
        merges=merges,
        blocked_merges=blocked,
        ambiguous_body_assignments=local_ambiguities,
        face_only_groups=face_only,
        brief_face_hypotheses=weak,
        body_observations_preserved=len(raw),
        reference_used_for_grouping=False,
        target_count_used=False,
    )
    result.update(
        exclusive_face_ownership=True,
        discarded_competing_ownership=ownership_ties,
        unresolved_face_candidates=unresolved_face_candidates,
        uncertain_face_nodes=[
            k
            for (k, f) in facegroup.items()
            if f in unresolved_face_candidates and k not in exact_face_nodes
        ],
        exact_face_nodes=sorted(exact_face_nodes),
    )
    return result


def body_regions_area(b):
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


from evaluation.ops import intersection_area as inter


def dup(a, b):
    ka = np.asarray(a["keypoints"])
    kb = np.asarray(b["keypoints"])
    ok = (ka[:, 2] >= 0.5) & (kb[:, 2] >= 0.5)
    x = a["box"]
    y = b["box"]
    scale = max(1, min(x[3] - x[1], y[3] - y[1]))
    ds = np.linalg.norm(ka[ok, :2] - kb[ok, :2], axis=1) / scale
    return (
        len(ds) >= 3
        and np.median(ds) <= 0.035
        and (max(ds) <= 0.07)
        and (inter(x, y) / min(body_regions_area(x), body_regions_area(y)) >= 0.8)
    )


def body_regions_support(bits, k, ids=None):
    ids = np.arange(len(k)) if ids is None else np.array(ids)
    ids = ids[k[ids, 2] >= 0.5]
    (h, w) = bits.shape
    pts = k[ids, :2].round().astype(int)
    valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    ids = ids[valid]
    pts = pts[valid]
    return (len(ids), float(bits[pts[:, 1], pts[:, 0]].mean()) if len(ids) else 0)


def body_regions_face_support(bits, b):
    (h, w) = bits.shape
    (x, y, X, Y) = (
        max(0, int(b[0])),
        max(0, int(b[1])),
        min(w, math.ceil(b[2])),
        min(h, math.ceil(b[3])),
    )
    return float(bits[y:Y, x:X].mean()) if X > x and Y > y else 0


def prepare(base, led, formal, source, initial_dir, output):
    import cv2

    root = Path(initial_dir)
    D = Path(output)
    D.mkdir(parents=True, exist_ok=False)
    cid = "current"
    byframe = defaultdict(list)
    faces = defaultdict(list)
    for n in source["regions"]:
        faces[n["frame"]].append(n)
    for x in led["observation_ledger"]:
        if x["role"] not in ["primary", "unconfirmed_secondary"]:
            continue
        oi = x["body_observation_index"]
        oid = oi if oi is not None else f"S:{x['frame']}:{x['source_index']}"
        byframe[x["frame"]].append(
            dict(observation_id=oid, original=x, **x["detection"])
        )
    rows = []
    records = []
    conflicts = []
    counters = Counter()
    dimensions = None
    for frame, items in sorted(byframe.items()):
        fs = []
        for n in faces[frame]:
            if all(
                (
                    inter(n["face_box"], z["face_box"])
                    / max(
                        1,
                        body_regions_area(n["face_box"])
                        + body_regions_area(z["face_box"])
                        - inter(n["face_box"], z["face_box"]),
                    )
                    < 0.5
                    for z in fs
                )
            ):
                fs.append(n)
        kp = [np.asarray(o["keypoints"]) for o in items]
        duplicates = {
            (i, j): dup(a, b)
            for (i, a) in enumerate(items)
            for (j, b) in enumerate(items)
            if i < j
        }

        def isdup(i, j):
            return i == j or duplicates.get(tuple(sorted((i, j))), False)

        options = [[] for o in items]
        masks = []
        for direction in ["forward", "backward"]:
            path = root / direction / "masks" / f"{frame:05d}.npz"
            if not path.exists():
                counters["missing_mask_frames"] += 1
                continue
            with np.load(path) as z:
                (h, w) = (int(z["shape"][1]), int(z["shape"][2]))
                dimensions = [w, h]
                for mi, mid in enumerate(z["ids"]):
                    bits = np.unpackbits(z["packed"][mi], axis=-1)[:, :w].astype(bool)
                    (ys, xs) = np.nonzero(bits)
                    if not len(xs):
                        continue
                    bb = [
                        int(xs.min()),
                        int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1,
                    ]
                    tolerant = cv2.dilate(
                        bits.astype("uint8"), np.ones((7, 7), np.uint8)
                    ).astype(bool)
                    sup = [body_regions_support(tolerant, k) for k in kp]
                    tors = [
                        body_regions_support(tolerant, k, [5, 6, 11, 12]) for k in kp
                    ]
                    covered = [
                        n
                        for n in fs
                        if body_regions_face_support(bits, n["face_box"]) >= 0.5
                    ]
                    idx = len(masks)
                    masks.append((bits, bb, direction, int(mid)))
                    for i, o in enumerate(items):
                        (nc, sc) = sup[i]
                        if nc < 3 or sc < 0.75:
                            continue
                        if inter(o["box"], bb) / body_regions_area(bb) < 0.5:
                            continue
                        counters["supported_mask_candidates"] += 1
                        own = (
                            base["body_anchors"][o["observation_id"]]["face_node"]
                            if isinstance(o["observation_id"], int)
                            else None
                        )
                        foreign = [n for n in covered if n["node"] != own]
                        if own is not None:
                            ownbox = next(
                                (
                                    n["face_box"]
                                    for n in faces[frame]
                                    if n["node"] == own
                                )
                            )
                            foreign = [
                                n
                                for n in foreign
                                if inter(ownbox, n["face_box"])
                                / min(
                                    body_regions_area(ownbox),
                                    body_regions_area(n["face_box"]),
                                )
                                < 0.5
                            ]
                            if body_regions_face_support(bits, ownbox) < 0.5:
                                continue
                        else:
                            foreign = [
                                n
                                for n in foreign
                                if any(
                                    (
                                        isinstance(t["observation_id"], int)
                                        and base["body_anchors"][t["observation_id"]][
                                            "face_node"
                                        ]
                                        == n["node"]
                                        and (not isdup(i, j))
                                        for (j, t) in enumerate(items)
                                    )
                                )
                            ]
                        rivals = [
                            j
                            for (j, (nt, st)) in enumerate(tors)
                            if j != i
                            and (not isdup(i, j))
                            and (nt >= 3)
                            and (st >= 0.75)
                        ]
                        if len(covered) > 1 or foreign or rivals:
                            counters["mixed_mask_candidates"] += 1
                            continue
                        options[i].append((sc, nc, -body_regions_area(bb), idx))
        packed = {}
        chosen = {}
        for i, o in enumerate(items):
            rec = dict(
                case=cid,
                frame=frame,
                observation_id=o["observation_id"],
                source_box=o["box"],
                source_physical_id=o["original"]["source_physical_id"],
                role=o["original"]["role"],
                candidate_entities=o["original"]["candidate_entities"],
                status="region_unavailable",
            )
            if options[i]:
                (_, _, _, mi) = max(options[i])
                (bits, bb, direction, mid) = masks[mi]
                (x, y, X, Y) = bb
                crop = bits[y:Y, x:X]
                ix = len(packed)
                packed[f"m{ix}"] = np.packbits(crop, axis=-1)
                row = dict(
                    case=cid,
                    frame=frame,
                    observation_id=o["observation_id"],
                    crop_box=bb,
                    mask_index=ix,
                    mask_file=f"masks/{cid}/{frame:05d}.npz",
                    mask_space="crop",
                    mask_shape=list(crop.shape),
                    mask_source=dict(direction=direction, mask_id=mid),
                    role=o["original"]["role"],
                )
                rows.append(row)
                rec.update(status="accepted_region", region=row)
                chosen[i] = (bits, bb)
                counters["accepted_region"] += 1
                counters["bbox_changed"] += int(
                    any((abs(a - b) > 1 for (a, b) in zip(bb, o["box"])))
                )
            else:
                counters["region_unavailable"] += 1
            records.append(rec)
        if packed:
            mp = D / "masks" / cid / f"{frame:05d}.npz"
            mp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(mp, **packed)
        for i, j in itertools.combinations(chosen, 2):
            (a, b) = (items[i], items[j])
            (oa, ob) = (a["observation_id"], b["observation_id"])
            if not isinstance(oa, int) or not isinstance(ob, int):
                continue
            (ea, eb) = (
                base["body_observation_to_entity"][str(oa)],
                base["body_observation_to_entity"][str(ob)],
            )
            if ea != eb or isdup(i, j):
                continue
            (ma, _) = chosen[i]
            (mb, _) = chosen[j]
            ious = float((ma & mb).sum() / max(1, (ma | mb).sum()))
            (ka, kb) = (kp[i], kp[j])
            ok = (ka[:, 2] >= 0.5) & (kb[:, 2] >= 0.5)
            scale = max(1, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
            dist = np.linalg.norm(ka[ok, :2] - kb[ok, :2], axis=1) / scale
            if ious <= 0.1 and len(dist) >= 3 and (np.median(dist) > 0.1):
                conflicts.append(
                    dict(
                        frame=frame,
                        entity=ea,
                        observations=[oa, ob],
                        pids=[
                            base["body_anchors"][oa]["pid"],
                            base["body_anchors"][ob]["pid"],
                        ],
                        mask_iou=ious,
                        joint_distance=float(np.median(dist)),
                    )
                )
    if dimensions is None:
        cap = cv2.VideoCapture(formal["video"])
        try:
            (ok, im) = cap.read()
            if not ok or im is None:
                raise ValueError(f"Cannot establish source dimensions for {cid}")
            dimensions = [int(im.shape[1]), int(im.shape[0])]
            counters["dimensions_from_source_video"] = 1
        finally:
            cap.release()
    result = dict(
        case=cid,
        video=formal["video"],
        width=dimensions[0],
        height=dimensions[1],
        rows=rows,
        observations=records,
        conflicts=conflicts,
        stats=dict(counters),
    )
    return result


CHANNELS = {"head": 0.65, "video_body_cos": 0.65, "video_face_cos": 0.3}


def head_pairs(s, hr, hv):
    groups = {}
    for n in s["regions"]:
        groups.setdefault(n["tracklet"], []).append(n)
    feats = {}
    for tid in groups:
        bytype = []
        for context in [False, True]:
            ids = [
                i
                for (i, x) in enumerate(hr)
                if x["kind"] == "video"
                and x["tracklet"] == tid
                and (x["context"] == context)
            ]
            v = hv[ids].mean(0)
            bytype.append(v / max(np.linalg.norm(v), 1e-09))
        feats[tid] = bytype
    pairs = []
    for i in groups:
        for j in groups:
            if j <= i:
                continue
            fi = {x["frame"] for x in groups[i]}
            fj = {x["frame"] for x in groups[j]}
            pairs.append(
                dict(
                    a=i,
                    b=j,
                    cooccur=len(fi & fj),
                    face=float(feats[i][0] @ feats[j][0]),
                    head=float(feats[i][1] @ feats[j][1]),
                )
            )
    return dict(
        groups={str(k): [x["node"] for x in v] for (k, v) in groups.items()},
        pairs=pairs,
    )


def pool(rr, weights=None):
    v = (
        np.asarray(rr).mean(0)
        if weights is None
        else (np.asarray(rr) * np.asarray(weights)[:, None]).sum(0)
    )
    return v / max(np.linalg.norm(v), 1e-09)


def local_pairs(d, s, m, a):
    idx = {(n["frame"], tuple(n["face_box"])): n["tracklet"] for n in s["regions"]}
    fv = defaultdict(list)
    weights = defaultdict(list)
    bv = defaultdict(list)
    for i, n in enumerate(m["faces"]):
        tid = idx.get((n["frame"], tuple(n["box"])))
        if tid is None:
            continue
        fv[tid].append(a["faces"][i])
        weights[tid].append(n["det"] * min(1, n["px"] / 80))
        o = m["observations"][n["obs_index"]]
        if o.get("face_count") == 1:
            bv[tid].append(a["dino"][n["obs_index"]])
    fp = {k: pool(v, weights[k]) for (k, v) in fv.items()}
    bp = {k: pool(v) for (k, v) in bv.items()}
    for pair in d["pairs"]:
        (i, j) = (pair["a"], pair["b"])
        pair["video_face_cos"] = float(fp[i] @ fp[j]) if i in fp and j in fp else None
        pair["video_body_cos"] = float(bp[i] @ bp[j]) if i in bp and j in bp else None
    d["feature_counts"] = {k: len(v) for (k, v) in fv.items()}
    d["reference_features_used"] = False
    return d


def associate(d, raw, meta, cuts, reciprocal=True):
    ids = list(map(int, d["groups"]))
    pairs = d["pairs"]
    lookup = {tuple(sorted((x["a"], x["b"]))): x for x in pairs}
    evidence = []
    at = {}
    times = {}
    for n in raw["regions"]:
        bb = n["face_box"]
        at.setdefault(n["frame"], {})[n["tracklet"]] = (
            (bb[0] + bb[2]) / 2,
            (bb[1] + bb[3]) / 2,
        )
        times.setdefault(n["tracklet"], []).append(n["frame"])
    motion = {0: (0, 0)}
    valid = {}
    for frame in range(1, max(at, default=0) + 1):
        shared = set(at.get(frame, {})) & set(at.get(frame - 1, {}))
        dv = [
            (
                at[frame][t][0] - at[frame - 1][t][0],
                at[frame][t][1] - at[frame - 1][t][1],
            )
            for t in shared
        ]
        valid[frame] = len(shared) >= 2
        prev = motion[frame - 1]
        motion[frame] = (
            prev[0] + (statistics.median((v[0] for v in dv)) if dv else 0),
            prev[1] + (statistics.median((v[1] for v in dv)) if dv else 0),
        )
    spatial = {}
    for x in pairs:
        if x["cooccur"]:
            spatial[x["a"], x["b"]] = False
            continue
        (i, j) = (x["a"], x["b"])
        if min(times[i]) > min(times[j]):
            (i, j) = (j, i)
        (f, g) = (max(times[i]), min(times[j]))
        crosscut = any((f < c <= g for c in cuts))
        if g <= f:
            ok = False
            distance = None
            coverage = 0
        elif crosscut:
            ok = True
            distance = None
            coverage = None
        else:
            (aa, bb) = (at[f][i], at[g][j])
            dx = (bb[0] - aa[0] - motion[g][0] + motion[f][0]) / meta["width"]
            dy = (bb[1] - aa[1] - motion[g][1] + motion[f][1]) / meta["height"]
            distance = math.hypot(dx, dy)
            coverage = sum((valid.get(t, False) for t in range(f + 1, g + 1))) / (g - f)
            ok = distance <= 0.15 and coverage >= 0.8
        x["motion_check"] = dict(
            crosscut=crosscut, distance=distance, coverage=coverage, passed=ok
        )
        spatial[x["a"], x["b"]] = ok
    for x in pairs:
        if x["cooccur"] or not spatial[x["a"], x["b"]]:
            continue
        supports = []
        for ch, floor in CHANNELS.items():
            sim = x[ch]
            if sim is None or sim < floor:
                continue
            good = True
            for tid in [x["a"], x["b"]] if reciprocal else []:
                others = [
                    q
                    for q in pairs
                    if tid in [q["a"], q["b"]] and q is not x and (q[ch] is not None)
                ]
                if any((q[ch] >= sim for q in others)):
                    good = False
                    break
            if good:
                supports.append(ch)
        if len(supports) >= 2:
            evidence.append(dict(x, support=supports))
    parent = {i: i for i in ids}
    members = {i: {i} for i in ids}
    accepted = []
    rejected = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for x in sorted(
        evidence, key=lambda x: (-len(x["support"]), -x["head"], x["a"], x["b"])
    ):
        (a, b) = (root(x["a"]), root(x["b"]))
        if a == b:
            continue
        cross = [lookup[tuple(sorted((i, j)))] for i in members[a] for j in members[b]]
        ok = all(
            (
                not q["cooccur"]
                and spatial[q["a"], q["b"]]
                and (
                    sum(
                        (
                            q[ch] is not None and q[ch] >= floor
                            for (ch, floor) in CHANNELS.items()
                        )
                    )
                    >= 2
                )
                for q in cross
            )
        )
        if not ok:
            rejected.append(x)
            continue
        parent[b] = a
        members[a] |= members[b]
        accepted.append(x)
    groups = {}
    for i in ids:
        groups.setdefault(root(i), []).append(i)
    groups = list(groups.values())
    node_to_person = {
        n: gi
        for (gi, gg) in enumerate(groups)
        for tid in gg
        for n in d["groups"][str(tid)]
    }
    frames = {n["node"]: n["frame"] for n in raw["regions"]}
    for gi in range(len(groups)):
        ff = [frames[n] for (n, g) in node_to_person.items() if g == gi]
        assert len(ff) == len(set(ff))
    out = dict(
        groups=groups,
        node_to_person=node_to_person,
        accepted_edges=accepted,
        rejected_edges=rejected,
        visible_face_person_estimate=len(groups),
        raw_tracklets=len(ids),
        reference_used=False,
        target_count_used=False,
        physical_count=None,
        reason="Face-supported estimate; original faceless observations require coverage audit",
    )
    return out


from evaluation.detection.native import NativeMasks
from evaluation.detection.native import iou
from evaluation.detection.native import bbox
from evaluation.detection.native import face_support
from evaluation.detection.native import support
from evaluation.detection import ownership as S
from evaluation.detection import ownership as regroup
from evaluation.detection import appearance as torso
