from collections import Counter
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import collections
import cv2
import hashlib
import itertools
import json
import math
import numpy as np
import sys

from evaluation.ops import box_area as area


def track(d, cuts):
    faces = defaultdict(list)
    faces = defaultdict(list)
    nodes = {}
    unsupported = [
        [row["frame"], row["pid"]]
        for row in d["records"]
        if row["state"] != "unique_head" or not row["mask_candidates"]
    ]
    for n in d["face_nodes"]:
        faces[n["frame"]].append(n["box"])
        if not n["mask_candidates"]:
            continue
        key = f"{n['frame']}/{n['face']}"
        assert key not in nodes
        nodes[key] = dict(
            frame=n["frame"],
            face=n["face"],
            box=n["box"],
            sources={(m["direction"], m["mask_id"]) for m in n["mask_candidates"]},
        )
    by_frame = defaultdict(list)
    for k, n in nodes.items():
        by_frame[n["frame"]].append(k)
    edges = []
    uncertain = []
    for frame, aa in by_frame.items():
        if frame + 1 in cuts:
            continue
        bb = by_frame.get(frame + 1, [])
        proposals = []
        for a in aa:
            for b in bb:
                shared = nodes[a]["sources"] & nodes[b]["sources"]
                if shared:
                    dirs = {x[0] for x in shared}
                    proposals.append(
                        dict(
                            a=a,
                            b=b,
                            directions=sorted(dirs),
                            iou=iou(nodes[a]["box"], nodes[b]["box"]),
                        )
                    )
        degA = Counter((e["a"] for e in proposals))
        degB = Counter((e["b"] for e in proposals))
        stable = [
            e
            for e in proposals
            if len(e["directions"]) == 2 and degA[e["a"]] == 1 and (degB[e["b"]] == 1)
        ]

        def center(b):
            return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

        def shifted(b, v):
            return [b[0] + v[0], b[1] + v[1], b[2] + v[0], b[3] + v[1]]

        delta = (
            np.median(
                [
                    center(nodes[e["b"]]["box"]) - center(nodes[e["a"]]["box"])
                    for e in stable
                ],
                axis=0,
            )
            if len(stable) >= 3
            else None
        )
        for e in proposals:
            (a, b) = (e["a"], e["b"])
            prev = (
                [
                    k
                    for k in by_frame.get(frame - 1, [])
                    if len({x[0] for x in nodes[k]["sources"] & nodes[a]["sources"]})
                    == 2
                ]
                if frame not in cuts
                else []
            )
            e["camera_iou"] = (
                iou(shifted(nodes[a]["box"], delta), nodes[b]["box"])
                if delta is not None
                else 0.0
            )
            e["velocity_iou"] = (
                iou(
                    shifted(
                        nodes[a]["box"],
                        center(nodes[a]["box"]) - center(nodes[prev[0]]["box"]),
                    ),
                    nodes[b]["box"],
                )
                if len(prev) == 1
                else 0.0
            )
            nxt = (
                [
                    k
                    for k in by_frame.get(frame + 2, [])
                    if len({x[0] for x in nodes[k]["sources"] & nodes[b]["sources"]})
                    == 2
                ]
                if frame + 2 not in cuts
                else []
            )
            e["reverse_velocity_iou"] = (
                iou(
                    shifted(
                        nodes[b]["box"],
                        center(nodes[b]["box"]) - center(nodes[nxt[0]]["box"]),
                    ),
                    nodes[a]["box"],
                )
                if len(nxt) == 1
                else 0.0
            )
            e["geometry_supported"] = bool(
                max(
                    e["iou"],
                    e["camera_iou"],
                    e["velocity_iou"],
                    e["reverse_velocity_iou"],
                )
                > 0
            )
        feasible = [e for e in proposals if e["geometry_supported"]]
        gateA = Counter((e["a"] for e in feasible))
        gateB = Counter((e["b"] for e in feasible))
        for e in proposals:
            e["accepted"] = (
                e["geometry_supported"] and gateA[e["a"]] == 1 and (gateB[e["b"]] == 1)
            )
            (edges if e["accepted"] else uncertain).append(e)
    parent = {k: k for k in nodes}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for e in edges:
        parent[find(e["b"])] = find(e["a"])
    comps = defaultdict(list)
    for k in nodes:
        comps[find(k)].append(k)
    assert sum(map(len, comps.values())) == len(nodes)
    for cc in comps.values():
        assert len({nodes[k]["frame"] for k in cc}) == len(cc)
    result = dict(
        nodes={k: dict(v, sources=sorted(v["sources"])) for (k, v) in nodes.items()},
        accepted_edges=edges,
        unresolved_edges=uncertain,
        tracklets=list(comps.values()),
        unsupported_source_observations=unsupported,
        missing_face_nodes=sum((len(v) for v in faces.values())) - len(nodes),
    )
    return result


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return x / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x)


def center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def shift(b, d):
    return [b[0] + d[0], b[1] + d[1], b[2] + d[0], b[3] + d[1]]


def bridge(d, cuts):
    nodes = d["nodes"]
    components = d["tracklets"]
    byframe = defaultdict(list)
    for k, n in nodes.items():
        byframe[n["frame"]].append(k)
    sources = {k: {tuple(x) for x in n["sources"]} for (k, n) in nodes.items()}
    ordered = [sorted(cc, key=lambda k: nodes[k]["frame"]) for cc in components]
    starts = defaultdict(list)
    for j, cc in enumerate(ordered):
        starts[nodes[cc[0]]["frame"]].append(j)
    proposals = []
    for i, cc in enumerate(ordered):
        a = cc[-1]
        f = nodes[a]["frame"]
        if any((f < c <= f + 2 for c in cuts)):
            continue
        for j in starts.get(f + 2, []):
            b = ordered[j][0]
            shared = sources[a] & sources[b]
            if i == j or len({x[0] for x in shared}) != 2:
                continue
            if any((shared & sources[k] for k in byframe.get(f + 1, []))):
                continue
            raw = iou(nodes[a]["box"], nodes[b]["box"])
            forward = reverse = 0.0
            if len(cc) > 1 and nodes[cc[-2]]["frame"] == f - 1:
                forward = iou(
                    shift(
                        nodes[a]["box"],
                        2 * (center(nodes[a]["box"]) - center(nodes[cc[-2]]["box"])),
                    ),
                    nodes[b]["box"],
                )
            target = ordered[j]
            if len(target) > 1 and nodes[target[1]]["frame"] == f + 3:
                reverse = iou(
                    shift(
                        nodes[b]["box"],
                        2 * (center(nodes[b]["box"]) - center(nodes[target[1]]["box"])),
                    ),
                    nodes[a]["box"],
                )
            if max(raw, forward, reverse) <= 0:
                continue
            proposals.append(
                dict(
                    a=a,
                    b=b,
                    left=i,
                    right=j,
                    raw_iou=raw,
                    forward_iou=float(forward),
                    reverse_iou=float(reverse),
                )
            )
    left = Counter((e["left"] for e in proposals))
    right = Counter((e["right"] for e in proposals))
    parent = list(range(len(components)))
    frames = {i: {nodes[k]["frame"] for k in cc} for (i, cc) in enumerate(components)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    accepted = []
    deferred = []
    for e in sorted(proposals, key=lambda e: (nodes[e["a"]]["frame"], e["a"], e["b"])):
        (x, y) = (find(e["left"]), find(e["right"]))
        if (
            left[e["left"]] != 1
            or right[e["right"]] != 1
            or x == y
            or frames[x] & frames[y]
        ):
            deferred.append(e)
            continue
        parent[y] = x
        frames[x] |= frames[y]
        accepted.append(e)
    merged = defaultdict(list)
    for i, cc in enumerate(components):
        merged[find(i)].extend(cc)
    assert sum(map(len, merged.values())) == len(nodes)
    for cc in merged.values():
        assert len(cc) == len({nodes[k]["frame"] for k in cc})
    d["tracklets"] = list(merged.values())
    d["one_missing_frame_bridges"] = accepted
    d["deferred_gap_bridges"] = deferred
    d["physical_count"] = None
    return d


from evaluation.models import full_precision

POLICY = dict(
    reciprocal_iou=0.6,
    reciprocal_margin=0.2,
    face_coverage=0.5,
    minimum_face_anchors=3,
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
    for f in range(nf):
        fm = nat.load("forward", f)
        bm = nat.load("backward", f)
        owned = {}
        frameev = []
        for a, m in fm.items():
            rank = sorted(
                [(face_evidence_iou(m, n), b) for (b, n) in bm.items()], reverse=True
            )
            if not rank:
                continue
            (score, b) = rank[0]
            rev = sorted(
                [(face_evidence_iou(bm[b], n), k) for (k, n) in fm.items()],
                reverse=True,
            )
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
                    [(face_evidence_iou(prev, c), j) for (j, c, _) in components],
                    reverse=True,
                )
                if rank2 and rank2[0][0] >= 0.2:
                    selected = next((x for x in components if x[0] == rank2[0][1]))
                    ratio = selected[1].sum() / max(1, prev.sum())
                    if not 0.25 <= ratio <= 4:
                        selected = None
                    else:
                        kind = "adjacent_observed_component"
            if selected is None:
                continue
            (j, component, ff) = selected
            if f - 1 in paths[key]:
                prev = paths[key][f - 1]["_mask"]
                agreement = face_evidence_iou(prev, component)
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
            score = face_evidence_iou(fm[a], bm[b])
            alt = max(
                [face_evidence_iou(fm[a], m) for (k, m) in bm.items() if k != b] or [0]
            )
            rev = max(
                [face_evidence_iou(bm[b], m) for (k, m) in fm.items() if k != a] or [0]
            )
            if score < 0.6 or min(score - alt, score - rev) < 0.2:
                break
            mask = fm[a] & bm[b]
            (num, lab, stats, _) = cv2.connectedComponentsWithStats(
                mask.astype("uint8")
            )
            prev = track[f + 1]["_mask"]
            rank = sorted(
                [
                    (face_evidence_iou(prev, lab == j), j)
                    for j in range(1, num)
                    if stats[j, 4] >= 16
                ],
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


FACE_SCOPE_POLICY = dict(
    samples_per_entity=8,
    face_seconds=0.5,
    minimum_face_samples=4,
    minimum_source_side=8,
    normalized_face_side=64,
    laplacian_variance=100.0,
    clear_sample_fraction=0.75,
    minimum_contrast=8.0,
)


def eligible_entities(result):
    original = {e["id"]: False for e in result["entities"]}
    for r in result["scope_candidate"]["entity_shots"]:
        original[r["entity"]] |= bool(r["original_counted"])
    return {
        e["id"] for e in result["entities"] if not e["counted"] and original[e["id"]]
    }


def extract_scope(graph, details, regions, entities):
    obs = {o["observation_id"]: o for o in regions["observations"]}
    anchors = {a["index"]: a for a in graph["body_anchors"]}
    faces = details.get("face_nodes", {})
    claims = defaultdict(set)
    for e in entities["entities"]:
        for i in e["observations"]:
            node = anchors[i].get("face_node")
            if node is not None:
                claims[node].add(e["id"])
    eligible = eligible_entities(entities)
    rows = []
    requests = defaultdict(list)
    fps = float(entities["batch_receipt"]["source_fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid source fps")
    for e in entities["entities"]:
        if e["id"] not in eligible:
            continue
        owned = {}
        for i in e["observations"]:
            fn = anchors[i].get("face_node")
            node = faces.get(fn)
            if (
                node is None
                or claims[fn] != {e["id"]}
                or node["frame"] != obs[i]["frame"]
            ):
                continue
            b = node["face_box"]
            if (
                len(b) != 4
                or not all((math.isfinite(x) for x in b))
                or min(b[2] - b[0], b[3] - b[1])
                < FACE_SCOPE_POLICY["minimum_source_side"]
            ):
                continue
            owned[node["frame"]] = dict(
                frame=node["frame"], face_node=fn, observation=i, box=b
            )
        fs = sorted(owned)
        n = min(FACE_SCOPE_POLICY["samples_per_entity"], len(fs))
        indices = (
            sorted(set((round(j * (len(fs) - 1) / (n - 1)) for j in range(n))))
            if n > 1
            else [0] if n else []
        )
        row = dict(
            entity=e["id"],
            owned_face_frames=len(fs),
            owned_face_seconds=len(fs) / fps,
            samples=[],
        )
        rows.append(row)
        for idx in indices:
            requests[fs[idx]].append((row, owned[fs[idx]]))
    cap = cv2.VideoCapture(regions["video"])
    try:
        for frame, rs in sorted(requests.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            (ok, image) = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to decode source frame {frame}")
            (H, W) = image.shape[:2]
            if (H, W) != (regions["height"], regions["width"]):
                raise ValueError("Source dimensions changed")
            for row, f in rs:
                (x1, y1, x2, y2) = map(lambda x: int(round(x)), f["box"])
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(W, x2)
                y2 = min(H, y2)
                if min(x2 - x1, y2 - y1) < FACE_SCOPE_POLICY["minimum_source_side"]:
                    row["samples"].append(
                        dict(**f, valid=False, reason="clipped_face_too_small")
                    )
                    continue
                gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                norm = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                row["samples"].append(
                    dict(
                        **f,
                        valid=True,
                        crop_box=[x1, y1, x2, y2],
                        lap64=float(cv2.Laplacian(norm, cv2.CV_64F).var()),
                        contrast64=float(norm.std()),
                        inner_lap64=float(
                            cv2.Laplacian(norm[6:-6, 6:-6], cv2.CV_64F).var()
                        ),
                        source_pixel_sha256=hashlib.sha256(
                            image[y1:y2, x1:x2].tobytes()
                        ).hexdigest(),
                    )
                )
    finally:
        cap.release()
    return dict(
        schema="owned_face_quality",
        policy=FACE_SCOPE_POLICY,
        video_sha256=regions["video_sha256"],
        fps=fps,
        entities=rows,
    )


def apply(entities, evidence, variant="clarity"):
    if variant not in ["duration_only", "clarity"]:
        raise ValueError(variant)
    if evidence["policy"] != FACE_SCOPE_POLICY:
        raise ValueError("Feature policy mismatch")
    if evidence["video_sha256"] != entities["video_sha256"]:
        raise ValueError("Video mismatch")
    result = deepcopy(entities)
    eligible = eligible_entities(entities)
    byid = {e["id"]: e for e in result["entities"]}
    decisions = []
    for row in evidence["entities"]:
        samples = [s for s in row["samples"] if s["valid"]]
        clear = [
            s
            for s in samples
            if s["lap64"] >= FACE_SCOPE_POLICY["laplacian_variance"]
            and s["contrast64"] >= FACE_SCOPE_POLICY["minimum_contrast"]
        ]
        duration_ok = (
            row["owned_face_seconds"] >= FACE_SCOPE_POLICY["face_seconds"]
            and len(samples) >= FACE_SCOPE_POLICY["minimum_face_samples"]
        )
        quality_ok = len(clear) >= math.ceil(
            FACE_SCOPE_POLICY["clear_sample_fraction"] * len(samples)
        )
        restore = (
            row["entity"] in eligible
            and duration_ok
            and (quality_ok or variant == "duration_only")
        )
        decisions.append(
            dict(
                entity=row["entity"],
                owned_face_frames=row["owned_face_frames"],
                owned_face_seconds=row["owned_face_seconds"],
                samples=len(samples),
                clear_samples=len(clear),
                duration_ok=duration_ok,
                quality_ok=quality_ok,
                restored=restore,
            )
        )
        if restore:
            ent = byid[row["entity"]]
            ent["counted"] = True
            ent["scope_candidate_status"] = "retained_sustained_face_evidence"
    result.update(
        version="face-scope-" + variant,
        count=sum((bool(e["counted"]) for e in result["entities"])),
        face_scope=dict(
            variant=variant,
            policy=FACE_SCOPE_POLICY,
            decisions=decisions,
            restored_entities=[r["entity"] for r in decisions if r["restored"]],
            input_count=entities["count"],
            limitation="Sharpness is a development-set quality proxy, not semantic role or identity truth. Prior exclusions and physical grouping remain unchanged.",
        ),
        target_count_used=False,
        reference_used=False,
        labels_used=False,
        formal_replaced=False,
    )
    result["N_main"] = result["count"]
    assert result["count"] >= entities["count"]
    for before, after in zip(entities["entities"], result["entities"]):
        for key in ["id", "observations", "secondary_observations"]:
            assert before.get(key) == after.get(key)
    assert result["N_all"] == entities["N_all"]
    return result


def regions(local, tracks, initial):
    faces = {(n["frame"], n["face"]): n for n in local["face_nodes"]}
    components = {
        key: i for (i, group) in enumerate(tracks["tracklets"]) for key in group
    }
    selected = []
    for key, node in tracks["nodes"].items():
        face = faces[node["frame"], node["face"]]
        (_, mask) = max(
            enumerate(face["mask_candidates"]),
            key=lambda pair: (pair[1]["face_support"], pair[1]["area"], pair[0]),
        )
        selected.append(
            dict(
                node=key,
                frame=node["frame"],
                face_box=node["box"],
                tracklet=components[key],
                mask_source=mask,
            )
        )
    root = Path(initial)
    observed = json.loads((root / "candidate_observations.json").read_text())
    ledger = json.loads((root / "pose.json").read_text())["tracks"]["detection_ledger"]
    index = {
        (r["frame"], r["physical_id"], r["source_index"]): r["detection"]
        for r in ledger
        if r["status"] == "canonical"
    }
    raw = []
    for person in observed["persons"]:
        for frame, choice in person["selected_observations"].items():
            detection = index[int(frame), choice["pose_id"], choice["source_index"]]
            raw.append(
                (
                    int(frame),
                    dict(
                        detection,
                        pid=person["person_id"],
                        person_id=person["person_id"],
                    ),
                )
            )
    raw.sort(key=lambda row: row[0])
    return dict(regions=selected, source_observations=[row for (_, row) in raw])


def crop(image, box, context):
    (x, y, right, bottom) = box
    (width, height) = (right - x, bottom - y)
    (h, w) = image.shape[:2]
    if context:
        x -= 0.3 * width
        right += 0.3 * width
        y -= 0.6 * height
        bottom += 0.15 * height
    selected = image[
        max(0, int(y)) : min(h, int(bottom) + 1),
        max(0, int(x)) : min(w, int(right) + 1),
    ].copy()
    if not selected.size:
        raise ValueError("Empty observed head crop")
    return selected


@full_precision
def extract_heads(video, spec, encoder, output):
    import cv2

    groups = {}
    for region in spec["regions"]:
        groups.setdefault(region["tracklet"], []).append(region)
    chosen = []
    for rows in groups.values():
        rows.sort(key=lambda row: row["frame"])
        chosen.extend(
            (
                rows[i]
                for i in sorted(set((round(q * (len(rows) - 1) / 4) for q in range(5))))
            )
        )
    by_frame = {}
    for row in chosen:
        by_frame.setdefault(row["frame"], []).append(row)
    (images, records) = ([], [])
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        for frame, rows in sorted(by_frame.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            (ok, image) = cap.read()
            if not ok:
                raise ValueError("Head evidence decode failed")
            for row in rows:
                for context in (False, True):
                    images.append(crop(image, row["face_box"], context))
                    records.append(
                        dict(
                            kind="video",
                            node=row["node"],
                            tracklet=row["tracklet"],
                            frame=frame,
                            context=context,
                            box=row["face_box"],
                        )
                    )
    finally:
        cap.release()
    vectors = (
        encoder.embed(images, batch=24) if images else np.empty((0, 768), np.float32)
    )
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / "head.npz", vectors=vectors)
    (dest / "rows.json").write_text(json.dumps(records, allow_nan=False))
    return (records, vectors)


def pool_tracks(observations, faces, encoder):
    (queries, frame_rows, slots, face_log) = ([], [], [], {})
    for person in observations["persons"]:
        pid = person["person_id"]
        rows = faces[pid]
        (query, pooling) = (None, None)
        if (
            len(rows) >= ops.MIN_FACE_FRAMES
            and max((r["px"] for r in rows)) >= ops.SMALL_FACE_PX
        ):
            embeddings = encoder.embed(
                [r["aligned"] for r in rows], [r["kps"] for r in rows]
            )
            if (
                embeddings.shape != (len(rows), 512)
                or not np.isfinite(embeddings).all()
            ):
                raise ValueError("Invalid face embeddings")
            weights = [r["det"] * min(1, r["px"] / ops.SOFT_FACE_PX) for r in rows]
            (vector, pooling) = ops.weighted_pool(embeddings, weights)
            if vector is not None:
                query = len(queries)
                queries.append(vector)
                for row, embedding in zip(rows, embeddings):
                    frame_rows.append(
                        np.r_[
                            query,
                            row["frame"],
                            row["x_center"],
                            row["px"],
                            row["det"],
                            embedding,
                        ]
                    )
        slots.append(
            dict(
                tids=[pid],
                q_index=query,
                pose_ids=person["pose_ids"],
                frame_positions={
                    f: (b[0] + b[2]) / 2 for (f, b) in person["frames"].items()
                },
                n_face=len(rows),
                face_pooling=pooling,
            )
        )
        face_log[str(pid)] = [
            {k: v for (k, v) in row.items() if k not in ("aligned", "kps")}
            for row in rows
        ]
    return (
        np.stack(queries) if queries else np.empty((0, 512), np.float32),
        np.stack(frame_rows) if frame_rows else np.empty((0, 517), float),
        slots,
        face_log,
    )


@full_precision
def extract_identity(video, observations, detector, encoder, output):
    from evaluation.measurements.face import align_5pt

    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    people = observations["persons"]
    ids = [p["person_id"] for p in people]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate initial person identifiers")
    (wanted, faces, assignments) = ({}, {pid: [] for pid in ids}, [])
    for person in people:
        for frame, box in person["frames"].items():
            if not 0 <= int(frame) < observations["frame_count"]:
                raise ValueError("Observation outside video")
            wanted.setdefault(int(frame), []).append((person["person_id"], box))
    for frame, image in frames(video, expected_count=observations["frame_count"]):
        if frame not in wanted:
            continue
        current = sorted(wanted[frame])
        detections = detector.detect(image)
        pairs = ops.assign_faces_to_persons(
            [d["box"] for d in detections], [b for (_, b) in current]
        )
        assignments.append(
            dict(
                frame=frame,
                persons=[p for (p, _) in current],
                face_boxes=[d["box"] for d in detections],
                assignment=[
                    dict(person_id=current[i][0], face_index=j, containment=float(c))
                    for (i, j, c) in pairs
                ],
            )
        )
        for person_index, face_index, containment in pairs:
            (pid, box) = current[person_index]
            detection = detections[face_index]
            if detection["px"] < ops.FACE_ALIGN_PX:
                continue
            (aligned, points) = align_5pt(image, detection["kps"])
            faces[pid].append(
                dict(
                    aligned=aligned,
                    kps=points,
                    frame=frame,
                    det=detection["det"],
                    px=detection["px"],
                    x_center=(box[0] + box[2]) / 2,
                    face_box=detection["box"],
                    containment=float(containment),
                )
            )
    (queries, frame_rows, slots, face_log) = pool_tracks(observations, faces, encoder)
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        destination / "identity.npz", queries=queries, frames=frame_rows
    )
    records = {
        "meta.json": dict(
            slot_rows=slots,
            video_frame_count=observations["frame_count"],
            frame_h=observations["shape"][0],
            n_merged=len(people),
        ),
        "face_assignments.json": dict(assignments=assignments, faces=face_log),
        "COMPLETE.json": dict(
            schema="video-only-track-face-evidence-v1",
            tracks=len(people),
            measurable_tracks=len(queries),
            reference_identity_used=False,
            target_count_used=False,
        ),
    }
    for name, value in records.items():
        (destination / name).write_text(json.dumps(value, allow_nan=False))
    return records["COMPLETE.json"]


raw_face_visibility_POLICY = dict(
    min_source_side=8.0,
    keypoint_confidence=0.5,
    minimum_nose_eye_points=2,
    padding=0.0,
    owned_face_iou_veto=0.5,
)


def raw_face_visibility_iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return i / max(
        1e-09, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    )


def recover(graph, details, regions, entities, raw, ledger):
    graph = deepcopy(graph)
    details = deepcopy(details)
    anc = {a["index"]: a for a in graph["body_anchors"]}
    obs = {x["observation_id"]: x for x in regions["observations"]}
    detection = {
        x["body_observation_index"]: x["detection"]
        for x in ledger.get("observation_ledger", [])
        if x.get("role") == "primary" and "body_observation_index" in x
    }
    owner = {i: e["id"] for e in entities["entities"] for i in e["observations"]}
    byframe = defaultdict(list)
    for i, e in owner.items():
        byframe[obs[i]["frame"]].append((i, e))
    adopted = []
    rejected = []
    for entry in raw.get("assignments", []):
        f = entry["frame"]
        bodies = byframe.get(f, [])
        edges = defaultdict(list)
        old = []
        for i, e in bodies:
            fn = anc[i].get("face_node")
            node = details.get("face_nodes", {}).get(fn)
            if node and node["frame"] == f:
                old.append(node["face_box"])
        for fi, b in enumerate(entry["face_boxes"]):
            if (
                len(b) != 4
                or not all((math.isfinite(x) for x in b))
                or min(b[2] - b[0], b[3] - b[1])
                < raw_face_visibility_POLICY["min_source_side"]
            ):
                continue
            if any(
                (
                    raw_face_visibility_iou(b, ob)
                    >= raw_face_visibility_POLICY["owned_face_iou_veto"]
                    for ob in old
                )
            ):
                continue
            compatible = []
            for i, e in bodies:
                kp = detection.get(i, {}).get("keypoints", [])
                if len(kp) < 3:
                    continue
                points = [
                    p
                    for p in kp[:3]
                    if len(p) >= 3
                    and p[2] >= raw_face_visibility_POLICY["keypoint_confidence"]
                    and (b[0] <= p[0] <= b[2])
                    and (b[1] <= p[1] <= b[3])
                ]
                if len(points) >= raw_face_visibility_POLICY["minimum_nose_eye_points"]:
                    compatible.append((i, e, points))
            if len({e for (i, e, p) in compatible}) != 1 or len(compatible) != 1:
                if compatible:
                    rejected.append(
                        dict(
                            frame=f,
                            face_index=fi,
                            reason="competing_body_heads",
                            observations=[i for (i, e, p) in compatible],
                        )
                    )
                continue
            (i, e, points) = compatible[0]
            if anc[i].get("face_node") is not None:
                continue
            edges[i].append((fi, b, e, points))
        for i, candidates in edges.items():
            if len(candidates) != 1:
                rejected.append(
                    dict(frame=f, observation=i, reason="multiple_faces_for_body")
                )
                continue
            (fi, b, e, points) = candidates[0]
            fn = f"raw_visibility/{f}/{fi}"
            anc[i]["face_node"] = fn
            details.setdefault("face_nodes", {})[fn] = dict(
                frame=f, face_box=b, visibility_only=True, embedding_available=False
            )
            adopted.append(
                dict(
                    frame=f,
                    observation=i,
                    entity=e,
                    face_index=fi,
                    face_node=fn,
                    box=b,
                    head_points=points,
                    visibility_only=True,
                )
            )
    return (
        graph,
        details,
        dict(
            policy=raw_face_visibility_POLICY,
            recovered=adopted,
            rejected=rejected,
            identity_embeddings_added=0,
            original_person_assignment_used=False,
        ),
    )


SCHEMA = "effective_face_attachments_v1"


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def _file_receipt(receipt, verify_files):
    assert receipt.get("path") and receipt.get(
        "sha256"
    ), "Receipt requires path and SHA256"
    assert len(receipt["sha256"]) == 64, "Invalid SHA256"
    if verify_files:
        assert (
            _hash_file(receipt["path"]) == receipt["sha256"]
        ), "Receipt file hash mismatch"


def resolve(result, graph, details, regions, *, verify_files=False):
    valid = {int(e["id"]) for e in result["entities"]}
    assert len(valid) == len(result["entities"]), "Duplicate current entity IDs"
    bodies = {}
    for e in result["entities"]:
        for i in e["observations"] + e.get("secondary_observations", []):
            key = str(i)
            assert key not in bodies, "Body observation has two owners"
            bodies[key] = int(e["id"])
    observations = {str(o["observation_id"]): o for o in regions["observations"]}
    assert set(bodies) <= set(observations), "Current body not in actual region ledger"
    canonical = deepcopy(details.get("face_nodes", {}))
    additional = deepcopy(result.get("additional_face_observations", {}))
    overrides = result.get("face_owner_overrides", {})
    explicit = result.get("face_body_attachments", {})
    assert (
        isinstance(overrides, dict)
        and isinstance(explicit, dict)
        and isinstance(additional, dict)
    )
    assert not set(canonical) & set(additional), "Raw face shadows canonical face node"
    allids = set(canonical) | set(additional)
    assert (
        set(overrides) <= allids and set(explicit) <= allids
    ), "Override refers to absent face"
    assert not set(additional) & set(
        result.get("face_node_to_entities", {})
    ), "Raw face inserted into legacy canonical map"
    legacy = defaultdict(list)
    for a in graph.get("body_anchors", []):
        fn = a.get("face_node")
        if fn is not None:
            legacy[fn].append(str(a["index"]))
    faces = {}
    body_face_ids = {i: [] for i in bodies}
    faces_by_entity = {e: [] for e in valid}
    diagnostics = []
    for fid, node in sorted(
        {**canonical, **additional}.items(), key=lambda x: (x[1]["frame"], x[0])
    ):
        raw = fid in additional
        frame = int(node["frame"])
        box = list(node["face_box"])
        assert (
            len(box) == 4
            and all((math.isfinite(x) for x in box))
            and (box[0] < box[2])
            and (box[1] < box[3])
        ), "Invalid actual face box"
        if raw:
            assert fid.startswith("raw-face:") or fid.startswith(
                "raw_face/"
            ), "Raw face requires explicit namespace"
            source = node.get("source", {})
            assert source.get("kind") == "raw_face_detection"
            _file_receipt(source, verify_files)
            assert int(source["face_index"]) >= 0
            assert (
                source.get("video_sha256") == result["video_sha256"]
            ), "Raw face video mismatch"
            emb = node.get("embedding", {})
            assert isinstance(
                emb.get("available"), bool
            ), "Raw face embedding availability must be explicit"
            if emb["available"]:
                _file_receipt(emb, verify_files)
                for k in [
                    "feature_index",
                    "model",
                    "encoder_sha256",
                    "aligned_pixel_sha256",
                ]:
                    assert k in emb, "Incomplete raw embedding receipt: " + k
                assert int(emb["feature_index"]) >= 0
            candidates = []
        else:
            candidates = list(result.get("face_node_to_entities", {}).get(fid, []))
            assert all(
                (int(x) in valid for x in candidates)
            ), "Canonical face map uses stale entity"
        override = overrides.get(fid)
        if override is not None:
            assert (
                isinstance(override, dict)
                and "entity" in override
                and override.get("reason")
                and override.get("evidence")
            ), "Owner override needs reason/evidence"
            entity = override["entity"]
            entity = int(entity) if entity is not None else None
            if entity is not None:
                assert entity in valid, "Face owner is not a current entity"
            owner_source = "explicit_face_owner_override"
        elif len(candidates) == 1:
            entity = int(candidates[0])
            owner_source = "canonical_face_owner_map"
        else:
            entity = None
            owner_source = "unassigned_raw_face" if raw else "unresolved_canonical_face"
        attachment = explicit.get(fid)
        if attachment is not None:
            assert isinstance(attachment, dict) and attachment.get("status") in [
                "attached",
                "detached",
                "unresolved",
            ]
            assert (
                int(attachment["frame"]) == frame
            ), "Attachment uses a different source frame"
            assert (
                attachment.get("entity") == entity
            ), "Attachment attempts to change face identity"
            assert attachment.get("evidence"), "Explicit attachment needs evidence"
            status = attachment["status"]
            oid = attachment.get("observation_id")
            oid = str(oid) if oid is not None else None
            if status == "attached":
                assert (
                    entity is not None and oid in bodies
                ), "Attachment has no confirmed current body owner"
                assert (
                    observations[oid]["frame"] == frame
                ), "Face attached across frames"
                assert (
                    bodies[oid] == entity
                ), "Wrong transfer: face owner differs from body owner"
            else:
                assert (
                    oid is None
                ), "Detached/unresolved faces must not retain an active body link"
            reason = "explicit_current_attachment"
        else:
            links = [
                i
                for i in legacy.get(fid, [])
                if i in bodies and observations[i]["frame"] == frame
            ]
            good = [i for i in links if entity is not None and bodies[i] == entity]
            if len(links) == len(good) == 1:
                status = "attached"
                oid = good[0]
                reason = "compatible_legacy_attachment"
            else:
                status = "unresolved" if entity is None or len(good) > 1 else "detached"
                oid = None
                reason = (
                    "stale_or_ambiguous_legacy_body_link"
                    if links
                    else "no_current_body_attachment"
                )
                if links:
                    diagnostics.append(
                        dict(
                            face_id=fid,
                            entity=entity,
                            legacy_body_ids=links,
                            legacy_body_owners=[bodies[i] for i in links],
                            reason=reason,
                        )
                    )
        record = dict(
            face_id=fid,
            frame=frame,
            face_box=box,
            entity=entity,
            owner_source=owner_source,
            attachment_status=status,
            body_observation_id=oid,
            attachment_reason=reason,
            namespace="additional_raw_face" if raw else "canonical_face",
            source_observation=node,
        )
        if status == "attached":
            assert not body_face_ids[
                oid
            ], "One body observation has multiple face attachments"
            body_face_ids[oid].append(fid)
        faces[fid] = record
        if entity is not None:
            faces_by_entity[entity].append(record)
    return dict(
        schema=SCHEMA,
        video_sha256=result["video_sha256"],
        faces=faces,
        faces_by_entity=faces_by_entity,
        body_face_ids=body_face_ids,
        face_owner_map={
            fid: r["entity"] for (fid, r) in faces.items() if r["entity"] is not None
        },
        face_body_attachments={
            fid: dict(
                status=r["attachment_status"],
                observation_id=r["body_observation_id"],
                entity=r["entity"],
                frame=r["frame"],
            )
            for (fid, r) in faces.items()
        },
        diagnostics=diagnostics,
        body_owner_used_to_set_face_owner=False,
        canonical_graph_unchanged=True,
        raw_face_count=len(additional),
    )


from evaluation.detection.native import NativeMasks
from evaluation.detection.native import iou as face_evidence_iou
from evaluation.detection.native import bbox
from evaluation.detection.native import face_support
from evaluation.detection.native import support
from evaluation import ops
from evaluation.video import frames
