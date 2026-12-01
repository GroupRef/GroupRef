from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import numpy as np
import statistics

POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1, dtype=np.uint8
)


def components_with_conflicts(nodes, edges, frame_sets):
    adjacency = {n: set() for n in nodes}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    remaining = set(nodes)
    components = []
    while remaining:
        pending = [min(remaining)]
        group = set()
        while pending:
            n = pending.pop()
            if n in group:
                continue
            group.add(n)
            pending.extend(adjacency[n] - group)
        remaining -= group
        conflicts = []
        for a, b in itertools.combinations(sorted(group), 2):
            if a.split(":")[0] == b.split(":")[0]:
                common = sorted(frame_sets[a] & frame_sets[b])
                if common:
                    conflicts.append(dict(nodes=[a, b], cooccurring_frames=common))
        components.append(
            dict(
                nodes=sorted(group),
                conflicts=conflicts,
                status=(
                    "rejected_cooccurrence_conflict"
                    if conflicts
                    else (
                        "supported_correspondence_candidate"
                        if len(group) > 1
                        else "unmatched_retained"
                    )
                ),
            )
        )
    return components


def gate_tracks(data, prefix):
    tracks = {}
    for row in data["frames"]:
        for i, box, area in zip(row["ids"], row["boxes_xywh_normalized"], row["areas"]):
            if area <= 0:
                continue
            t = tracks.setdefault(f"{prefix}:{i}", dict(frames=[], height_ratios=[]))
            t["frames"].append(row["frame"])
            t["height_ratios"].append(float(box[3]))
    for t in tracks.values():
        t["median_height_ratio"] = statistics.median(t["height_ratios"])
        t["height_gate_flags"] = {
            str(x): len(t["frames"]) >= 3 and t["median_height_ratio"] >= x
            for x in [0.075, 0.1, 0.125]
        }
        t["eligible"] = t["height_gate_flags"]["0.1"]
    return tracks


def compare(forward, reverse, output):
    a = json.loads((forward / "RESULT.json").read_text())
    b = json.loads((reverse / "RESULT.json").read_text())
    assert a["metadata"]["video_sha256"] == b["metadata"]["video_sha256"]
    assert a["metadata"]["checkpoint_sha256"] == b["metadata"]["checkpoint_sha256"]
    assert a["metadata"]["config"] == b["metadata"]["config"]
    assert b["metadata"]["direction"] == "backward"
    assert [r["frame"] for r in a["frames"]] == [r["frame"] for r in b["frames"]]
    assert [r["frame"] for r in a["frames"]] == list(
        range(a["summary"]["expected_frames"])
    )
    tracks = gate_tracks(a, "F") | gate_tracks(b, "R")
    frame_sets = {k: set(v["frames"]) for (k, v) in tracks.items()}
    pairs = defaultdict(lambda: dict(iou=[], matched_frames=[]))
    diagnostics = []
    for ar, br in zip(a["frames"], b["frames"]):
        f = ar["frame"]
        with np.load(forward / "masks" / f"{f:05d}.npz") as am, np.load(
            reverse / "masks" / f"{f:05d}.npz"
        ) as bm:
            assert list(am["ids"]) == ar["ids"] and list(bm["ids"]) == br["ids"]
            assert tuple(am["shape"])[1:] == tuple(bm["shape"])[1:]
            (ap, bp) = (am["packed"], bm["packed"])
            aa = POPCOUNT[ap].sum(axis=(1, 2))
            ba = POPCOUNT[bp].sum(axis=(1, 2))
            assert list(aa) == ar["areas"] and list(ba) == br["areas"]
            ious = np.zeros((len(aa), len(ba)), dtype=np.float64)
            for i, j in itertools.product(range(len(aa)), range(len(ba))):
                if aa[i] == 0 or ba[j] == 0:
                    continue
                inter = int(POPCOUNT[np.bitwise_and(ap[i], bp[j])].sum())
                union = int(aa[i]) + int(ba[j]) - inter
                ious[i, j] = inter / union if union else 0
            accepted = []
            for i, j in itertools.product(range(len(aa)), range(len(ba))):
                if aa[i] == 0 or ba[j] == 0:
                    continue
                key = (f"F:{ar['ids'][i]}", f"R:{br['ids'][j]}")
                value = float(ious[i, j])
                pairs[key]["iou"].append([f, value])
                alternatives = list(np.delete(ious[i], j)) + list(
                    np.delete(ious[:, j], i)
                )
                margin = value - max(alternatives, default=0)
                if value >= 0.5 and margin >= 0.1:
                    pairs[key]["matched_frames"].append(f)
                    accepted.append(dict(nodes=key, iou=value, margin=margin))
            diagnostics.append(dict(frame=f, matches=accepted))
    pair_rows = []
    edges = []
    for key, stats in sorted(pairs.items()):
        matched = set(stats["matched_frames"])
        fraction = len(matched) / min(len(frame_sets[key[0]]), len(frame_sets[key[1]]))
        mean = (
            statistics.mean((v for (f, v) in stats["iou"] if f in matched))
            if matched
            else 0
        )
        consecutive = longest = 0
        for f in range(len(a["frames"])):
            consecutive = consecutive + 1 if f in matched else 0
            longest = max(longest, consecutive)
        supported = longest >= 3 and fraction >= 0.6 and (mean >= 0.6)
        row = dict(
            nodes=list(key),
            support_frames=sorted(matched),
            support_fraction_of_shorter_track=fraction,
            mean_supported_iou=mean,
            longest_consecutive_support=longest,
            edge_supported=supported,
            shared_frame_ious=stats["iou"],
        )
        pair_rows.append(row)
        if supported:
            edges.append(key)
    groups = components_with_conflicts(tracks, edges, frame_sets)
    eligible = {k for (k, v) in tracks.items() if v["eligible"]}
    totals = {}
    for direction in ["F", "R"]:
        native = {k for k in eligible if k.startswith(direction + ":")}
        n = len(native)
        joins = []
        for group in groups:
            members = sorted(native.intersection(group["nodes"]))
            if not group["conflicts"] and len(members) > 1:
                n -= len(members) - 1
                joins.append(members)
        totals[direction] = dict(
            native_all=sum((k.startswith(direction + ":") for k in tracks)),
            native_eligible=len(native),
            candidate_eligible_groups=n,
            proposed_native_fragment_joins=joins,
        )
    payload = dict(
        status="paired_diagnostic_candidates_not_final_count",
        physical_person_count=None,
        source_video_sha256=a["metadata"]["video_sha256"],
        frame_count=len(a["frames"]),
        gate=dict(
            min_observations=3,
            median_bbox_height_ratio=0.1,
            source="frozen s05_extract_v6 build_tracks; applied per native track before grouping",
        ),
        correspondence_rule=dict(
            mask_iou=0.5,
            mutual_margin=0.1,
            min_consecutive=3,
            support_fraction_of_shorter_track=0.6,
            mean_supported_iou=0.6,
            component_conflict="Any simultaneous pair of different native IDs within a direction vetoes the entire component",
        ),
        totals=totals,
        tracks=tracks,
        pairs=pair_rows,
        components=groups,
        frames=diagnostics,
        source_hashes={
            "forward_result": hashlib.sha256(
                (forward / "RESULT.json").read_bytes()
            ).hexdigest(),
            "reverse_result": hashlib.sha256(
                (reverse / "RESULT.json").read_bytes()
            ).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        limitations=[
            "Bidirectional agreement is dependent model evidence, not independent ground truth",
            "Unmatched and conflicting tracks are retained; no foreground/short-track heuristic beyond the old gate",
            "False tracks, long occlusion and shot changes require visual validation",
        ],
    )
    output.write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            dict(
                output=str(output),
                totals=totals,
                components=[
                    {k: v for (k, v) in g.items() if k != "conflicts"} for g in groups
                ],
            )
        )
    )


@dataclass(frozen=True)
class Config:
    keypoint_confidence: float = 0.3
    minimum_track_observations: int = 3
    minimum_body_height_fraction: float = 0.1
    maximum_gap_seconds: float = 0.5
    maximum_joint_motion: float = 0.15
    duplicate_joint_distance: float = 0.035
    duplicate_box_containment: float = 0.8


def assignment(cost):
    a = np.asarray(cost, dtype=float)
    (n, m) = a.shape
    if n > m or not np.isfinite(a).all():
        raise ValueError("Finite matrix with rows <= columns required")
    (u, v) = (np.zeros(n + 1), np.zeros(m + 1))
    (p, way) = (np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int))
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            (delta, j1) = (math.inf, 0)
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    (minv[j], way[j]) = (cur, j0)
                if minv[j] < delta:
                    (delta, j1) = (minv[j], j)
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sorted(((int(p[j] - 1), j - 1) for j in range(1, m + 1) if p[j]))


def overlap(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    (aa, ab) = ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (inter / min(aa, ab), inter / (aa + ab - inter))


def support(det, config):
    k = np.asarray(det["keypoints"], dtype=float)
    if k.shape != (17, 3) or not np.isfinite(k).all():
        raise ValueError("Expected 17 finite x/y/conf keypoints")
    good = (k[:, 2] >= config.keypoint_confidence) & (k[:, 0] > 0) & (k[:, 1] > 0)
    torso = int(sum(good[[5, 6, 11, 12]]))
    head = int(sum(good[:5]))
    connected_torso = bool(good[5] and good[11] or (good[6] and good[12]))
    shoulder = int(sum(good[5:7]))
    valid = (
        connected_torso
        and int(sum(good)) >= 4
        or (head >= 2 and shoulder >= 1 and (int(sum(good)) >= 4))
    )
    return {
        "valid": bool(valid),
        "good_keypoints": int(sum(good)),
        "torso_keypoints": torso,
        "head_keypoints": head,
        "connected_shoulder_hip_chain": connected_torso,
    }


def joint_distance(a, b, config, prediction=None):
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    shared = (ka[:, 2] >= config.keypoint_confidence) & (
        kb[:, 2] >= config.keypoint_confidence
    )
    shared &= (ka[:, 0] > 0) & (kb[:, 0] > 0) & (ka[:, 1] > 0) & (kb[:, 1] > 0)
    if sum(shared) < 3:
        return None
    pred = ka[:, :2] if prediction is None else prediction
    distances = np.linalg.norm(pred[shared] - kb[shared, :2], axis=1)
    scale = min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1])
    return float(np.median(distances) / scale)


def content_key(d):
    k = np.asarray(d["keypoints"])
    return (-float(d["conf"]), *map(float, d["box"]), *map(float, k.ravel()))


def distinct_anatomical_anchors(a, b, config):
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    anchors = np.array([0, 1, 2, 3, 4, 5, 6, 11, 12])
    good = (ka[anchors, 2] >= config.keypoint_confidence) & (
        kb[anchors, 2] >= config.keypoint_confidence
    )
    good &= (
        (ka[anchors, 0] > 0)
        & (kb[anchors, 0] > 0)
        & (ka[anchors, 1] > 0)
        & (kb[anchors, 1] > 0)
    )
    anchors = anchors[good]
    if len(anchors) < 2:
        return True
    scale = min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1])
    displacement = np.linalg.norm(ka[anchors, :2] - kb[anchors, :2], axis=1) / scale
    return bool(np.max(displacement) > 2 * config.duplicate_joint_distance)


def track_people(frames, fps, frame_height, config=None):
    cfg = config or Config()
    if not isinstance(cfg, Config) or fps <= 0 or frame_height <= 0:
        raise ValueError("Expected Config, positive fps and frame height")
    (live, all_tracks, ledger, links) = ([], [], [], [])
    max_gap = max(1, int(round(cfg.maximum_gap_seconds * fps)))
    previous_frame = -1
    for frame_row in frames:
        f = int(frame_row["frame_index"])
        if f != frame_row["frame_index"] or f <= previous_frame:
            raise ValueError(
                "Frame indices must be nonnegative, unique, increasing integers"
            )
        previous_frame = f
        active = [t for t in live if f - t["observations"][-1]["frame"] <= max_gap]
        canonical = []
        candidates = sorted(
            enumerate(frame_row["detections"]), key=lambda x: content_key(x[1])
        )
        for index, source in candidates:
            det = {
                "box": list(map(float, source["box"])),
                "conf": float(source["conf"]),
                "keypoints": np.asarray(source["keypoints"], dtype=float).tolist(),
            }
            if det["box"][2] <= det["box"][0] or det["box"][3] <= det["box"][1]:
                raise ValueError("Nonpositive box")
            row = {
                "frame": f,
                "source_index": index,
                "source_id": source.get("source_id", index),
                "detection": det,
                "support": support(det, cfg),
            }
            row["support"]["height_fraction"] = (
                det["box"][3] - det["box"][1]
            ) / frame_height
            row["support"]["valid"] &= (
                row["support"]["height_fraction"] >= cfg.minimum_body_height_fraction
            )
            duplicates = []
            for prior in canonical:
                distance = joint_distance(prior["detection"], det, cfg)
                (contained, _) = overlap(prior["detection"]["box"], det["box"])
                if (
                    distance is not None
                    and distance <= cfg.duplicate_joint_distance
                    and (contained >= cfg.duplicate_box_containment)
                    and (not distinct_anatomical_anchors(prior["detection"], det, cfg))
                ):
                    duplicates.append((distance, prior))
            if duplicates:
                (distance, prior) = min(duplicates, key=lambda x: x[0])
                row.update(
                    status="duplicate_alias",
                    canonical_source_index=prior["source_index"],
                    duplicate_joint_distance=distance,
                )
            elif row["support"]["valid"]:
                row["status"] = "canonical"
                canonical.append(row)
            else:
                row["status"] = "insufficient_anatomical_support"
            ledger.append(row)
        if active and canonical:
            costs = np.full((len(active), len(canonical) + len(active)), 1.0)
            pair_meta = {}
            for i, t in enumerate(active):
                previous = t["observations"][-1]
                last = previous["detection"]
                pred = np.asarray(last["keypoints"])[:, :2].copy()
                gap = f - previous["frame"]
                if len(t["observations"]) > 1:
                    older = t["observations"][-2]
                    (aa, bb) = (
                        np.asarray(last["keypoints"]),
                        np.asarray(older["detection"]["keypoints"]),
                    )
                    valid = (aa[:, 2] >= cfg.keypoint_confidence) & (
                        bb[:, 2] >= cfg.keypoint_confidence
                    )
                    delta = previous["frame"] - older["frame"]
                    pred[valid] += (aa[valid, :2] - bb[valid, :2]) * min(gap, 3) / delta
                for j, row in enumerate(canonical):
                    distance = joint_distance(
                        last, row["detection"], cfg, prediction=pred
                    )
                    (contained, iou) = overlap(last["box"], row["detection"]["box"])
                    if distance is not None and distance <= cfg.maximum_joint_motion:
                        costs[i, j] = (
                            0.8 * distance / cfg.maximum_joint_motion + 0.2 * (1 - iou)
                        )
                    else:
                        costs[i, j] = 1000000.0
                    pair_meta[i, j] = {
                        "joint_motion": distance,
                        "box_iou": iou,
                        "gap_frames": gap,
                    }
            for i, j in assignment(costs):
                if j < len(canonical) and costs[i, j] < 1:
                    (row, t) = (canonical[j], active[i])
                    row["physical_id"] = t["physical_id"]
                    t["observations"].append(row)
                    links.append(
                        {
                            "frame": f,
                            "source_index": row["source_index"],
                            "physical_id": t["physical_id"],
                            **pair_meta[i, j],
                        }
                    )
        for row in canonical:
            if "physical_id" not in row:
                row["physical_id"] = len(all_tracks)
                t = {"physical_id": row["physical_id"], "observations": [row]}
                active.append(t)
                all_tracks.append(t)
        by_index = {r["source_index"]: r for r in canonical}
        for row in ledger:
            if row["frame"] == f and row["status"] == "duplicate_alias":
                row["physical_id"] = by_index[row["canonical_source_index"]][
                    "physical_id"
                ]
        live = active
    tracks = []
    for t in all_tracks:
        obs = t["observations"]
        tracks.append(
            {
                "physical_id": t["physical_id"],
                "first_frame": obs[0]["frame"],
                "last_frame": obs[-1]["frame"],
                "n_observations": len(obs),
                "confirmed": len(obs) >= cfg.minimum_track_observations,
                "frames": [r["frame"] for r in obs],
            }
        )
    confirmed = {t["physical_id"] for t in tracks if t["confirmed"]}
    counts = {str(r["frame_index"]): 0 for r in frames}
    for row in ledger:
        if row["status"] == "canonical" and row["physical_id"] in confirmed:
            counts[str(row["frame"])] += 1
    assert len(ledger) == sum((len(r["detections"]) for r in frames))
    return {
        "algorithm": "physical_pose_tracks_v1",
        "config": asdict(cfg),
        "physical_person_count": len(confirmed),
        "tracks": tracks,
        "detection_ledger": ledger,
        "association_links": links,
        "per_frame_confirmed_counts": counts,
        "input_detection_count": len(ledger),
        "insufficient_support_detections": sum(
            (r["status"] == "insufficient_anatomical_support" for r in ledger)
        ),
        "maximum_simultaneous_confirmed_people": max(counts.values(), default=0),
    }


@dataclass(frozen=True)
class fusion_Config:
    anchor_mode: str = "head_torso"
    component_veto: bool = False
    visible_aliases: bool = False
    scale_aware_mask: bool = False
    partial_scale_mask: bool = False
    endpoint_bridge: bool = False
    keypoint_confidence: float = 0.3
    minimum_anchors: int = 3
    mask_anchor_support: float = 0.75
    mask_match_margin: float = 0.2
    mask_radius_pixels: int = 3
    minimum_joint_frames: int = 3
    minimum_consecutive_frames: int = 3
    minimum_track_support_fraction: float = 0.6
    competing_identity_frames: int = 3
    duplicate_joint_distance: float = 0.035
    duplicate_box_containment: float = 0.8


def longest_run(frames):
    best = run = 0
    previous = -2
    for f in sorted(set(frames)):
        run = run + 1 if f == previous + 1 else 1
        previous = f
        best = max(best, run)
    return best


def sam_components(comparison):
    tracks = comparison["tracks"]
    graph = {n: set() for n in tracks}
    for pair in comparison["pairs"]:
        if pair["edge_supported"]:
            (a, b) = pair["nodes"]
            graph[a].add(b)
            graph[b].add(a)
    unseen = set(graph)
    (components, membership) = ([], {})
    while unseen:
        (todo, nodes) = ([min(unseen)], set())
        while todo:
            n = todo.pop()
            if n in nodes:
                continue
            nodes.add(n)
            todo.extend(graph[n] - nodes)
        unseen -= nodes
        conflicts = []
        for a, b in combinations(sorted(nodes), 2):
            shared = sorted(set(tracks[a]["frames"]) & set(tracks[b]["frames"]))
            if a.split(":")[0] == b.split(":")[0] and shared:
                conflicts.append({"nodes": [a, b], "frames": shared})
        component = dict(
            id=f"S{len(components):03d}",
            nodes=sorted(nodes),
            conflicts=conflicts,
            bidirectional=any((n.startswith("F:") for n in nodes))
            and any((n.startswith("R:") for n in nodes)),
        )
        components.append(component)
        membership.update({n: component["id"] for n in nodes})
    return (components, membership)


def mask_match(detection, packed, ids, shape, prefix, cfg):
    (h, w) = shape
    if cfg.scale_aware_mask and cfg.partial_scale_mask:
        raise ValueError("Choose global or partial mask scaling, not both")
    if cfg.partial_scale_mask and cfg.anchor_mode != "visible_skeleton":
        raise ValueError("Partial mask scaling requires visible_skeleton anchors")
    k = np.asarray(detection["keypoints"], dtype=float)
    if k.shape != (17, 3) or not np.isfinite(k).all():
        raise ValueError("Invalid pose keypoints")
    if cfg.anchor_mode not in ("head_torso", "visible_skeleton"):
        raise ValueError("Unknown anchor mode")
    pool = (
        range(17)
        if cfg.anchor_mode == "visible_skeleton"
        else (0, 1, 2, 3, 4, 5, 6, 11, 12)
    )
    indices = [
        i
        for i in pool
        if k[i, 2] >= cfg.keypoint_confidence and 0 < k[i, 0] < w and (0 < k[i, 1] < h)
    ]
    partial_limb = False
    if cfg.anchor_mode == "visible_skeleton":
        (x1, y1, x2, y2) = detection["box"]
        indices = [i for i in indices if x1 <= k[i, 0] <= x2 and y1 <= k[i, 1] <= y2]
        chains = (
            (5, 7, 9),
            (6, 8, 10),
            (11, 13, 15),
            (12, 14, 16),
            (5, 6, 11),
            (5, 6, 12),
            (5, 11, 12),
            (6, 11, 12),
        )
        original_anchors = set(indices) & {0, 1, 2, 3, 4, 5, 6, 11, 12}
        partial_limb = len(original_anchors) < cfg.minimum_anchors and any(
            (set(c) <= set(indices) for c in chains[:4])
        )
        if len(original_anchors) < cfg.minimum_anchors and (
            not any((set(c) <= set(indices) for c in chains))
        ):
            return dict(
                node=None,
                reason="insufficient_connected_anatomy",
                scores=[],
                anchors=indices,
            )
    if len(indices) < cfg.minimum_anchors or not any(
        (i in indices for i in (5, 6, 11, 12))
    ):
        return dict(node=None, reason="insufficient_anchors", scores=[])
    weights = np.array([k[i, 2] for i in indices])
    hits = np.zeros((len(ids), len(indices)), dtype=bool)
    radius = cfg.mask_radius_pixels
    if cfg.scale_aware_mask or (cfg.partial_scale_mask and partial_limb):
        box_height = min(h, detection["box"][3] - detection["box"][1])
        radius = max(radius, int(np.ceil(cfg.duplicate_joint_distance * box_height)))
    for column, i in enumerate(indices):
        (x, y) = (int(round(k[i, 0])), int(round(k[i, 1])))
        xs = np.arange(max(0, x - radius), min(w, x + radius + 1))
        ys = np.arange(max(0, y - radius), min(h, y + radius + 1))
        bits = packed[:, ys[:, None], xs[None, :] // 8] >> 7 - xs[None, :] % 8 & 1
        hits[:, column] = bits.any(axis=(1, 2))
    values = hits @ weights / weights.sum()
    ranking = sorted(
        [(float(score), f"{prefix}:{int(i)}") for (i, score) in zip(ids, values)],
        key=lambda p: (-p[0], p[1]),
    )
    (best, second) = (
        ranking[0][0] if ranking else 0,
        ranking[1][0] if len(ranking) > 1 else 0,
    )
    accepted = (
        best >= cfg.mask_anchor_support and best - second >= cfg.mask_match_margin
    )
    return dict(
        node=ranking[0][1] if accepted else None,
        reason="unique_match" if accepted else "weak_or_ambiguous_mask_match",
        scores=[{"node": node, "score": score} for (score, node) in ranking[:2]],
        anchors=indices,
        radius_pixels=radius,
        partial_limb=partial_limb,
    )


def visible_anatomy(a, b, cfg):
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    (aa, bb) = (a["box"], b["box"])

    def visible(k, box):
        return (
            (k[:, 2] >= cfg.keypoint_confidence)
            & (k[:, 0] > 0)
            & (k[:, 1] > 0)
            & (k[:, 0] >= box[0])
            & (k[:, 0] <= box[2])
            & (k[:, 1] >= box[1])
            & (k[:, 1] <= box[3])
        )

    shared = visible(ka, aa) & visible(kb, bb)
    indices = set(np.flatnonzero(shared).tolist())
    chains = (
        (0, 5, 6),
        (5, 6, 7),
        (5, 6, 8),
        (5, 7, 9),
        (6, 8, 10),
        (5, 6, 11),
        (5, 6, 12),
        (5, 11, 12),
        (6, 11, 12),
        (11, 12, 13),
        (11, 12, 14),
        (11, 13, 15),
        (12, 14, 16),
    )
    if not any((set(c) <= indices for c in chains)):
        return False
    heights = [aa[3] - aa[1], bb[3] - bb[1]]
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (aa, bb)]
    if min(heights) <= 0 or min(areas) <= 0:
        raise ValueError("Invalid pose box")
    inter = max(0, min(aa[2], bb[2]) - max(aa[0], bb[0])) * max(
        0, min(aa[3], bb[3]) - max(aa[1], bb[1])
    )
    if inter / min(areas) < cfg.duplicate_box_containment:
        return False
    scale = (
        max(heights)
        if min(heights) / max(heights) <= cfg.duplicate_box_containment
        else min(heights)
    )
    distances = np.linalg.norm(ka[shared, :2] - kb[shared, :2], axis=1) / scale
    return bool(
        np.median(distances) <= cfg.duplicate_joint_distance
        and distances.max() <= 2 * cfg.duplicate_joint_distance
    )


def merge_visible_aliases(groups, observations, decisions, cfg):
    assignments = {d["pose_id"]: d["component"] for d in decisions if d["accepted"]}
    pair_cache = {}

    def check(a, b):
        key = tuple(sorted((a, b)))
        if key not in pair_cache:
            shared = sorted(set(observations[a]) & set(observations[b]))
            same = [
                f
                for f in shared
                if visible_anatomy(observations[a][f], observations[b][f], cfg)
            ]
            identity_conflict = (
                a in assignments
                and b in assignments
                and (assignments[a] != assignments[b])
            )
            pair_cache[key] = dict(
                pose_ids=list(key),
                frames=shared,
                matching_frames=same,
                identity_conflict=identity_conflict,
                compatible=not identity_conflict and len(same) == len(shared),
                sustained=longest_run(same) >= cfg.minimum_consecutive_frames,
            )
        return pair_cache[key]

    proposals = []
    pids = sorted(observations)
    for a, b in combinations(pids, 2):
        pair = check(a, b)
        if not pair["sustained"]:
            continue
        ga = next((g for g in groups if a in g["pose_ids"]))
        gb = next((g for g in groups if b in g["pose_ids"]))
        if ga is gb:
            continue
        cross = [check(x, y) for x in ga["pose_ids"] for y in gb["pose_ids"]]
        accepted = all((p["compatible"] for p in cross))
        proposals.append(
            dict(
                **pair,
                accepted=accepted,
                blocked_pairs=[p for p in cross if not p["compatible"]],
            )
        )
        if accepted:
            joined = sorted(ga["pose_ids"] + gb["pose_ids"])
            sources = sorted(
                {
                    s
                    for g in (ga, gb)
                    for s in g.get("sam_components", [g["sam_component"]])
                    if s is not None
                }
            )
            merged = dict(
                pose_ids=joined,
                confirmed=ga["confirmed"] or gb["confirmed"],
                sam_component=sources[0] if len(sources) == 1 else None,
                sam_components=sources,
                association="sustained_visible_anatomy",
            )
            groups = [g for g in groups if g is not ga and g is not gb] + [merged]
    return (groups, proposals)


def same_anatomy(a, b, cfg):
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    shared = (ka[:, 2] >= cfg.keypoint_confidence) & (
        kb[:, 2] >= cfg.keypoint_confidence
    )
    shared &= (ka[:, :2] > 0).all(axis=1) & (kb[:, :2] > 0).all(axis=1)
    anchors = [i for i in (0, 1, 2, 3, 4, 5, 6, 11, 12) if shared[i]]
    if shared.sum() < 3 or len(anchors) < 2:
        return False
    (aa, bb) = (a["box"], b["box"])
    scale = min(aa[3] - aa[1], bb[3] - bb[1])
    if scale <= 0:
        raise ValueError("Invalid pose box")
    distances = np.linalg.norm(ka[:, :2] - kb[:, :2], axis=1) / scale
    inter = max(0, min(aa[2], bb[2]) - max(aa[0], bb[0])) * max(
        0, min(aa[3], bb[3]) - max(aa[1], bb[1])
    )
    smaller = min((aa[2] - aa[0]) * (aa[3] - aa[1]), (bb[2] - bb[0]) * (bb[3] - bb[1]))
    return bool(
        inter / smaller >= cfg.duplicate_box_containment
        and np.median(distances[shared]) <= cfg.duplicate_joint_distance
        and (max(distances[anchors]) <= 2 * cfg.duplicate_joint_distance)
    )


def endpoint_anatomy(before, after, cfg):
    boundary = max(before)
    n = cfg.minimum_consecutive_frames
    left = list(range(boundary - n, boundary))
    right = list(range(boundary + 1, boundary + n + 1))
    evidence = dict(boundary_frame=boundary, before_frames=left, after_frames=right)
    if (
        min(after) != boundary
        or set(before) & set(after) != {boundary}
        or (not all((f in before for f in left)))
        or (not all((f in after for f in right)))
    ):
        return dict(
            **evidence, accepted=False, reason="not_a_contiguous_single_frame_handover"
        )
    (a, b) = (before[boundary], after[boundary])
    (aa, bb) = (a["box"], b["box"])
    heights = [box[3] - box[1] for box in (aa, bb)]
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (aa, bb)]
    if min(heights) <= 0 or min(areas) <= 0:
        raise ValueError("Invalid pose box")
    inter = max(0, min(aa[2], bb[2]) - max(aa[0], bb[0])) * max(
        0, min(aa[3], bb[3]) - max(aa[1], bb[1])
    )
    evidence["box_containment"] = inter / min(areas)
    if evidence["box_containment"] < cfg.duplicate_box_containment:
        return dict(**evidence, accepted=False, reason="boundary_boxes_not_nested")
    scale = (
        max(heights)
        if min(heights) / max(heights) <= cfg.duplicate_box_containment
        else min(heights)
    )
    evidence["normalizing_height"] = scale

    def visible(d):
        box = d["box"]
        return {
            i
            for (i, (x, y, c)) in enumerate(d["keypoints"])
            if c >= cfg.keypoint_confidence
            and x > 0
            and (y > 0)
            and (box[0] <= x <= box[2])
            and (box[1] <= y <= box[3])
        }

    common = visible(a) & visible(b)
    core = sorted(common & {0, 1, 2, 3, 4, 5, 6, 11, 12})
    if not (set(core) & {5, 6} and set(core) & {11, 12}):
        return dict(
            **evidence, accepted=False, reason="missing_shared_shoulder_and_hip"
        )
    (ka, kb) = (np.asarray(a["keypoints"]), np.asarray(b["keypoints"]))
    distances = np.linalg.norm(ka[:, :2] - kb[:, :2], axis=1) / scale
    evidence["shared_core"] = core
    evidence["boundary_joint_distances"] = {
        str(i): float(distances[i]) for i in sorted(common)
    }
    tol = cfg.duplicate_joint_distance
    if max(distances[core]) > 2 * tol or np.median(distances[core]) > tol:
        return dict(**evidence, accepted=False, reason="head_or_torso_disagrees")
    continuous = set(common)
    for d in [before[f] for f in left] + [after[f] for f in right]:
        continuous &= visible(d)
    continuous_core = set(core) & continuous
    if not (continuous_core & {5, 6} and continuous_core & {11, 12}):
        return dict(
            **evidence, accepted=False, reason="core_not_visible_across_handover"
        )
    chains = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))
    checks = []
    for chain in chains:
        if not set(chain) <= continuous:
            continue
        ids = sorted(continuous_core | set(chain))

        def predict(obs, frames):
            x = np.asarray(frames, dtype=float) - boundary
            design = np.column_stack([x, np.ones(len(x))])
            y = np.asarray([[obs[f]["keypoints"][i][:2] for i in ids] for f in frames])
            return np.linalg.lstsq(design, y.reshape(len(frames), -1), rcond=None)[0][
                1
            ].reshape(-1, 2)

        (lp, rp) = (predict(before, left), predict(after, right))
        pairs = (
            (ka[ids, :2], kb[ids, :2]),
            (lp, rp),
            (lp, ka[ids, :2]),
            (rp, kb[ids, :2]),
        )
        residuals = [np.linalg.norm(x - y, axis=1) / scale for (x, y) in pairs]
        checks.append(
            dict(
                chain=list(chain),
                joints=ids,
                median_distances=[float(np.median(x)) for x in residuals],
                maximum_distances=[float(max(x)) for x in residuals],
                accepted=all(
                    (np.median(x) <= tol and max(x) <= 2 * tol for x in residuals)
                ),
            )
        )
    evidence["chain_checks"] = checks
    evidence["disagreeing_distal_joints"] = [
        i for i in sorted(common - set(core)) if distances[i] > 2 * tol
    ]
    ok = any((c["accepted"] for c in checks))
    return dict(
        **evidence,
        accepted=ok,
        reason="continuous_core_and_limb" if ok else "no_continuous_matching_limb",
    )


def merge_endpoint_bridges(groups, observations, decisions, component_conflicts, cfg):
    by_id = {d["pose_id"]: d for d in decisions}
    proposals = []
    for a, b in combinations(sorted(observations), 2):
        if max(observations[a]) == min(observations[b]):
            (left, right) = (a, b)
        elif max(observations[b]) == min(observations[a]):
            (left, right) = (b, a)
        else:
            continue
        (da, db) = (by_id[left], by_id[right])
        sid = da["component"]
        if sid is None or sid != db["component"]:
            continue
        if any((left in g["pose_ids"] and right in g["pose_ids"] for g in groups)):
            continue
        proposal = dict(
            pose_ids=[left, right],
            component=sid,
            accepted=False,
            support_frames=[da["joint_frames"], db["joint_frames"]],
        )
        proposals.append(proposal)
        if any(
            (
                d["competing_frames"] or d["directional_disagreement_frames"]
                for d in (da, db)
            )
        ):
            proposal["reason"] = "competing_sam_identity"
        elif component_conflicts.get(sid):
            proposal["reason"] = "component_body_conflict"
        elif any(
            (
                len(d["joint_frames"]) < cfg.minimum_joint_frames
                or longest_run(d["joint_frames"]) < cfg.minimum_consecutive_frames
                for d in (da, db)
            )
        ):
            proposal["reason"] = "insufficient_bidirectional_support"
        else:
            proposal["anatomy"] = endpoint_anatomy(
                observations[left], observations[right], cfg
            )
            proposal["reason"] = proposal["anatomy"]["reason"]
            proposal["eligible"] = proposal["anatomy"]["accepted"]
    eligible = [p for p in proposals if p.get("eligible")]
    incidence = defaultdict(int)
    for p in eligible:
        for pid in p["pose_ids"]:
            incidence[pid] += 1
    assignments = {d["pose_id"]: d["component"] for d in decisions if d["accepted"]}
    for p in eligible:
        (a, b) = p["pose_ids"]
        if incidence[a] > 1 or incidence[b] > 1:
            p["reason"] = "ambiguous_endpoint_candidates"
            continue
        ga = next((g for g in groups if a in g["pose_ids"]))
        gb = next((g for g in groups if b in g["pose_ids"]))
        if ga is gb:
            p["reason"] = "already_joined"
            continue
        blocked = []
        for x in ga["pose_ids"]:
            for y in gb["pose_ids"]:
                if (
                    x in assignments
                    and assignments[x] != p["component"]
                    or (y in assignments and assignments[y] != p["component"])
                ):
                    blocked.append(
                        dict(pose_ids=[x, y], reason="stable_identity_conflict")
                    )
                elif {x, y} != {a, b}:
                    shared = sorted(set(observations[x]) & set(observations[y]))
                    if any(
                        (
                            not visible_anatomy(
                                observations[x][f], observations[y][f], cfg
                            )
                            for f in shared
                        )
                    ):
                        blocked.append(
                            dict(
                                pose_ids=[x, y],
                                reason="cross_group_body_conflict",
                                frames=shared,
                            )
                        )
        if blocked:
            p.update(reason="group_conflict", blocked_pairs=blocked)
            continue
        p.update(accepted=True, reason="sam_and_temporal_anatomy_supported")
        joined = dict(
            pose_ids=sorted(ga["pose_ids"] + gb["pose_ids"]),
            confirmed=ga["confirmed"] or gb["confirmed"],
            sam_component=p["component"],
            sam_components=[p["component"]],
            association="single_frame_endpoint_bridge",
        )
        groups = [g for g in groups if g is not ga and g is not gb] + [joined]
    return (groups, proposals)


def reassociate(pose_tracks, ledger, comparison, mask_evidence, cfg=None):
    cfg = cfg or fusion_Config()
    if cfg.endpoint_bridge and (
        not cfg.component_veto or cfg.anchor_mode != "visible_skeleton"
    ):
        raise ValueError("Endpoint bridge requires visible_skeleton and component_veto")
    (components, membership) = sam_components(comparison)
    component_by_id = {c["id"]: c for c in components}
    observations = defaultdict(dict)
    for row in ledger:
        if row["status"] == "canonical":
            observations[row["physical_id"]][row["frame"]] = row["detection"]
    evidence = {(r["frame"], r["source_index"]): r for r in mask_evidence}
    support = defaultdict(lambda: defaultdict(list))
    disagreements = defaultdict(list)
    for row in ledger:
        if row["status"] != "canonical":
            continue
        r = evidence[row["frame"], row["source_index"]]
        (f, b) = (r["F"]["node"], r["R"]["node"])
        if f is not None and b is not None:
            (sf, sb) = (membership[f], membership[b])
            if sf == sb and (not component_by_id[sf]["conflicts"]):
                support[row["physical_id"]][sf].append(row["frame"])
            else:
                disagreements[row["physical_id"]].append(row["frame"])
    decisions = []
    attached = defaultdict(list)
    confirmed = {t["physical_id"] for t in pose_tracks if t["confirmed"]}
    for track in sorted(pose_tracks, key=lambda t: t["physical_id"]):
        pid = track["physical_id"]
        candidates = sorted(support[pid], key=lambda s: (-len(support[pid][s]), s))
        winner = candidates[0] if candidates else None
        frames = sorted(support[pid][winner]) if winner else []
        other = sum((len(support[pid][s]) for s in candidates[1:])) + len(
            disagreements[pid]
        )
        fraction = len(frames) / max(1, len(observations[pid]))
        accepted = (
            len(frames) >= cfg.minimum_joint_frames
            and longest_run(frames) >= cfg.minimum_consecutive_frames
            and (fraction >= cfg.minimum_track_support_fraction)
            and (other < cfg.competing_identity_frames)
        )
        if accepted:
            attached[winner].append(pid)
        decisions.append(
            dict(
                pose_id=pid,
                confirmed=pid in confirmed,
                component=winner,
                accepted=accepted,
                joint_frames=frames,
                joint_fraction=fraction,
                competing_frames=other,
                directional_disagreement_frames=disagreements[pid],
                reason=(
                    "supported"
                    if accepted
                    else "insufficient_or_conflicting_identity_evidence"
                ),
            )
        )
    component_body_conflicts = defaultdict(list)
    owners = defaultdict(lambda: defaultdict(list))
    if cfg.component_veto:
        for pid, by_component in support.items():
            for sid, frames in by_component.items():
                for f in frames:
                    owners[sid][f].append(pid)
        for sid, by_frame in owners.items():
            counterframes = defaultdict(list)
            for f, pids in by_frame.items():
                for a, b in combinations(sorted(pids), 2):
                    if not same_anatomy(observations[a][f], observations[b][f], cfg):
                        counterframes[a, b].append(f)
            component_body_conflicts[sid] = [
                dict(pose_ids=list(pair), frames=sorted(frames))
                for (pair, frames) in sorted(counterframes.items())
            ]
    (groups, merge_proposals) = ([], [])
    consumed = set()
    for sid, pids in sorted(attached.items()):
        (conflicts, aliases) = ([], [])
        for a, b in combinations(sorted(pids), 2):
            shared = sorted(set(observations[a]) & set(observations[b]))
            if not shared:
                continue
            (support_a, support_b) = (set(support[a][sid]), set(support[b][sid]))
            duplicate = longest_run(shared) >= cfg.minimum_consecutive_frames and all(
                (
                    f in support_a
                    and f in support_b
                    and same_anatomy(observations[a][f], observations[b][f], cfg)
                    for f in shared
                )
            )
            (aliases if duplicate else conflicts).append(
                dict(pose_ids=[a, b], frames=shared)
            )
        all_conflicts = component_body_conflicts.get(sid, [])
        accepted = not conflicts and (not all_conflicts)
        if len(pids) > 1:
            merge_proposals.append(
                dict(
                    component=sid,
                    pose_ids=sorted(pids),
                    accepted=accepted,
                    conflicts=conflicts,
                    duplicate_aliases=aliases,
                    component_body_conflicts=all_conflicts,
                )
            )
        if accepted:
            groups.append(
                dict(
                    pose_ids=sorted(pids),
                    sam_component=sid,
                    confirmed=bool(set(pids) & confirmed),
                )
            )
            consumed.update(pids)
    for t in sorted(pose_tracks, key=lambda t: t["physical_id"]):
        if t["physical_id"] not in consumed:
            groups.append(
                dict(
                    pose_ids=[t["physical_id"]],
                    sam_component=None,
                    confirmed=t["confirmed"],
                )
            )
    visible_alias_proposals = []
    if cfg.visible_aliases:
        (groups, visible_alias_proposals) = merge_visible_aliases(
            groups, observations, decisions, cfg
        )
    endpoint_bridge_proposals = []
    if cfg.endpoint_bridge:
        (groups, endpoint_bridge_proposals) = merge_endpoint_bridges(
            groups, observations, decisions, component_body_conflicts, cfg
        )
    groups.sort(key=lambda g: tuple(g["pose_ids"]))
    used = {
        s
        for g in groups
        for s in g.get("sam_components", [g["sam_component"]])
        if s is not None
    }
    uncovered = [c["id"] for c in components if c["id"] not in used]
    reasons = []
    if uncovered:
        reasons.append("sam_entities_without_accepted_pose_ownership")
    if any((not d["accepted"] and d["confirmed"] for d in decisions)):
        reasons.append("confirmed_pose_tracks_without_stable_sam_identity")
    if any((not p["accepted"] for p in merge_proposals)):
        reasons.append("independent_bodies_vetoed_merge")
    if any((not t["confirmed"] for t in pose_tracks)):
        reasons.append("short_pose_tracks_retained_for_review")
    if (
        max(
            (
                sum((n.startswith(d + ":") for n in comparison["tracks"]))
                for d in ("F", "R")
            )
        )
        >= 16
    ):
        reasons.append("sam_object_capacity_reached")
    return dict(
        algorithm=(
            "sam_pose_endpoint_bridge_v6"
            if cfg.endpoint_bridge
            else (
                "sam_pose_partial_scale_v5"
                if cfg.partial_scale_mask
                else (
                    "sam_pose_visible_alias_scale_v4"
                    if cfg.visible_aliases or cfg.scale_aware_mask
                    else (
                        "sam_pose_reassociation_component_veto_v3"
                        if cfg.component_veto
                        else (
                            "sam_pose_reassociation_v1"
                            if cfg.anchor_mode == "head_torso"
                            else "sam_pose_reassociation_visible_skeleton_v2"
                        )
                    )
                )
            )
        ),
        config=asdict(cfg),
        pose_baseline_count=len(confirmed),
        pose_reassociated_count=sum((g["confirmed"] for g in groups)),
        physical_person_count=None,
        main_scene_count=None,
        review_reasons=reasons + ["main_scene_membership_not_inferred_by_geometry"],
        pose_groups=groups,
        pose_assignments=decisions,
        merge_proposals=merge_proposals,
        visible_alias_proposals=visible_alias_proposals,
        endpoint_bridge_proposals=endpoint_bridge_proposals,
        sam_components=components,
        uncovered_sam_components=uncovered,
        component_body_conflicts=dict(component_body_conflicts),
        insufficient_pose_observations=sum(
            (r["status"] == "insufficient_anatomical_support" for r in ledger)
        ),
        target_count_used=False,
        reference_identity_used=False,
        vlm_calls=0,
        scope="Association-only ablation; pose confirmation gates frozen; all SAM candidates retained; no main-scene role decision",
    )


CFG = fusion_Config(
    anchor_mode="visible_skeleton",
    component_veto=True,
    visible_aliases=True,
    partial_scale_mask=True,
    endpoint_bridge=True,
)
POSE_CONFIG = dict(
    imgsz=1280,
    conf=0.25,
    iou=0.5,
    classes=[0],
    half=False,
    augment=False,
    batch=1,
    rect=True,
    vid_stride=1,
    max_det=300,
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False))


def canonical_observations(result, ledger):
    by = {}
    for r in ledger:
        if r["status"] == "canonical":
            by.setdefault(r["physical_id"], {})[r["frame"]] = r

    def rank(r):
        d = r["detection"]
        k = np.array(d["keypoints"])
        b = d["box"]
        good = (
            (k[:, 2] >= 0.3)
            & (k[:, 0] >= b[0])
            & (k[:, 0] <= b[2])
            & (k[:, 1] >= b[1])
            & (k[:, 1] <= b[3])
            & (k[:, 0] > 0)
            & (k[:, 1] > 0)
        )
        anchors = sum(good[[0, 1, 2, 3, 4, 5, 6, 11, 12]])
        return (
            -int(anchors),
            -int(good.sum()),
            -(b[2] - b[0]) * (b[3] - b[1]),
            -d["conf"],
            *b,
            r["source_index"],
        )

    persons = []
    multi = []
    for group in result["pose_groups"]:
        if not group["confirmed"]:
            continue
        pid = len(persons)
        frames = {}
        selected = {}
        for frame in sorted(
            set().union(*(set(by.get(t, {})) for t in group["pose_ids"]))
        ):
            candidates = [
                by[t][frame] for t in group["pose_ids"] if frame in by.get(t, {})
            ]
            proofs = []
            for a, b in itertools.combinations(candidates, 2):
                same = same_anatomy(
                    a["detection"], b["detection"], CFG
                ) or visible_anatomy(a["detection"], b["detection"], CFG)
                endpoint = any(
                    (
                        p["accepted"]
                        and set(p["pose_ids"]) == {a["physical_id"], b["physical_id"]}
                        and (p["anatomy"]["boundary_frame"] == frame)
                        for p in result["endpoint_bridge_proposals"]
                    )
                )
                if not (same or endpoint):
                    raise ValueError(
                        f"unresolved same-frame person conflict: {pid}/{frame}"
                    )
                proofs.append(
                    dict(
                        pose_ids=[a["physical_id"], b["physical_id"]],
                        anatomy=same,
                        endpoint=endpoint,
                    )
                )
            chosen = sorted(candidates, key=rank)[0]
            frames[str(frame)] = chosen["detection"]["box"]
            selected[str(frame)] = dict(
                pose_id=chosen["physical_id"], source_index=chosen["source_index"]
            )
            if len(candidates) > 1:
                multi.append(
                    dict(
                        person_id=pid,
                        frame=frame,
                        selected=selected[str(frame)],
                        candidates=[
                            dict(
                                pose_id=r["physical_id"],
                                source_index=r["source_index"],
                                rank=list(rank(r)),
                                box=r["detection"]["box"],
                            )
                            for r in candidates
                        ],
                        proofs=proofs,
                    )
                )
        persons.append(
            dict(
                person_id=pid,
                pose_ids=group["pose_ids"],
                frames=frames,
                selected_observations=selected,
                is_fg=True,
            )
        )
    assert len(persons) == result["pose_reassociated_count"]
    return dict(
        schema="canonical_observed_person_v1",
        algorithm=result["algorithm"],
        video=result["video"],
        video_sha256=result["video_sha256"],
        frame_count=result["frame_count"],
        persons=persons,
        same_frame_resolution=multi,
        target_count_used=False,
        reference_identity_used=False,
        selection_rule="visible_head_torso_anchor_count; all_visible_joint_count; observed_box_area; detection_confidence; geometric_tiebreak",
        pooling_rule="one canonical person track; det_conf*min(1,face_px/80) weighted normalized mean",
        person_count=len(persons),
        physical_person_count=None,
        main_scene_count=None,
    )


def detect(
    video, pose_checkpoint, sam_checkpoint, output, device="cuda:0", pose_model=None
):
    import cv2
    import torch
    from ultralytics import YOLO

    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    shape = [
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    ]
    cap.release()
    if fps <= 0 or count <= 0 or min(shape) <= 0:
        raise ValueError("Invalid video metadata")
    if pose_model is None:
        torch.manual_seed(0)
        np.random.seed(0)
        pose_model = YOLO(str(pose_checkpoint), task="pose")
    frames = []
    for r in pose_model.predict(
        source=str(video),
        stream=True,
        device=device,
        save=False,
        verbose=False,
        **POSE_CONFIG,
    ):
        boxes = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        points = r.keypoints.data.cpu().numpy()
        if (
            list(r.orig_img.shape[:2]) != shape
            or points.shape != (len(boxes), 17, 3)
            or (not np.isfinite(points).all())
            or (not np.isfinite(boxes).all())
        ):
            raise ValueError("Invalid pose geometry")
        frames.append(
            dict(
                frame_index=len(frames),
                detections=[
                    dict(box=b.tolist(), conf=float(c), keypoints=k.tolist())
                    for (b, c, k) in zip(boxes, conf, points)
                ],
            )
        )
    if len(frames) != count:
        raise ValueError("Incomplete pose decode")
    pose = track_people(frames, fps, shape[0], Config())
    write(dest / "pose.json", dict(shape=shape, fps=fps, frames=frames, tracks=pose))
    for direction in ("forward", "backward"):
        run_direction(video, sam_checkpoint, dest / direction, direction)
    compare(dest / "forward", dest / "backward", dest / "comparison.json")
    comparison = read(dest / "comparison.json")
    if comparison["frame_count"] != count:
        raise ValueError("SAM/pose frame count mismatch")
    tracks = [
        {k: t[k] for k in ("physical_id", "confirmed", "frames")}
        for t in pose["tracks"]
    ]
    ledger = [
        {
            k: r[k]
            for k in ("frame", "source_index", "detection", "status", "physical_id")
            if k in r
        }
        for r in pose["detection_ledger"]
    ]
    by_frame = {}
    for row in ledger:
        by_frame.setdefault(row["frame"], []).append(row)
    records = {}
    for direction, prefix in [("forward", "F"), ("backward", "R")]:
        raw = read(dest / direction / "RESULT.json")
        if [f["frame"] for f in raw["frames"]] != list(range(count)):
            raise ValueError("Invalid SAM frame order")
        for frame in raw["frames"]:
            f = frame["frame"]
            with np.load(
                dest / direction / "masks" / f"{f:05d}.npz", allow_pickle=False
            ) as z:
                (ids, packed, ms) = (z["ids"], z["packed"], z["shape"])
                if (
                    list(ms[1:]) != shape
                    or ids.tolist() != frame["ids"]
                    or packed.shape != (len(ids), shape[0], (shape[1] + 7) // 8)
                ):
                    raise ValueError("Invalid mask shape/index")
                area = (
                    np.unpackbits(packed, axis=2)[:, :, : shape[1]]
                    .sum(axis=(1, 2))
                    .tolist()
                )
                if area != frame["areas"]:
                    raise ValueError("Mask area mismatch")
                for row in by_frame.get(f, []):
                    rec = records.setdefault(
                        (f, row["source_index"]),
                        dict(
                            frame=f,
                            source_index=row["source_index"],
                            pose_id=row.get("physical_id"),
                            status=row["status"],
                        ),
                    )
                    rec[prefix] = mask_match(
                        row["detection"], packed, ids, tuple(shape), prefix, CFG
                    )
    result = reassociate(tracks, ledger, comparison, list(records.values()), CFG)
    result.update(
        video=str(video),
        video_sha256=comparison["source_video_sha256"],
        frame_count=count,
        mask_evidence=list(records.values()),
    )
    observed = canonical_observations(result, ledger)
    observed.update(shape=shape, fps=fps, stage="initial_candidates_not_final_count")
    write(dest / "association.json", result)
    write(dest / "candidate_observations.json", observed)
    return observed


from evaluation.detection.segmentation import run_direction
