from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import os
import time
import traceback


def run(backbone, assets, output, device="cuda:0"):
    b = Path(backbone)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    g = read(b / "body_graph.json")
    detail = read(b / "body_graph_details.json")
    reg = read(b / "regions/regions.json")
    rows = read(b / "region_features/rows.json")
    with np.load(b / "region_features/vectors.npz", allow_pickle=False) as data:
        vectors = data["vectors"].copy()
    ledger = read(b / "ledger.json")
    meta = read(b / "initial/candidate_observations.json")
    digest = hashlib.sha256()
    with Path(reg["video"]).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    reg["video_sha256"] = g["video_sha256"] = digest.hexdigest()
    base = endpoint_scope.endpoint_scope_infer(g, reg, vectors, rows)
    base["video_sha256"] = digest.hexdigest()
    save(out / "endpoint.json", base)
    evidence = dict(
        graph_details=detail,
        face_pairs=read(b / "dense_pairs.json"),
        cuts=read(b / "shots.json")["cuts"],
        ledger=ledger,
        face_rows=read(b / "heads/rows.json"),
    )
    color = local_color.compute(base, reg, ledger, b / "regions")
    save(out / "color.json", color)
    (cuts, cut_evidence) = shot_refinement.refine_cuts(reg["video"], evidence["cuts"])
    fragment = fragment_repair.refine(
        g,
        reg,
        vectors,
        rows,
        base,
        **evidence,
        color_evidence=color,
        variant="inherited",
    )
    scoped = duration_scope.apply_scope(
        g,
        reg,
        vectors,
        rows,
        fragment,
        cuts=cuts,
        frame_count=meta["frame_count"],
        fps=meta["fps"],
    )
    scoped.update(
        batch_receipt=dict(
            source_video=reg["video"],
            source_frame_count=meta["frame_count"],
            source_fps=meta["fps"],
        ),
        shot_boundary_evidence=cut_evidence,
    )
    save(out / "duration.json", scoped)
    (gg, dd, visibility) = raw_face_visibility.recover(
        g, detail, reg, scoped, read(b / "face/face_assignments.json"), ledger
    )
    face = face_scope.extract_scope(gg, dd, reg, scoped)
    face["raw_face_visibility"] = visibility
    clarity = face_scope.apply(scoped, face, "clarity")
    save(out / "clarity.json", clarity)
    associated = association_repair.refine(
        g, reg, vectors, rows, clarity, evidence, color, fps=meta["fps"]
    )
    save(out / "association.json", associated)
    owned = ownership_repair.repair(
        associated,
        g,
        reg,
        vectors,
        rows,
        ledger,
        fps=meta["fps"],
        source_owner_map={
            **base["body_observation_to_entity"],
            **base.get("secondary_observation_to_entity", {}),
        },
    )
    owned = ownership_repair.refine_transferred_boxes(owned, reg, ledger, b / "regions")
    ownership_repair.validate(associated, owned)
    owned = secondary_recovery.recover(owned, reg, rows, vectors, ledger)
    save(out / "ownership.json", owned)
    if cuts:
        (candidate, patch) = crossshot.evaluate(
            associated,
            g,
            reg,
            read(b / "region_spec.json"),
            detail,
            evidence["face_pairs"],
            evidence["face_rows"],
            cuts,
            b / "regions",
            assets["dino_body"],
            out / "crossshot",
            device=device,
        )
        trial = candidate["crossshot_candidate"]
        purity = (
            crossshot_purity.audit(
                associated,
                g,
                detail,
                read(b / "region_spec.json"),
                reg,
                patch,
                trial["merges"],
                evidence["face_pairs"]["pairs"],
                b / "regions",
                b / "face",
            )
            if trial["merges"]
            else dict(
                policy=crossshot_purity.POLICY, decisions=[], purity=[], face_rows=[]
            )
        )
        lookup = {(d["cut"], d["a"], d["b"]): d for d in purity["decisions"]}
        decisions = copy.deepcopy(trial["decisions"])
        groups = {e["id"]: {e["id"]} for e in associated["entities"]}
        for decision in decisions:
            if not decision["accepted"]:
                continue
            check = lookup[decision["cut"], decision["a"], decision["b"]]
            decision["role_validation"] = check
            decision["accepted"] = check["accepted"]
            decision["rejections"] += check["rejections"]
            if decision["accepted"]:
                a = next(
                    (k for (k, members) in groups.items() if decision["a"] in members)
                )
                other = next(
                    (k for (k, members) in groups.items() if decision["b"] in members)
                )
                if a != other:
                    groups[a] |= groups.pop(other)
        cross = crossshot.rematerialize(associated, groups, decisions, {})
        save(out / "crossshot_patch.json", patch)
        save(out / "crossshot_purity.json", purity)
    else:
        cross = copy.deepcopy(associated)
        cross["crossshot_candidate"] = dict(
            entity_map={str(e["id"]): e["id"] for e in associated["entities"]},
            merges=[],
            decisions=[],
            no_accepted_boundaries=True,
        )
    save(out / "crossshot.json", cross)
    current = scope_composition.merge(owned, associated, cross, reg)
    features = scope_features.extract(
        current, reg, g, detail, ledger, scoped, quality_cache=[face]
    )
    emergence = scope_emergence.extract_emergence(
        current, features, reg, g, detail, ledger
    )
    features = scope_emergence.apply_to_features(features, emergence)
    result = scope_policy.foreground_apply(current, features)
    save(out / "features.json", features)
    save(out / "emergence.json", emergence)
    save(out / "result.json", result)
    save(
        out / "STATUS.json",
        dict(
            status="complete",
            final_count_ready=False,
            next_stage="current_observation_geometry_recovery",
        ),
    )
    return result


def backbone_read(path):
    return json.loads(Path(path).read_text())


def backbone_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def backbone_run(video, assets, output, device="cuda:0"):
    import torch
    import cv2
    from evaluation.measurements.face import FaceDetector
    from evaluation.measurements.face import AdaFaceScorer

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    stage = "initial_detection"
    started = time.time()

    def status(name):
        nonlocal stage
        stage = name
        backbone_save(
            out / "STATUS.json",
            dict(
                stage=stage, status="running", started=started, final_count_ready=False
            ),
        )

    try:
        status("initial_detection")
        obs = detect(
            video, assets["pose"], assets["sam31"], out / "initial", device=device
        )
        status("video_face_evidence")
        torch.manual_seed(42)
        np.random.seed(42)
        ctx = int(device.split(":")[-1]) if device.startswith("cuda") else -1
        detector = FaceDetector(assets["scrfd"], ctx_id=ctx)
        encoder = AdaFaceScorer(assets["adaface"], device)
        extract_identity(video, obs, detector, encoder, out / "face")
        del detector, encoder
        status("local_ownership")
        local = audit(out / "initial", out / "face")
        backbone_save(out / "local.json", local)
        status("shot_boundaries")
        shots = ShotDetector(assets["shot_detector"]).detect(video, obs["frame_count"])
        backbone_save(out / "shots.json", shots)
        status("body_appearance")
        body_encoder = Dinov3Associator(str(assets["dino_body"]), device)
        geometry = lambda: Case(out / "initial", out / "face")
        meta = extract_appearance(geometry(), body_encoder, out / "body")
        status("body_regrouping")
        grouping = group(out / "body", shots["cuts"], geometry())
        backbone_save(out / "regroup.json", grouping)
        tracks = bridge(track(local, shots["cuts"]), shots["cuts"])
        backbone_save(out / "face_tracks.json", tracks)
        spec = head_evidence.regions(local, tracks, out / "initial")
        backbone_save(out / "region_spec.json", spec)
        status("head_and_dense_body_evidence")
        (head_rows, head_vectors) = head_evidence.extract_heads(
            video, spec, body_encoder, out / "heads"
        )
        pairs = physical_groups.head_pairs(spec, head_rows, head_vectors)
        with np.load(out / "body/appearance.npz", allow_pickle=False) as archive:
            pairs = physical_groups.local_pairs(pairs, spec, meta, archive)
        (pairs, missing) = score_face_pairs(pairs, spec, out / "face")
        pairs = score_body_pairs(
            pairs, spec, geometry(), body_encoder, out / "dense_body"
        )
        backbone_save(out / "dense_pairs.json", pairs)
        backbone_save(out / "unmeasurable_face_nodes.json", missing)
        fgraph = physical_groups.associate(
            pairs,
            spec,
            dict(width=obs["shape"][1], height=obs["shape"][0]),
            shots["cuts"],
            reciprocal=False,
        )
        backbone_save(out / "face_graph.json", fgraph)
        pose = backbone_read(out / "initial/pose.json")["tracks"]["detection_ledger"]
        index = {
            (r["frame"], r["physical_id"], r["source_index"]): r["detection"]
            for r in pose
            if r["status"] == "canonical"
        }
        raw = []
        for person in obs["persons"]:
            for frame, selected in person["selected_observations"].items():
                raw.append(
                    dict(
                        index[
                            int(frame), selected["pose_id"], selected["source_index"]
                        ],
                        pid=person["person_id"],
                        person_id=person["person_id"],
                        frame=int(frame),
                    )
                )
        raw.sort(key=lambda row: row["frame"])
        status("body_reconstruction")
        base = body_rebuild.rebuild(
            raw, spec["regions"], fgraph, pairs, shots["cuts"], grouping, meta
        )
        backbone_save(out / "body_rebuild.json", base)
        ledger = observation_ledger.export(
            base, obs, pose, backbone_read(out / "initial/association.json")
        )
        backbone_save(out / "ledger.json", ledger)
        status("frame_local_regions")
        region = body_regions.prepare(
            base, ledger, obs, spec, out / "initial", out / "regions"
        )
        backbone_save(out / "regions/regions.json", region)
        status("region_features")
        (frows, vectors) = region_features.region_features_extract(
            video,
            obs["frame_count"],
            region["rows"],
            out / "regions",
            body_encoder,
            out / "region_features",
        )
        status("global_body_graph")
        (result, detail) = body_graph.process(
            base,
            region,
            spec,
            ledger,
            shots["cuts"],
            pairs["pairs"],
            frows,
            vectors,
            out / "regions",
        )
        (result, detail) = body_memory.body_memory_process(
            result, detail, ledger, shots["cuts"], frows, vectors
        )
        backbone_save(out / "body_graph.json", result)
        backbone_save(out / "body_graph_details.json", detail)
        backbone_save(
            out / "STATUS.json",
            dict(
                stage="backbone_complete",
                status="complete",
                started=started,
                seconds=time.time() - started,
                final_count_ready=False,
                next_stage="geometry_recovery_and_final_scope",
            ),
        )
        return result
    except Exception as error:
        backbone_save(
            out / "STATUS.json",
            dict(
                stage=stage,
                status="failed",
                error=repr(error),
                traceback=traceback.format_exc(),
                started=started,
                final_count_ready=False,
            ),
        )
        raise


from evaluation.detection import foreground as endpoint_scope
from evaluation.detection import fragments as fragment_repair
from evaluation.detection import foreground as duration_scope
from evaluation.detection import shots as shot_refinement
from evaluation.detection.local_ownership_ops import selection as local_color
from evaluation.detection import face_tracking as raw_face_visibility
from evaluation.detection import face_tracking as face_scope
from evaluation.detection import conservation as association_repair
from evaluation.detection import conservation as ownership_repair
from evaluation.detection import conservation as secondary_recovery
from evaluation.detection import crossshot
from evaluation.detection import crossshot as crossshot_purity
from evaluation.detection import foreground as scope_composition
from evaluation.detection import foreground as scope_features
from evaluation.detection import foreground as scope_emergence
from evaluation.detection import foreground as scope_policy
from evaluation import read
from evaluation import save
from evaluation.detection.initial import detect
from evaluation.detection.face_tracking import extract_identity
from evaluation.detection.local_ownership_ops.ownership import audit
from evaluation.detection.appearance import Case
from evaluation.detection.appearance import extract as extract_appearance
from evaluation.detection.appearance import Dinov3Associator
from evaluation.detection.shots import ShotDetector
from evaluation.detection.tracking import group
from evaluation.detection.face_tracking import track
from evaluation.detection.face_tracking import bridge
from evaluation.detection import face_tracking as head_evidence
from evaluation.detection import tracking as physical_groups
from evaluation.detection import tracking as body_rebuild
from evaluation.detection import observations as observation_ledger
from evaluation.detection import tracking as body_regions
from evaluation.detection import appearance as region_features
from evaluation.detection import tracking as body_graph
from evaluation.detection import tracking as body_memory


from collections import defaultdict
from evaluation.models import full_precision


def score_face_pairs(pairs, spec, face_dir):
    from evaluation.detection.tracking import pool

    dest = copy.deepcopy(pairs)
    root = Path(face_dir)
    meta = json.loads((root / "meta.json").read_text())
    logs = json.loads((root / "face_assignments.json").read_text())
    query_person = {
        s["q_index"]: int(s["tids"][0])
        for s in meta["slot_rows"]
        if s["q_index"] is not None
    }
    by_frame = {
        (int(pid), int(row["frame"])): row
        for (pid, rows) in logs["faces"].items()
        for row in rows
    }
    lookup = {}
    with np.load(root / "identity.npz", allow_pickle=False) as archive:
        for row in archive["frames"]:
            face = by_frame.get((query_person[int(row[0])], int(row[1])))
            if face is None:
                continue
            key = (int(row[1]), tuple(face["face_box"]))
            weight = face["det"] * min(1, face["px"] / 80)
            if key not in lookup or weight > lookup[key][1]:
                lookup[key] = (row[5:].astype(np.float32), weight)
    (vectors, weights, missing) = (defaultdict(list), defaultdict(list), [])
    for region in spec["regions"]:
        found = lookup.get((region["frame"], tuple(region["face_box"])))
        if found is None:
            missing.append(region["node"])
        else:
            vectors[region["tracklet"]].append(found[0])
            weights[region["tracklet"]].append(found[1])
    pooled = {tid: pool(rows, weights[tid]) for (tid, rows) in vectors.items()}
    for pair in dest["pairs"]:
        (a, b) = (pair["a"], pair["b"])
        pair["video_face_cos"] = (
            float(pooled[a] @ pooled[b]) if a in pooled and b in pooled else None
        )
    dest.update(
        dense_face_feature_counts={str(k): len(v) for (k, v) in vectors.items()},
        reference_features_used=False,
    )
    return (dest, missing)


@full_precision
def score_body_pairs(pairs, spec, geometry, encoder, output):
    from evaluation.detection.tracking import pool

    groups = defaultdict(list)
    for region in spec["regions"]:
        groups[region["tracklet"]].append(region)
    chosen = []
    for regions in groups.values():
        regions.sort(key=lambda region: region["frame"])
        chosen.extend(
            (
                regions[i]
                for i in sorted(
                    set((round(q * (len(regions) - 1) / 4) for q in range(5)))
                )
            )
        )
    by_frame = defaultdict(list)
    for region in chosen:
        by_frame[region["frame"]].append(region)
    geometry.preload(by_frame)
    (images, records) = ([], [])
    try:
        for frame, regions in sorted(by_frame.items()):
            image = geometry.frame(frame)
            for region in regions:
                source = region["mask_source"]
                (ids, packed, height, width) = geometry.masks(
                    source["direction"], frame
                )
                bits = np.unpackbits(packed[ids.index(source["mask_id"])], axis=-1)[
                    ..., :width
                ].astype(bool)
                (ys, xs) = np.nonzero(bits)
                if not len(xs):
                    raise ValueError("Empty observed body mask")
                (x, right, y, bottom) = (
                    int(xs.min()),
                    int(xs.max()) + 1,
                    int(ys.min()),
                    int(ys.max()) + 1,
                )
                crop = image[y:bottom, x:right].copy()
                crop[~bits[y:bottom, x:right]] = 124
                images.append(crop)
                records.append(
                    dict(
                        node=region["node"],
                        tracklet=region["tracklet"],
                        frame=frame,
                        mask_source=source,
                        box=[x, y, right, bottom],
                    )
                )
        vectors = (
            encoder.embed(images, batch=24)
            if images
            else np.empty((0, 768), np.float32)
        )
        pooled = {}
        for tid in groups:
            rows = [
                vectors[i] for (i, row) in enumerate(records) if row["tracklet"] == tid
            ]
            pooled[tid] = pool(rows, [1] * len(rows))
        result = copy.deepcopy(pairs)
        for pair in result["pairs"]:
            pair["video_body_cos"] = float(pooled[pair["a"]] @ pooled[pair["b"]])
        dest = Path(output)
        dest.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(dest / "features.npz", vectors=vectors)
        (dest / "rows.json").write_text(json.dumps(records, allow_nan=False))
        return result
    finally:
        geometry.release()
