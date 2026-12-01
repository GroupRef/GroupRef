from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import cv2
import hashlib
import json
import numpy as np
import os
import time
import traceback


def config(checkpoint):
    import sam3.model_builder

    runtime = Path(sam3.model_builder.__file__).resolve()
    return dict(
        segmentation_model="SAM3.1-multiplex",
        fallback_model=None,
        allow_cross_model_cache_reuse=False,
        dinov2_enabled=False,
        checkpoint=dict(path=str(Path(checkpoint).resolve()), sha256=sha(checkpoint)),
        runtime_source_sha256={str(runtime): sha(runtime)},
    )


def validate_config(value):
    if (
        value["segmentation_model"] != "SAM3.1-multiplex"
        or value["fallback_model"] is not None
        or value["allow_cross_model_cache_reuse"]
        or value["dinov2_enabled"]
    ):
        raise ValueError("Local refinement requires the frozen SAM3.1-only contract")
    if sha(value["checkpoint"]["path"]) != value["checkpoint"]["sha256"]:
        raise ValueError("Local segmentation checkpoint changed")
    for path, expected in value["runtime_source_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Local segmentation runtime changed")
    return True


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2) + "\n")


def core(mask, b):
    (x, y, X, Y) = b
    (x, X) = (int(np.ceil(x + 0.35 * (X - x))), int(np.floor(x + 0.65 * (X - x))))
    (y, Y) = (int(np.ceil(y + 0.35 * (Y - y))), int(np.floor(y + 0.65 * (Y - y))))
    roi = mask[
        max(0, y) : min(mask.shape[0], Y + 1), max(0, x) : min(mask.shape[1], X + 1)
    ]
    return float(roi.mean()) if roi.size else None


def support(mask, points, radius=2):
    vals = []
    for x, y in points:
        (x, y) = (round(x), round(y))
        a = mask[
            max(0, y - radius) : min(mask.shape[0], y + radius + 1),
            max(0, x - radius) : min(mask.shape[1], x + radius + 1),
        ]
        vals.append(bool(a.any()))
    return float(np.mean(vals)) if vals else None


def _start_probe(a):
    if not 20 <= a.memory_gib <= 28:
        raise ValueError("Frozen local SAM working-memory budget must be 20 to 28 GiB")
    c = read(a.config)
    validate_config(c)
    plans = read(a.plan)
    p = next(
        (
            p
            for p in plans["plans"]
            if p["model"] == a.model and p["sample_id"] == a.sample
        )
    )
    assert sha(p["video"]) == p["video_sha256"]
    tasks = [t for t in p["tasks"] if t["frame"] in a.frames]
    assert tasks and len(tasks) <= 8
    a.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    started = time.time()
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(
        a.memory_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0
    )
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    cfg = dict(
        checkpoint_path=c["checkpoint"]["path"],
        max_num_objects=16,
        multiplex_count=16,
        use_fa3=False,
        use_rope_real=False,
        compile=False,
        warm_up=False,
        default_output_prob_thresh=0.5,
        async_loading_frames=False,
    )
    receipt = dict(
        state="initializing",
        model_family="SAM3.1-multiplex",
        checkpoint=c["checkpoint"],
        config=cfg,
        plan=str(a.plan),
        plan_sha256=sha(a.plan),
        source_video=p["video"],
        video_sha256=p["video_sha256"],
        code_sha256=sha(__file__),
        runtime_source_sha256=c["runtime_source_sha256"],
        gpu_visible=os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
        allocator_limit_gib=a.memory_gib,
        prompt_box_encoding="two original corners with labels 2 and 3; unchanged original positive/negative points",
        object_id_is_local_prompt_handle=True,
        expected=len(tasks),
        reference_used=False,
        target_used=False,
        labels_used=False,
        SAM21_loaded=False,
        SAM21_fallback=False,
    )
    save(a.output / "RUN.json", receipt)
    load_audit = []
    original = torch.nn.Module.load_state_dict

    def audit(module, *args, **kwargs):
        r = original(module, *args, **kwargs)
        ps = set(dict(module.named_parameters()))
        load_audit.append(
            dict(
                module=type(module).__name__,
                missing_keys=r.missing_keys,
                unexpected_keys=r.unexpected_keys,
                missing_parameters=sorted(ps.intersection(r.missing_keys)),
            )
        )
        return r

    torch.nn.Module.load_state_dict = audit
    try:
        predictor = build_sam3_multiplex_video_predictor(**cfg)
    finally:
        torch.nn.Module.load_state_dict = original
    save(a.output / "CHECKPOINT_LOAD_AUDIT.json", load_audit)
    assert load_audit and (not load_audit[-1]["missing_parameters"])
    init = predictor.model.init_state

    def compatible_init(*args, offload_state_to_cpu=False, **kwargs):
        assert offload_state_to_cpu is False
        return init(*args, **kwargs)

    predictor.model.init_state = compatible_init
    receipt["model_load_seconds"] = time.time() - started
    save(a.output / "RUN.json", receipt)
    return p, tasks, predictor, receipt, started


def probe_single(a):
    import torch

    p, tasks, predictor, receipt, started = _start_probe(a)
    rows = []
    cap = cv2.VideoCapture(p["video"])
    images = {}
    for frame in sorted(set((t["frame"] for t in tasks))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        (ok, img) = cap.read()
        assert ok
        images[frame] = img
    cap.release()
    for i, t in enumerate(tasks):
        session = None
        r = dict(
            observation_id=t["observation_id"],
            frame=t["frame"],
            source_role=t["source_role"],
            original_task=t,
            checkpoint_sha256=receipt["checkpoint"]["sha256"],
            video_sha256=p["video_sha256"],
            model_family="SAM3.1-multiplex",
            accepted_for_association=False,
        )
        try:
            image = images[t["frame"]]
            r["decoded_bgr_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            (x, y, X, Y) = t["prompt_box"]
            points = [[x, y], [X, Y]] + t["positive_points"] + t["negative_points"]
            labels = (
                [2, 3]
                + [1] * len(t["positive_points"])
                + [0] * len(t["negative_points"])
            )
            source_points = points
            points = [[px / image.shape[1], py / image.shape[0]] for (px, py) in points]
            r["source_pixel_points"] = source_points
            r["point_coordinate_conversion"] = (
                "source x/W,y/H; SAM3.1 interactivity multiplies by model.image_size"
            )
            session = predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=p["video"],
                    offload_video_to_cpu=True,
                )
            )["session_id"]
            request = dict(
                type="add_prompt",
                session_id=session,
                frame_index=t["frame"],
                points=points,
                point_labels=labels,
                obj_id=1,
                rel_coordinates=True,
            )
            r["request"] = {k: v for (k, v) in request.items() if k != "session_id"}
            response = predictor.handle_request(request)
            outputs = response["outputs"]
            assert response["frame_index"] == t["frame"]
            assert outputs is not None
            first_arrays = {
                k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                for (k, v) in outputs.items()
                if v is not None
            }
            first_file = a.output / f"initial_outputs_{i:03d}.npz"
            np.savez_compressed(first_file, **first_arrays)
            r["initial_outputs_file"] = str(first_file)
            r["initial_outputs_sha256"] = sha(first_file)
            r["initial_output_ids"] = first_arrays["out_obj_ids"].tolist()
            r["api_calls"] = 1
            if len(first_arrays["out_obj_ids"]) == 0:
                response = predictor.handle_request(request)
                outputs = response["outputs"]
                assert response["frame_index"] == t["frame"]
                r["api_calls"] = 2
                r["empty_initial_cache_compatibility"] = (
                    "Same exact clear_old_points=True request resubmitted once; no runtime/weights/points/masks changed. _build_sam2_output requires cached_frame_outputs entry."
                )
            arrays = {
                k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                for (k, v) in outputs.items()
                if v is not None
            }
            raw_file = a.output / f"raw_outputs_{i:03d}.npz"
            np.savez_compressed(raw_file, **arrays)
            meta = {
                k: dict(
                    shape=list(v.shape),
                    dtype=str(v.dtype),
                    value=v.tolist() if v.size < 30 else None,
                )
                for (k, v) in arrays.items()
            }
            save(a.output / f"raw_outputs_{i:03d}.json", meta)
            r["raw_outputs_file"] = str(raw_file)
            r["raw_outputs_sha256"] = sha(raw_file)
            r["raw_output_metadata"] = meta
            masks = np.asarray(outputs["out_binary_masks"], bool)
            ids = np.asarray(outputs["out_obj_ids"])
            idx = np.flatnonzero(ids == 1)
            assert len(idx) == 1, meta
            mask = masks[int(idx[0])]
            assert mask.shape == image.shape[:2] and mask.any()
            scores = np.asarray(outputs.get("out_probs", [])).tolist()
            file = a.output / f"mask_{i:03d}.npz"
            np.savez_compressed(
                file, packed=np.packbits(mask, axis=-1), shape=np.array(mask.shape)
            )
            (ys, xs) = np.nonzero(mask)
            bb = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
            owned = [
                dict(face_index=f["face_index"], core=core(mask, f["box"]))
                for f in t["owned_faces"]
            ]
            foreign = [
                dict(
                    face_index=f["face_index"],
                    owner_observation=f["owner_observation"],
                    core=core(mask, f["box"]),
                )
                for f in t["foreign_faces"]
            ]
            bs = support(mask, t["body_points"])
            neg = support(mask, t["negative_points"], 0)
            reasons = []
            if bs is None or bs < 0.8:
                reasons.append("insufficient_body_support")
            if any((v["core"] is None or v["core"] < 0.7 for v in owned)):
                reasons.append("owned_face_not_supported")
            if any((v["core"] is None or v["core"] > 0.05 for v in foreign)):
                reasons.append("foreign_face_contamination")
            if neg is not None and neg > 0:
                reasons.append("negative_point_captured")
            r.update(
                state="complete",
                mask_file=str(file),
                mask_sha256=sha(file),
                mask_bbox=bb,
                mask_pixels=int(mask.sum()),
                output_object_ids=ids.tolist(),
                out_probs=scores,
                out_probs_semantics="SAM3.1 output probability, not asserted equivalent to SAM2.1 IoU score",
                body_support=bs,
                owned_face_coverage=owned,
                foreign_face_coverage=foreign,
                negative_point_capture=neg,
                rejections=reasons,
                local_geometry_pass=not reasons,
                independent_quality_review_pending=True,
            )
            cv2.imwrite(str(a.output / f"frame_{t['frame']:03d}.png"), image)
            over = image.copy()
            over[mask] = (over[mask] * 0.55 + np.array([255, 160, 0]) * 0.45).astype(
                np.uint8
            )
            cv2.rectangle(
                over, (bb[0], bb[1]), (bb[2] - 1, bb[3] - 1), (255, 160, 0), 2
            )
            cv2.imwrite(
                str(a.output / f"overlay_{i:03d}.jpg"),
                over,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
        except Exception:
            r.update(
                state="failed",
                traceback=traceback.format_exc(),
                fallback_attempted=False,
            )
        finally:
            if session is not None:
                predictor.handle_request(dict(type="close_session", session_id=session))
        rows.append(r)
        save(a.output / "rows.json", rows)
        save(
            a.output / "STATUS.json",
            dict(
                state="running",
                processed=len(rows),
                expected=len(tasks),
                failed=sum((r["state"] == "failed" for r in rows)),
                local_geometry_pass=sum(
                    (r.get("local_geometry_pass", False) for r in rows)
                ),
                max_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                max_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
            ),
        )
        print(
            json.dumps(
                {
                    k: r[k]
                    for k in [
                        "observation_id",
                        "frame",
                        "state",
                        "local_geometry_pass",
                        "rejections",
                    ]
                    if k in r
                }
            ),
            flush=True,
        )
    receipt.update(
        state="complete",
        processed=len(rows),
        failed=sum((r["state"] == "failed" for r in rows)),
        local_geometry_pass=sum((r.get("local_geometry_pass", False) for r in rows)),
        seconds=time.time() - started,
        max_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        max_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
    )
    save(a.output / "RUN.json", receipt)
    save(a.output / "STATUS.json", receipt)
    assert not receipt["failed"]


def _negative_points(task, seeds, competing, source):
    negatives = task["negative_points"]
    if not competing:
        return negatives, {}
    companions = [
        pt for other in seeds if other is not task for pt in other["positive_points"]
    ]
    assert all(
        np.linalg.norm(np.asarray(p) - np.asarray(q)) > 1e-6
        for p in task["positive_points"]
        for q in companions
    ), "Conflicting automatic positive/negative coordinates"
    return negatives + companions, dict(
        additional_negative_points=companions, additional_negative_source=source
    )


def probe_joint(a, *, competing=False):
    import torch

    p, tasks, predictor, receipt, started = _start_probe(a)
    rows = []
    cap = cv2.VideoCapture(p["video"])
    images = {}
    for f in sorted(set((t["frame"] for t in tasks))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        (ok, im) = cap.read()
        assert ok
        images[f] = im
    cap.release()
    for f in sorted(images):
        session = None
        seeds = sorted(
            [t for t in tasks if t["frame"] == f],
            key=lambda t: 0 if t["source_role"] == "unconfirmed_secondary" else 1,
        )
        assert len(seeds) == 2
        try:
            session = predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=p["video"],
                    offload_video_to_cpu=True,
                )
            )["session_id"]
            st = predictor._get_session(session)["state"]
            assert f not in st["cached_frame_outputs"]
            st["cached_frame_outputs"][f] = {}
            requests = []
            for oi, t in enumerate(seeds, 1):
                im = images[f]
                (x, y, X, Y) = t["prompt_box"]
                negative_points, audit = _negative_points(
                    t,
                    seeds,
                    competing,
                    "Other independent same-frame observation original automatic positive points",
                )
                source_points = (
                    [[x, y], [X, Y]] + t["positive_points"] + negative_points
                )
                points = [
                    [px / im.shape[1], py / im.shape[0]] for (px, py) in source_points
                ]
                labels = (
                    [2, 3]
                    + [1] * len(t["positive_points"])
                    + [0] * len(negative_points)
                )
                req = dict(
                    type="add_prompt",
                    session_id=session,
                    frame_index=f,
                    points=points,
                    point_labels=labels,
                    obj_id=oi,
                    rel_coordinates=True,
                )
                response = predictor.handle_request(req)
                outputs = response["outputs"]
                requests.append(
                    dict(
                        source_pixel_points=source_points,
                        **audit,
                        request={k: v for (k, v) in req.items() if k != "session_id"},
                    )
                )
                arrays = {
                    k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                    for (k, v) in outputs.items()
                    if v is not None
                }
                np.savez_compressed(
                    a.output / f"step_frame{f}_object{oi}.npz", **arrays
                )
            arrays = {
                k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                for (k, v) in outputs.items()
                if v is not None
            }
            rf = a.output / f"raw_outputs_frame{f}.npz"
            np.savez_compressed(rf, **arrays)
            meta = {
                k: dict(
                    shape=list(v.shape),
                    dtype=str(v.dtype),
                    value=v.tolist() if v.size < 30 else None,
                )
                for (k, v) in arrays.items()
            }
            save(a.output / f"raw_outputs_frame{f}.json", meta)
            for oi, t in enumerate(seeds, 1):
                i = len(rows)
                ids = arrays["out_obj_ids"]
                ix = np.flatnonzero(ids == oi)
                assert len(ix) == 1
                mask = arrays["out_binary_masks"][int(ix[0])].astype(bool)
                assert mask.any()
                mf = a.output / f"mask_{i:03d}.npz"
                np.savez_compressed(
                    mf, packed=np.packbits(mask, axis=-1), shape=np.array(mask.shape)
                )
                (ys, xs) = np.nonzero(mask)
                bb = [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() + 1),
                    int(ys.max() + 1),
                ]
                owned = [
                    dict(face_index=v["face_index"], core=core(mask, v["box"]))
                    for v in t["owned_faces"]
                ]
                foreign = [
                    dict(
                        face_index=v["face_index"],
                        owner_observation=v["owner_observation"],
                        core=core(mask, v["box"]),
                    )
                    for v in t["foreign_faces"]
                ]
                bs = support(mask, t["body_points"])
                neg = support(mask, t["negative_points"], 0)
                reasons = []
                if bs is None or bs < 0.8:
                    reasons.append("insufficient_body_support")
                if any((v["core"] is None or v["core"] < 0.7 for v in owned)):
                    reasons.append("owned_face_not_supported")
                if any((v["core"] is None or v["core"] > 0.05 for v in foreign)):
                    reasons.append("foreign_face_contamination")
                if neg is not None and neg > 0:
                    reasons.append("negative_point_captured")
                r = dict(
                    observation_id=t["observation_id"],
                    frame=f,
                    source_role=t["source_role"],
                    original_task=t,
                    checkpoint_sha256=receipt["checkpoint"]["sha256"],
                    video_sha256=p["video_sha256"],
                    model_family="SAM3.1-multiplex",
                    accepted_for_association=False,
                    state="complete",
                    mask_file=str(mf),
                    mask_sha256=sha(mf),
                    mask_bbox=bb,
                    mask_pixels=int(mask.sum()),
                    decoded_bgr_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                    output_object_ids=ids.tolist(),
                    out_probs=arrays["out_probs"].tolist(),
                    body_support=bs,
                    owned_face_coverage=owned,
                    foreign_face_coverage=foreign,
                    negative_point_capture=neg,
                    rejections=reasons,
                    local_geometry_pass=not reasons,
                    raw_outputs_file=str(rf),
                    raw_outputs_sha256=sha(rf),
                    raw_output_metadata=meta,
                    request=requests[oi - 1]["request"],
                    source_pixel_points=requests[oi - 1]["source_pixel_points"],
                    joint_prompts=requests,
                    frame_cache_initialization="Empty output dictionary only; no mask/box/pixel fabricated",
                    native_multiobject_competition=True,
                )
                rows.append(r)
                over = im.copy()
                over[mask] = (
                    over[mask] * 0.55 + np.array([255, 160, 0]) * 0.45
                ).astype(np.uint8)
                cv2.rectangle(
                    over, tuple(bb[:2]), (bb[2] - 1, bb[3] - 1), (255, 160, 0), 2
                )
                cv2.imwrite(
                    str(a.output / f"overlay_{i:03d}.jpg"),
                    over,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                cv2.imwrite(str(a.output / f"frame_{f:03d}.png"), im)
                save(a.output / "rows.json", rows)
                print(
                    json.dumps(
                        {
                            k: r[k]
                            for k in [
                                "observation_id",
                                "frame",
                                "state",
                                "local_geometry_pass",
                                "rejections",
                            ]
                        }
                    ),
                    flush=True,
                )
        except Exception:
            rows.append(dict(frame=f, state="failed", traceback=traceback.format_exc()))
            save(a.output / "rows.json", rows)
        finally:
            if session is not None:
                predictor.handle_request(dict(type="close_session", session_id=session))
    receipt.update(
        state="complete",
        processed=len(rows),
        failed=sum((r["state"] == "failed" for r in rows)),
        local_geometry_pass=sum((r.get("local_geometry_pass", False) for r in rows)),
        seconds=time.time() - started,
        max_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        max_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
        joint_multiobject=True,
        cache_initialization_no_pixels=True,
        **({"mutual_positive_to_negative": True} if competing else {}),
    )
    save(a.output / "RUN.json", receipt)
    save(a.output / "STATUS.json", receipt)
    assert not receipt["failed"]


def probe_competing(a):
    return probe_joint(a, competing=True)


def probe_temporal(a, *, competing=False):
    import torch

    p, tasks, predictor, receipt, started = _start_probe(a)
    rows = []
    all_tasks = p["tasks"]
    second = sorted(
        [t for t in all_tasks if t["source_role"] == "unconfirmed_secondary"],
        key=lambda t: t["frame"],
    )
    anchors = [t for t in second if t["owned_faces"]]
    pairs = [
        (x, y) for (x, y) in zip(anchors, anchors[1:]) if y["frame"] - x["frame"] == 2
    ]
    assert len(pairs) == 1
    (left, right) = pairs[0]
    frames = sorted(
        {
            t["frame"]
            for t in all_tasks
            if left["frame"] <= t["frame"] <= right["frame"] + 1
        }
    )
    assert len(frames) <= 4
    cap = cv2.VideoCapture(p["video"])
    images = {}
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        (ok, im) = cap.read()
        assert ok
        images[f] = im
    cap.release()
    runs = []
    for direction, seed, order in [
        ("forward", left, frames),
        ("backward", right, list(range(right["frame"], left["frame"] - 1, -1))),
    ]:
        dest = a.output / ("case000_" + direction)
        dest.mkdir()
        session = None
        companions = [
            t
            for t in all_tasks
            if t["frame"] == seed["frame"] and t["source_role"] == "primary"
        ]
        assert len(companions) == 1
        seeds = [seed, companions[0]]
        window = dict(
            direction=direction,
            model=a.model,
            sample_id=a.sample,
            source_video=p["video"],
            source_video_sha256=p["video_sha256"],
            ordered_source_frames=order,
            source_frame_bgr_sha256=[
                hashlib.sha256(images[f].tobytes()).hexdigest() for f in order
            ],
            seed_observations=[t["observation_id"] for t in seeds],
            seed_frame=seed["frame"],
            seed_observation=seed["observation_id"],
            object_ids=[1, 2],
            object_indices=[0, 1],
            outputs=[],
            state="running",
            model_family="SAM3.1-multiplex",
            seed_source="Actual same-checkpoint point/box inference; no SAM2 masks",
            conditioning_is_not_propagation_success=True,
            checkpoint_sha256=receipt["checkpoint"]["sha256"],
        )
        try:
            session = predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=p["video"],
                    offload_video_to_cpu=True,
                )
            )["session_id"]
            st = predictor._get_session(session)["state"]
            assert all((f not in st["cached_frame_outputs"] for f in order))
            st["cached_frame_outputs"].update({f: {} for f in order})
            window["empty_output_cache_initialized_frames"] = order
            window["cache_initialization_contains_no_masks"] = True
            for oi, t in enumerate(seeds, 1):
                im = images[t["frame"]]
                (x, y, X, Y) = t["prompt_box"]
                negative_points, audit = _negative_points(
                    t,
                    seeds,
                    competing,
                    "Other independent same-frame original positive points",
                )
                source_points = (
                    [[x, y], [X, Y]] + t["positive_points"] + negative_points
                )
                points = [
                    [px / im.shape[1], py / im.shape[0]] for (px, py) in source_points
                ]
                labels = (
                    [2, 3]
                    + [1] * len(t["positive_points"])
                    + [0] * len(negative_points)
                )
                req = dict(
                    type="add_prompt",
                    session_id=session,
                    frame_index=t["frame"],
                    points=points,
                    point_labels=labels,
                    obj_id=oi,
                    rel_coordinates=True,
                )
                for attempt in range(2):
                    response = predictor.handle_request(req)
                    outs = response["outputs"]
                    arr = {
                        k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                        for (k, v) in outs.items()
                        if v is not None
                    }
                    np.savez_compressed(
                        dest / f"seed_object{oi}_attempt{attempt}.npz", **arr
                    )
                    if oi in arr["out_obj_ids"]:
                        break
                assert oi in arr["out_obj_ids"]
                save(
                    dest / f"prompt_{oi}.json",
                    dict(
                        task=t,
                        source_pixel_points=source_points,
                        **audit,
                        request={k: v for (k, v) in req.items() if k != "session_id"},
                    ),
                )

            def output(f, outs, seed_output=False):
                arr = {
                    k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                    for (k, v) in outs.items()
                    if v is not None
                }
                np.savez_compressed(dest / f"raw_{f:05d}.npz", **arr)
                ids = arr["out_obj_ids"]
                ix = [list(ids).index(z) for z in [1, 2]]
                mm = arr["out_binary_masks"][ix].astype(bool)
                assert mm.shape == (2, p["height"], p["width"])
                mf = dest / f"masks_{f:05d}.npz"
                np.savez_compressed(
                    mf, packed=np.packbits(mm, axis=-1), shape=np.array(mm.shape)
                )
                rr = dict(
                    source_frame=f,
                    index_in_sequence=order.index(f),
                    is_conditioning_frame=f == seed["frame"],
                    mask_file=str(mf),
                    mask_sha256=sha(mf),
                    mask_shape=list(mm.shape),
                    area=int(mm[0].sum()),
                    companion_area=int(mm[1].sum()),
                    mask_overlap_pixels=int((mm[0] & mm[1]).sum()),
                    actual_model_prediction=True,
                    source_bgr_sha256=hashlib.sha256(images[f].tobytes()).hexdigest(),
                    object_ids=[1, 2],
                    out_probs=arr["out_probs"][ix].tolist(),
                    raw_outputs_file=str(dest / f"raw_{f:05d}.npz"),
                )
                im = images[f].copy()
                im[mm[0]] = (im[mm[0]] * 0.5 + np.array([0, 200, 255]) * 0.5).astype(
                    np.uint8
                )
                im[mm[1]] = (im[mm[1]] * 0.5 + np.array([255, 100, 0]) * 0.5).astype(
                    np.uint8
                )
                cv2.imwrite(str(dest / f"overlay_{f:05d}.jpg"), im)
                window["outputs"] = [
                    x for x in window["outputs"] if x["source_frame"] != f
                ] + [rr]
                save(dest / "RESULT.json", window)

            output(seed["frame"], response["outputs"], True)
            request = dict(
                type="propagate_in_video",
                session_id=session,
                propagation_direction=direction,
                start_frame_index=seed["frame"],
                max_frame_num_to_track=len(order) - 1,
                force_tracker_propagation=True,
            )
            window["propagation_request"] = {
                k: v for (k, v) in request.items() if k != "session_id"
            }
            for response in predictor.handle_stream_request(request):
                f = int(response["frame_index"])
                assert f in order
                output(f, response["outputs"])
            assert sorted((x["source_frame"] for x in window["outputs"])) == sorted(
                order
            )
            window["outputs"].sort(key=lambda x: order.index(x["source_frame"]))
            window["state"] = "complete"
        except Exception:
            window.update(state="failed", failure=traceback.format_exc())
        finally:
            if session is not None:
                predictor.handle_request(dict(type="close_session", session_id=session))
            save(dest / "RESULT.json", window)
        runs.append(window)
        save(a.output / "ALL_RUNS.json", runs)
        print(
            json.dumps(
                dict(
                    direction=direction,
                    state=window["state"],
                    outputs=len(window["outputs"]),
                    failure=window.get("failure"),
                )
            ),
            flush=True,
        )
    receipt.update(
        state="complete",
        runs=len(runs),
        failures=sum((r["state"] != "complete" for r in runs)),
        seconds=time.time() - started,
        max_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        max_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
        policy_source="Reuse frozen endpoint_closure quality and independent target-competition; model-score threshold not transferred",
        geometry_masks_not_edited=True,
    )
    save(a.output / "RUN.json", receipt)
    save(a.output / "STATUS.json", receipt)
    assert receipt["failures"] == 0


def probe_temporal_competing(a):
    return probe_temporal(a, competing=True)


def windows(plan):
    by = defaultdict(list)
    for task in plan["tasks"]:
        by[task["frame"]].append(task)
    valid = [f for f in sorted(by) if len(by[f]) == 2]
    unsupported = [
        dict(
            frame=f,
            reason="frozen_two_body_local_proposal_requires_exactly_two_candidates",
            candidates=len(by[f]),
        )
        for f in by
        if f not in valid
    ]
    groups = []
    for frame in valid:
        if not groups or len(groups[-1]) >= 4 or frame != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(frame)
    return (groups, unsupported)


def run(plan, hypothesis_ledger, checkpoint, output, memory_gib=26):
    sam_local_single = probe_single
    sam_local_joint = probe_joint
    sam_local_competing = probe_competing
    sam_local_temporal = probe_temporal
    sam_local_temporal_competing = probe_temporal_competing
    from evaluation.detection.local_ownership_ops import (
        selection as local_component_selection,
    )

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    local_sam_pipeline_save(out / "SAM_CONFIG.json", config(checkpoint))
    local_sam_pipeline_save(out / "hypothesis_ledger.json", hypothesis_ledger)
    (groups, unsupported) = windows(plan)
    local_sam_pipeline_save(
        out / "WINDOWS.json",
        dict(windows=groups, unresolved=unsupported, all_observations_preserved=True),
    )
    completed = []
    for index, frames in enumerate(groups):
        folder = out / f"window_{index:03d}"
        folder.mkdir()
        selected = dict(
            plan,
            frames=frames,
            tasks=[t for t in plan["tasks"] if t["frame"] in frames],
        )
        local_sam_pipeline_save(folder / "PLAN.json", dict(plans=[selected]))
        priority = []
        args = dict(
            config=out / "SAM_CONFIG.json",
            plan=folder / "PLAN.json",
            model=plan["model"],
            sample=plan["sample_id"],
            frames=frames,
            memory_gib=memory_gib,
        )
        arms = [
            ("original_automatic_points", sam_local_single),
            ("joint_two_object_session", sam_local_joint),
            ("joint_competing_body_negatives", sam_local_competing),
        ]
        for arm, (name, module) in enumerate(arms):
            target = folder / f"static_{arm}"
            module(SimpleNamespace(**args, output=target))
            priority.append(dict(name=name, runs=[str(target)]))
        local_sam_pipeline_save(folder / "PRIORITY.json", priority)
        local_component_selection.select_spatial(
            SimpleNamespace(
                ledger=str(out / "hypothesis_ledger.json"),
                plan=str(folder / "PLAN.json"),
                priority_runs=str(folder / "PRIORITY.json"),
                out=str(folder / "spatial"),
            )
        )
        anchors = sorted(
            [
                t
                for t in selected["tasks"]
                if t["source_role"] == "unconfirmed_secondary" and t["owned_faces"]
            ],
            key=lambda t: t["frame"],
        )
        gaps = [
            (x, y)
            for (x, y) in zip(anchors, anchors[1:])
            if y["frame"] - x["frame"] == 2
        ]
        temporal = []
        if len(gaps) == 1:
            for arm, module in enumerate(
                [sam_local_temporal, sam_local_temporal_competing]
            ):
                target = folder / f"temporal_{arm}"
                module(SimpleNamespace(**args, output=target))
                temporal.append(str(target))
        receipt = dict(
            state="complete",
            temporal=temporal,
            spatial=str(folder / "spatial"),
            plan=str(folder / "PLAN.json"),
            unsupported_temporal_gap=len(gaps) != 1,
        )
        local_sam_pipeline_save(folder / "MODELS_DONE.json", receipt)
        completed.append(receipt)
    result = dict(
        state="complete",
        windows=completed,
        unresolved=unsupported,
        candidate_evidence_only=True,
        final_ownership_installed=False,
    )
    local_sam_pipeline_save(out / "MODEL_STATUS.json", result)
    return result


from evaluation.detection.observations import read
from evaluation.detection.observations import observation_contract_sha as sha
from evaluation import save as local_sam_pipeline_save
