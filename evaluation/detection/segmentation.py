from pathlib import Path
import argparse
import collections
import copy
import cv2
import hashlib
import json
import numpy as np
import os
import time
import traceback


def install(predictor, audit_path):
    wrapped = predictor.model.tracker
    tracker = wrapped._reset_tracking_results.__self__
    tracker._condition_retention_audit = str(audit_path)
    cls = type(tracker)
    if getattr(cls, "_condition_retention_installed", False):
        return
    original = cls._reset_tracking_results

    def reset(self, state):
        candidates = set()
        for name in ("point_inputs_per_obj", "mask_inputs_per_obj"):
            for values in state[name].values():
                candidates.update(values)
        outputs = state["output_dict"]
        valid = sorted(
            (f for f in candidates if f in outputs["non_cond_frame_outputs"])
        )
        if not outputs["cond_frame_outputs"] and valid:
            for frame in valid:
                outputs["cond_frame_outputs"][frame] = outputs[
                    "non_cond_frame_outputs"
                ].pop(frame)
                state["consolidated_frame_inds"]["cond_frame_outputs"].add(frame)
                state["consolidated_frame_inds"]["non_cond_frame_outputs"].discard(
                    frame
                )
                for values in state["output_dict_per_obj"].values():
                    if frame in values["non_cond_frame_outputs"]:
                        values["cond_frame_outputs"][frame] = values[
                            "non_cond_frame_outputs"
                        ].pop(frame)
            path = Path(self._condition_retention_audit)
            records = json.loads(path.read_text()) if path.exists() else []
            records.append(dict(ids=list(state["obj_ids"]), real_input_frames=valid))
            path.write_text(json.dumps(records, indent=2))
            return
        return original(self, state)

    cls._reset_tracking_results = reset
    cls._condition_retention_installed = True


from evaluation.models import preserve_autocast

CACHE = {}


def acquire(config):
    import torch
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    key = repr(sorted(config.items()))
    t = time.perf_counter()
    if key not in CACHE:
        torch.manual_seed(0)
        audit = []
        original = torch.nn.Module.load_state_dict

        def audited(module, *a, **kw):
            r = original(module, *a, **kw)
            params = set(dict(module.named_parameters()))
            audit.append(
                dict(
                    module=type(module).__name__,
                    missing_keys=r.missing_keys,
                    unexpected_keys=r.unexpected_keys,
                    missing_parameters=sorted(params.intersection(r.missing_keys)),
                )
            )
            return r

        torch.nn.Module.load_state_dict = audited
        try:
            p = build_sam3_multiplex_video_predictor(**config)
        finally:
            torch.nn.Module.load_state_dict = original
        assert audit and (not audit[-1]["missing_parameters"])
        CACHE[key] = (
            p,
            audit,
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all(),
            p.model.init_state,
        )
        reused = False
    else:
        reused = True
    (p, audit, cpu, gpu, init) = CACHE[key]
    p.model.init_state = init
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state_all(gpu)
    torch.set_autocast_enabled("cuda", True)
    torch.set_autocast_dtype("cuda", torch.bfloat16)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return (
        p,
        copy.deepcopy(audit),
        dict(reused_model=reused, acquire_seconds=time.perf_counter() - t),
    )


from evaluation import digest as sha256


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


@preserve_autocast
def run_direction(video, checkpoint, output, direction):
    video, checkpoint = str(video), str(checkpoint)
    if direction not in ("forward", "backward"):
        raise ValueError("Invalid propagation direction")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise ValueError("Cannot open input video")
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    seed_frame = 0 if direction == "forward" else expected_frames - 1
    config = dict(
        checkpoint_path=checkpoint,
        max_num_objects=16,
        multiplex_count=16,
        use_fa3=False,
        use_rope_real=False,
        compile=False,
        warm_up=False,
        default_output_prob_thresh=0.5,
        async_loading_frames=False,
    )
    import torch

    metadata = dict(
        status="initializing",
        video=video,
        video_sha256=sha256(video),
        checkpoint=checkpoint,
        checkpoint_sha256=sha256(checkpoint),
        config=config,
        prompt="person",
        target_count_used=False,
        direction=direction,
        seed_frame=seed_frame,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch_version=torch.__version__,
        script_sha256=sha256(__file__),
    )
    write_json(output / "RUN.json", metadata)
    predictor = None
    session = None
    try:
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        (predictor, load_audit, reuse) = acquire(config)
        metadata["model_reuse"] = reuse
        write_json(
            output / "CHECKPOINT_LOAD_AUDIT.json",
            dict(
                source="actual_first_load_audit",
                reused=reuse["reused_model"],
                records=load_audit,
            ),
        )
        original_init = predictor.model.init_state

        def compatible_init(*a, offload_state_to_cpu=False, **kw):
            if offload_state_to_cpu:
                raise ValueError("Multiplex does not support state CPU offload")
            return original_init(*a, **kw)

        predictor.model.init_state = compatible_init
        metadata["compatibility"] = "Drop unsupported offload_state_to_cpu=False only"
        print("MODEL_READY", time.time() - started, flush=True)
        session = predictor.handle_request(
            dict(type="start_session", resource_path=video, offload_video_to_cpu=True)
        )["session_id"]
        response = predictor.handle_request(
            dict(
                type="add_prompt",
                session_id=session,
                frame_index=seed_frame,
                text="person",
            )
        )
        print("PROMPT_READY", list(response["outputs"]), flush=True)
        frames = {}
        masks_path = output / "masks"
        masks_path.mkdir()

        def save_frame(frame, result):
            masks = np.asarray(result["out_binary_masks"], dtype=bool)
            ids = np.asarray(result["out_obj_ids"]).tolist()
            np.savez_compressed(
                masks_path / f"{frame:05d}.npz",
                ids=ids,
                packed=np.packbits(masks, axis=-1),
                shape=masks.shape,
            )
            frames[frame] = dict(
                frame=frame,
                ids=ids,
                scores=np.asarray(result["out_probs"]).tolist(),
                boxes_xywh_normalized=np.asarray(result["out_boxes_xywh"]).tolist(),
                areas=masks.sum(axis=(1, 2)).tolist(),
            )
            print(
                "FRAME",
                frame,
                "IDS",
                ids,
                "ELAPSED",
                round(time.time() - started, 2),
                flush=True,
            )
            write_json(
                output / "PROGRESS.json",
                dict(last_frame=frame, completed_frames=len(frames)),
            )

        save_frame(seed_frame, response["outputs"])
        metadata["seed_output_saved"] = True
        install(predictor, output / "CONDITION_RECOVERY.json")
        for response in predictor.handle_stream_request(
            dict(
                type="propagate_in_video",
                session_id=session,
                propagation_direction=direction,
                start_frame_index=seed_frame,
            )
        ):
            save_frame(int(response["frame_index"]), response["outputs"])
        predictor.handle_request(dict(type="close_session", session_id=session))
        cap = cv2.VideoCapture(video)
        expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        assert sorted(frames) == list(range(expected_frames)), (
            len(frames),
            expected_frames,
        )
        tracks = collections.defaultdict(list)
        for frame, row in sorted(frames.items()):
            for obj_id, area in zip(row["ids"], row["areas"]):
                if area > 0:
                    tracks[obj_id].append(frame)
        summary = dict(
            native_nonempty_track_count=len(tracks),
            track_frames={str(k): v for (k, v) in tracks.items()},
            frame_count_histogram=dict(
                collections.Counter(
                    (sum((a > 0 for a in row["areas"])) for row in frames.values())
                )
            ),
            expected_frames=expected_frames,
            fps=fps,
            physical_person_count=None,
            requires_visual_track_audit=True,
        )
        write_json(
            output / "RESULT.json",
            dict(
                metadata=metadata,
                summary=summary,
                frames=[frames[f] for f in sorted(frames)],
            ),
        )
        metadata.update(
            status="completed",
            elapsed_seconds=time.time() - started,
            summary=summary,
            result_sha256=sha256(output / "RESULT.json"),
        )
        write_json(output / "RUN.json", metadata)
        print("COMPLETED", json.dumps(summary), flush=True)
    except Exception:
        if predictor is not None and session is not None:
            try:
                predictor.handle_request(dict(type="close_session", session_id=session))
            except Exception:
                pass
        metadata.update(
            status="failed",
            elapsed_seconds=time.time() - started,
            error=traceback.format_exc(),
        )
        write_json(output / "RUN.json", metadata)
        raise


class SemanticFrames:

    def __init__(self, video, runtime, output, sequential=False, png=False):
        self.video = video
        self.runtime = runtime
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        self.sequential = sequential
        self.png = png

    @preserve_autocast
    def __call__(self, frame, prompt, image=None):
        key = (frame, prompt)
        if key in self.cache:
            return self.cache[key]
        pred = self.runtime.sam(32)
        if image is not None:
            ok = True
        elif self.sequential:
            from evaluation.detection.dense import read_frames

            image = read_frames(self.video, [frame])[frame]
            ok = True
        else:
            cap = cv2.VideoCapture(str(self.video))
            cap.set(1, frame)
            (ok, image) = cap.read()
            cap.release()
        if not ok:
            raise ValueError("Semantic evidence frame unavailable")
        path = self.output / (str(frame) + (".png" if self.png else ".jpg"))
        cv2.imwrite(
            str(path), image, [] if self.png else [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        sid = pred.handle_request(
            dict(
                type="start_session", resource_path=str(path), offload_video_to_cpu=True
            )
        )["session_id"]
        try:
            res = pred.handle_request(
                dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt)
            )["outputs"]
            masks = np.asarray(res["out_binary_masks"], bool)
            scores = np.asarray(res["out_probs"])
            if masks.ndim != 3 or tuple(masks.shape[1:]) != image.shape[:2]:
                raise ValueError("Semantic mask shape differs")
            np.savez_compressed(
                self.output / (str(frame) + "_" + prompt.replace(" ", "_") + ".npz"),
                packed=np.packbits(masks, axis=-1),
                shape=masks.shape,
                scores=scores,
            )
            self.cache[key] = (masks, scores)
            return self.cache[key]
        finally:
            pred.handle_request(dict(type="close_session", session_id=sid))


import tempfile
from evaluation.video import frames


@preserve_autocast
def semantic(video, observations, targets, prompts, runtime, output):
    import cv2

    if set(prompts) - {"person", "head", "snowman"}:
        raise ValueError("Unknown semantic probe")
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    targets = {str(k): list(map(int, v)) for (k, v) in targets.items()}
    needed = {f for values in targets.values() for f in values}
    ev = []
    predictor = runtime.sam(32)
    for f, im in frames(video, needed, observations["frame_count"]):
        parts = {}
        for prompt in prompts:
            with tempfile.TemporaryDirectory() as tmp:
                image = Path(tmp) / "frame.png"
                if not cv2.imwrite(str(image), im):
                    raise IOError("Cannot write segmentation input")
                sid = predictor.handle_request(
                    dict(
                        type="start_session",
                        resource_path=str(image),
                        offload_video_to_cpu=True,
                    )
                )["session_id"]
                try:
                    r = predictor.handle_request(
                        dict(
                            type="add_prompt",
                            session_id=sid,
                            frame_index=0,
                            text=prompt,
                        )
                    )["outputs"]
                    masks = np.asarray(r["out_binary_masks"], bool)
                    if masks.ndim != 3 or tuple(masks.shape[1:]) != im.shape[:2]:
                        raise ValueError(
                            "Semantic masks do not match decoded video dimensions"
                        )
                finally:
                    predictor.handle_request(dict(type="close_session", session_id=sid))
            np.savez_compressed(
                dest / f"{f}_{prompt}.npz",
                packed=np.packbits(masks, axis=-1),
                shape=masks.shape,
            )
            parts[prompt] = []
            for mi, mask in enumerate(masks):
                (yy, xx) = np.where(mask)
                if not len(xx):
                    continue
                supports = []
                for p in observations["persons"]:
                    b = p["frames"].get(str(f))
                    if b is None:
                        continue
                    (x, y, X, Y) = np.rint(b).astype(int)
                    x = max(0, x)
                    y = max(0, y)
                    X = min(im.shape[1], X)
                    Y = min(im.shape[0], Y)
                    n = int(mask[y:Y, x:X].sum())
                    supports.append(
                        dict(
                            pid=p["person_id"],
                            coverage=n / max(1, (X - x) * (Y - y)),
                            inside=n / max(1, int(mask.sum())),
                        )
                    )
                parts[prompt].append(
                    dict(
                        mask=mi,
                        box=[
                            int(xx.min()),
                            int(yy.min()),
                            int(xx.max() + 1),
                            int(yy.max() + 1),
                        ],
                        pixels=int(mask.sum()),
                        supports=supports,
                    )
                )
        ev.append(dict(frame=f, parts=parts))
    result = dict(targets=targets, frames=ev)
    (dest / "evidence.json").write_text(json.dumps(result, allow_nan=False))
    return result
