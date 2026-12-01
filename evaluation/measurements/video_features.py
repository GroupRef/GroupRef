from pathlib import Path
import copy
import cv2
import json
import numpy as np
import os
import time
from evaluation.measurements import face as E
from evaluation.measurements import garment as G
from evaluation import ops as S05
from evaluation.ops import region_assignments


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def shot_cuts(obs, video):
    if "shot_boundary_seeds" not in obs:
        raise ValueError("Missing actual shot boundary evidence")
    seeds = obs["shot_boundary_seeds"]
    if not seeds:
        return []
    diff = []
    previous = None
    for f, im in frames(video, expected_count=obs["frame_count"]):
        gray = cv2.cvtColor(cv2.resize(im, (160, 90)), cv2.COLOR_BGR2GRAY).astype(float)
        diff.append(float(abs(gray - previous).mean()) if previous is not None else 0.0)
        previous = gray
    return S05.refine_boundaries(diff, seeds)


from evaluation.models import full_precision


@full_precision
def extract_video(
    video, region_dir, reference_faces, output, runtime, region_reader=None
):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    regions = region_reader if region_reader is not None else RegionStore(region_dir)
    obs = regions.observations
    (h, w) = obs["shape"]
    by_pid = {p["person_id"]: p for p in obs["persons"]}
    item = dict(video=str(video), expected_frames=obs["frame_count"])
    models = runtime.video_models()
    features = out / "features"
    features.mkdir(exist_ok=True)
    if not (features / "COMPLETE.json").exists():
        faces = {p["person_id"]: [] for p in obs["persons"]}
        wanted = {}
        for p in obs["persons"]:
            for f, b in p["frames"].items():
                wanted.setdefault(int(f), []).append((p["person_id"], b))
        cap = cv2.VideoCapture(item["video"])
        audit = []
        try:
            for f in range(item["expected_frames"]):
                (ok, im) = cap.read()
                if not ok:
                    raise ValueError("Video decode failed " + str(f))
                if f not in wanted:
                    continue
                people = sorted(wanted[f])
                ds = models["det"].detect(im)
                (pairs, checks) = region_assignments(ds, people, regions, f)
                audit.append(
                    dict(
                        frame=f,
                        assignments=[
                            dict(person=people[i][0], face=j) for (i, j, _) in pairs
                        ],
                        checks=checks,
                    )
                )
                for i, j, c in pairs:
                    (pid, box) = people[i]
                    d = ds[j]
                    if d["px"] < S05.FACE_ALIGN_PX:
                        continue
                    (aligned, kps) = E.align_5pt(im, d["kps"])
                    faces[pid].append(
                        dict(
                            aligned=aligned,
                            kps=kps,
                            frame=f,
                            det=d["det"],
                            px=d["px"],
                            x_center=(box[0] + box[2]) / 2,
                            face_box=d["box"],
                        )
                    )
            if cap.read()[0]:
                raise ValueError("Video frame count differs")
        finally:
            cap.release()
        refs = np.asarray(reference_faces, dtype=np.float32)
        queries = []
        rows = []
        slots = []
        face_log = {}
        for p in obs["persons"]:
            pid = p["person_id"]
            rr = faces[pid]
            q = None
            if (
                len(rr) >= S05.MIN_FACE_FRAMES
                and max((r["px"] for r in rr)) >= S05.SMALL_FACE_PX
            ):
                em = models["ada"].embed(
                    [r["aligned"] for r in rr], [r["kps"] for r in rr]
                )
                (v, pool) = S05.weighted_pool(
                    em, [r["det"] * min(1, r["px"] / S05.SOFT_FACE_PX) for r in rr]
                )
                if v is not None:
                    q = len(queries)
                    queries.append(v)
                    for r, e in zip(rr, em):
                        rows.append(
                            np.r_[q, r["frame"], r["x_center"], r["px"], r["det"], e]
                        )
            slots.append(dict(tids=[pid], q_index=q))
            face_log[str(pid)] = [
                {k: v for (k, v) in r.items() if k not in ["aligned", "kps"]}
                for r in rr
            ]
        q = np.stack(queries) if queries else np.empty((0, 512), np.float32)
        ff = np.stack(rows) if rows else np.empty((0, 517), float)
        np.savez_compressed(
            features / "identity.npz",
            queries=q,
            refs=refs,
            frames=ff,
            similarity=q @ refs.T,
        )
        dump(features / "meta.json", dict(slot_rows=slots))
        dump(features / "faces.json", face_log)
        dump(features / "assignments.json", audit)
        dump(
            features / "COMPLETE.json",
            dict(
                source="self_contained_final_regions",
                version=obs.get("algorithm_version", "unspecified"),
                time=time.time(),
            ),
        )
    faces = read(features / "faces.json")
    cuts = shot_cuts(obs, item["video"])
    clean = copy.deepcopy(obs)
    clean["persons"] = [p for p in clean["persons"] if p.get("role", "main") == "main"]
    for p in clean["persons"]:
        p.pop("frame_sources", None)
        p["source_person_id"] = p["person_id"]
    dump(out / "observations.json", clean)
    if not (out / "clothing.json").exists():
        scheduled = {}
        selection_audit = []

        def garment_support(pid, f, face_row):
            loaded = regions.get(pid, f)
            if loaded is None:
                return 0.0
            (mask, mb) = loaded
            box = by_pid[pid]["frames"][str(f)]
            (x, y, X, Y) = S05._clip_box(box, w, h)
            cm = np.zeros((Y - y, X - x), bool)
            (mx, my, mX, mY) = mb
            (l, t, r, b) = (max(x, mx), max(y, my), min(X, mX), min(Y, mY))
            if l < r and t < b:
                cm[t - y : b - y, l - x : r - x] = mask[
                    t - my : b - my, l - mx : r - mx
                ]
            (_, pad) = S05.letterbox_body(
                np.zeros((Y - y, X - x, 3), np.uint8), size=models["dino"].size
            )
            sm = G.letterbox_mask(cm, models["dino"].size, pad)
            weights = G.garment_weights(
                models["dino"].size,
                models["dino"].grid,
                pad,
                G.face_box_in_crop(face_row["face_box"], [x, y, X, Y]),
                sm,
            )
            return float(weights.sum())

        for p in clean["persons"]:
            pid = p["person_id"]
            rr = faces[str(pid)]
            by = {r["frame"]: r for r in rr}
            (selected, receipt) = budget_clothing(
                [p], [dict(track=pid, frame=f) for f in by], cuts, 16
            )
            chosen = [row["frame"] for row in selected]
            support = {f: garment_support(pid, f, by[f]) for f in chosen}
            valid = [f for f in chosen if support[f] > 0]
            invalid = [f for f in chosen if support[f] <= 0]
            replacements = []
            for missing in invalid:
                for f in sorted(
                    set(by) - set(chosen) - set(valid),
                    key=lambda f: (abs(f - missing), f),
                ):
                    if f not in support:
                        support[f] = garment_support(pid, f, by[f])
                    if support[f] > 0:
                        valid.append(f)
                        replacements.append(
                            dict(original_frame=missing, replacement_frame=f)
                        )
                        break
            selection_audit.append(
                dict(
                    person=pid,
                    original_frames=chosen,
                    selected_frames=sorted(valid),
                    excluded_empty_roi=invalid,
                    replacements=replacements,
                    support=support,
                )
            )
            if chosen and (not valid):
                dump(
                    out / "GARMENT_SELECTION.json",
                    dict(
                        protocol="same_entity_nonempty_garment_recovery_v1",
                        persons=selection_audit,
                    ),
                )
                selection_audit[-1][
                    "status"
                ] = "unobservable_garment_all_available_face_frames"
                selection_audit[-1]["technical_failure"] = False
            for f in sorted(valid):
                scheduled.setdefault(f, []).append((pid, by[f]))
        dump(
            out / "GARMENT_SELECTION.json",
            dict(
                protocol="same_entity_nonempty_garment_recovery_v1",
                persons=selection_audit,
            ),
        )
        people = {p["person_id"]: p for p in clean["persons"]}

        def requests():
            cap = cv2.VideoCapture(item["video"])
            try:
                for f in range(item["expected_frames"]):
                    (ok, im) = cap.read()
                    if not ok:
                        raise ValueError("Clothing video decode failed")
                    for pid, face_row in scheduled.get(f, []):
                        loaded = regions.get(pid, f)
                        if loaded is None:
                            raise ValueError("Selected region explicitly absent")
                        (mask, mb) = loaded
                        box = people[pid]["frames"][str(f)]
                        (x, y, X, Y) = S05._clip_box(box, w, h)
                        crop_mask = np.zeros((Y - y, X - x), bool)
                        (mx, my, mX, mY) = mb
                        (l, t, r, b) = (max(x, mx), max(y, my), min(X, mX), min(Y, mY))
                        if l < r and t < b:
                            crop_mask[t - y : b - y, l - x : r - x] = mask[
                                t - my : b - my, l - mx : r - mx
                            ]
                        yield (
                            dict(
                                track=pid, canonical_person=pid, frame=f, crop_box=box
                            ),
                            (
                                im[y:Y, x:X],
                                G.face_box_in_crop(face_row["face_box"], [x, y, X, Y]),
                                crop_mask,
                            ),
                        )
            finally:
                cap.release()

        records = []
        for meta, v in encode_stream(
            requests(), lambda batch: G.encode_batch(batch, models["dino"]), 8
        ):
            if v is None or not np.isfinite(v).all():
                raise ValueError("Clothing descriptor unavailable " + str(meta))
            records.append(dict(**meta, descriptor=v.tolist()))
        dump(out / "clothing.json", dict(records=records))
    return dict(case=str(out), protocol="base_refined-final-regions")


def extract(
    sample, regions, assets, output, reference_cache, device="cuda:0", runtime=None
):
    from evaluation.models import load_assets
    from evaluation.models import Runtime
    from evaluation.regions import RegionStore
    from evaluation.measurements.garment import extract_references
    from evaluation.measurements.quality import extract_quality
    from evaluation.metrics import score_features

    dest = Path(output)
    if dest.exists():
        raise FileExistsError(
            "Use an empty output directory; prior evidence is preserved"
        )
    store = RegionStore(regions)
    if store.observations["schema"] == "final-regions-v2":
        from evaluation.entities.regions import _sha256

        if _sha256(Path(sample["video"])) != store.observations["video_sha256"]:
            raise ValueError(
                "Region availability evidence belongs to a different video"
            )
    if "shot_boundary_seeds" not in store.observations:
        raise ValueError("Final regions lack shot boundary evidence")
    runtime = runtime or Runtime(load_assets(assets), device)
    dest.mkdir(parents=True)
    write = lambda name, x: (dest / name).write_text(
        json.dumps(x, indent=2, allow_nan=False)
    )
    stage = "references"
    try:
        unavailable = store.observations.get("unavailable_regions", {})
        availability = dict(
            schema=store.observations["schema"],
            observed_frames=sum(
                (len(p["frames"]) for p in store.observations["persons"])
            ),
            measured_regions=len(store.observations["regions"]),
            proven_unavailable_regions=len(unavailable),
            unavailable=unavailable,
            persons_preserved=True,
        )
        write("region_availability.json", availability)
        faces = extract_references(
            sample["references"], dest / "references", reference_cache, runtime
        )
        stage = "video_features"
        extract_video(sample["video"], regions, faces, dest / "case", runtime)
        stage = "quality"
        quality = extract_quality(sample["video"], runtime)
        write("quality_evidence.json", quality)
        write("quality.json", quality["raw"])
        stage = "aggregation"
        result = score_features(
            dest / "case", dest / "references/references.npz", dest / "quality.json"
        )
        write("seven.json", result)
        write(
            "COMPLETE.json",
            dict(
                stage="seven",
                protocol=result["protocol"],
                decode="sequential",
                fresh_features=True,
            ),
        )
        return result
    except Exception as error:
        write(
            "FAILED.json",
            dict(stage=stage, error_type=type(error).__name__, message=str(error)),
        )
        raise


from evaluation.video import budget_clothing
from evaluation.video import encode_stream
from evaluation.regions import RegionStore
from evaluation.video import frames
