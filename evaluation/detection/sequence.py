from pathlib import Path
import numpy as np
from evaluation.models import preserve_autocast


@preserve_autocast
def run(source, ledger, runtime, body_encoder, output):
    source = Path(source)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    d = out / "evidence"
    d.mkdir()
    o = read(source / "observations.json")
    audit = temporal.decode_audit(o["video"])
    save(d / "ALL_DECODE_AUDIT.json", audit)
    save(d / "POSE_FRAGMENT_PROBE.json", temporal.pose_fragments(o, ledger))
    anchors = temporal.face_anchor_duplicates(o, ledger)
    save(d / "FACE_ANCHOR_DUPLICATE.json", anchors)
    save(d / "FLOW_ANCHOR.json", temporal.flow_anchors(o, anchors))
    save(
        d / "OCCLUSION_CYCLE_BRIDGE.json",
        temporal.occlusion_bridges(o, ledger, anchors),
    )
    infer = SemanticFrames(
        o["video"], runtime, d / "semantic_frames", sequential=True, png=True
    )
    sd = d / "shot_repair/current"
    if audit["wrong"]:
        shots.repair(o, ledger, body_encoder, infer, sd)
        models = runtime.video_models()
        (face_rows, face_vec) = shots.face_probe(
            o["video"], sd, models["det"], models["ada"]
        )
        rows = read(sd / "rows.json")
        with np.load(sd / "features.npz") as z:
            vec = z["vectors"].copy()
        linked = shots.link(rows, vec)
        save(sd / "LINKED.json", linked)
        save(
            sd / "EXISTING_TRACK_SPLIT_QUALITY.json",
            shots.split(
                o, rows, vec, face_vec, face_rows, [ledger["height"], ledger["width"]]
            ),
        )
        save(d / "STALE_CONSTANT_REGION.json", shots.stale(o, linked))
        save(d / "COVERAGE_PROBE.json", shots.coverage(o, linked, rows, face_rows))
        save(d / "BACKGROUND_PROBE.json", shots.background(o, rows, face_rows))
    else:
        for name in [
            "STALE_CONSTANT_REGION.json",
            "COVERAGE_PROBE.json",
            "BACKGROUND_PROBE.json",
        ]:
            save(d / name, [])
    surfaces = []
    short = []
    for p in o["persons"]:
        if p.get("role", "main") != "main":
            continue
        fs = sorted(map(int, p["frames"]))
        if len(fs) >= 3:
            frames = [fs[i] for i in np.linspace(0, len(fs) - 1, 3).astype(int)]
            surfaces.append(
                reflection.reflection(o, ledger, p["person_id"], frames, infer)
            )
        if 1 <= len(fs) <= 20:
            short.append(reflection.short_ownership(o, p["person_id"], fs, infer))
    save(d / "SURFACE_RELATION_PROBE.json", surfaces)
    save(d / "SHORT_OWNERSHIP_PROBE.json", short)
    save(d / "SEMANTIC_COMPLETE.json", dict(entities=len(surfaces)))
    save(d / "SHORT_COMPLETE.json", dict(entities=len(short)))
    final = out / "final"
    export(source, d, final, ledger)
    if audit["wrong"]:
        dense = out / "dense"
        dense_run(
            read(final / "observations.json"),
            read(final / "FRAME_OWNERSHIP.json"),
            sd,
            body_encoder,
            infer,
            dense,
        )
        dense_apply(final, dense)
    result = validate(final)
    save(final / "REGION_VALIDATION.json", result)
    o = read(final / "observations.json")
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=o["person_count"],
            regions=result["regions"],
            reference_used=False,
            labels_used=False,
        ),
    )
    return o


STAGES = (
    "temporal_repair",
    "conservative_temporal",
    "export_candidate",
    "shot_identity",
    "shot_context",
    "export_shots",
    "shot_clothing",
    "shot_color_test",
    "export_color",
    "recover_novel",
    "clipped_fragment",
    "export_shot_tracks",
    "background_recheck",
    "face_explanation",
    "border_sliver",
    "native_face_probe",
    "native_face_dense",
    "head_ownership",
    "native_pose_probe",
    "final_candidates",
    "occluded_support",
    "export_gap_masks",
)


def gap_pipeline_run(source, ledger, output, shot_directory=None, dense_directory=None):
    source = Path(source)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    shot_directory = Path(shot_directory) if shot_directory else None
    dense_directory = Path(dense_directory) if dense_directory else None
    save(
        out / "COHORT.json",
        [dict(id="video", source=str(source / "observations.json"))],
    )
    for stage in STAGES:
        save(out / "STAGE.json", dict(stage=stage, state="running"))
        GAP_STAGES[stage](out, ledger, shot_directory, dense_directory)
    receipt = read(out / "gap_mask_export_candidates.json")["rows"][0]
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=receipt["candidate"],
            output=receipt["output"],
            reference_used=False,
            labels_used=False,
        ),
    )
    return Path(receipt["output"])


def finish(output, ledger, infer, shot_directory=None, dense_directory=None):
    import numpy as np

    out = Path(output)
    shot_directory = Path(shot_directory) if shot_directory else None
    dense_directory = Path(dense_directory) if dense_directory else None

    def stage(name, d=None):
        GAP_STAGES[name](d or out, ledger, shot_directory, dense_directory)

    stage("refine_tracks")
    short = read(out / "short_track_scale.json")
    r = read(out / "gap_mask_export_candidates.json")["rows"][0]
    o = read(Path(r["output"]) / "observations.json")
    faces = read(out / "FACE_EXPLANATION_EVIDENCE.json")
    counts = {x["pid"]: len(x["votes"]) for x in faces[0]["evidence"]} if faces else {}
    acts = short["rows"][0]["actions"]
    seen = {a["person"] for a in acts}
    for p in o["persons"]:
        if (
            p.get("role", "main") == "main"
            and len(p["frames"]) <= 2
            and (not counts.get(p["person_id"], 0))
            and (p["person_id"] not in seen)
        ):
            acts.append(
                dict(
                    person=p["person_id"],
                    reason="at most two frames without face support; preserve as unconfirmed",
                )
            )
    save(out / "short_track_confirmed.json", short)
    w = out / "reassociation"
    w.mkdir(exist_ok=True)
    if shot_directory is not None and (shot_directory / "face_probe.npz").exists():
        save(
            w / "COHORT.json",
            [dict(id="video", source=str(Path(r["output"]) / "observations.json"))],
        )
        for name in [
            "temporal_repair",
            "conservative_temporal",
            "export_candidate",
            "shot_identity",
            "shot_context",
            "shot_clothing",
            "shot_color_test",
            "recover_novel",
            "export_reassociated",
        ]:
            stage(name, w)
    else:
        save(w / "COHORT.json", [])
        for name in ["SHOT_IDENTITY_EVIDENCE", "SHOT_CLOTHING_EVIDENCE"]:
            save(w / (name + ".json"), [])
    stage("publish_reassociated")
    stage("split_tracks")
    E = {x["id"]: x for x in read(out / "SHOT_IDENTITY_EVIDENCE.json")}
    E.update({x["id"]: x for x in read(w / "SHOT_IDENTITY_EVIDENCE.json")})
    w10 = out / "recovery"
    w10.mkdir(exist_ok=True)
    save(w10 / "COHORT.json", read(w / "COHORT.json") or read(out / "COHORT.json"))
    save(w10 / "SHOT_IDENTITY_EVIDENCE.json", list(E.values()))
    from evaluation.detection.gap_stages.temporal import (
        recover_novel_single as recover_single,
    )

    recover_single(w10, ledger, shot_directory, dense_directory)
    stage("export_regions")
    stage("gap_identity")
    r = read(out / "region_export_candidates.json")["rows"][0]
    o = read(Path(r["output"]) / "observations.json")
    ref = out / "surface_reflection"
    ref.mkdir(exist_ok=True)
    evidence = []
    for p in o["persons"]:
        if (
            p.get("role", "main") != "main"
            or not p["frames"]
            or len(p["frames"]) >= 0.4 * o["frame_count"]
        ):
            continue
        fs = sorted(map(int, p["frames"]))
        fs = [fs[i] for i in sorted(set(np.linspace(0, len(fs) - 1, 3).astype(int)))]
        vv = []
        for f in fs:
            covers = {}
            for prompt in ["glass pane", "reflection of a person", "person"]:
                (masks, scores) = infer(f, prompt)
                dest = ref / "video" / (str(f) + "_" + prompt + ".npz")
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(
                    dest,
                    packed=np.packbits(masks, axis=-1),
                    shape=masks.shape,
                    scores=scores,
                )
                (x, y, X, Y) = np.rint(p["frames"][str(f)]).astype(int)
                (_, H, W) = masks.shape
                x = max(0, x)
                y = max(0, y)
                X = min(W, X)
                Y = min(H, Y)
                covers[prompt] = (
                    float(np.any(masks[:, y:Y, x:X], axis=0).mean())
                    if len(masks) and X > x and (Y > y)
                    else 0.0
                )
            vv.append(dict(frame=f, coverage=covers))
        evidence.append(dict(person=p["person_id"], frames=vv))
    save(ref / "video.json", evidence)
    stage("surface_decisions")
    stage("export_final")
    r = read(out / "final_export_candidates.json")["rows"][0]
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=r["candidate"],
            output=r["output"],
            reference_used=False,
            labels_used=False,
        ),
    )
    return Path(r["output"])


from evaluation import read
from evaluation import save
from evaluation.detection.segmentation import SemanticFrames
from evaluation.detection import dense as temporal
from evaluation.detection import fragments as reflection
from evaluation.detection import crossshot as shots
from evaluation.detection.ownership import export_repaired as export
from evaluation.detection.dense import run as dense_run
from evaluation.detection.dense import apply as dense_apply
from evaluation.detection.observations import validate
from evaluation.detection.gap_stages import temporal as gap_temporal
from evaluation.detection.gap_stages import visibility as gap_visibility
from evaluation.detection.gap_stages import exports as gap_exports

GAP_STAGES = {
    fn.__name__: fn
    for fn in (
        gap_temporal.temporal_repair,
        gap_temporal.conservative_temporal,
        gap_temporal.refine_tracks,
        gap_temporal.split_tracks,
        gap_temporal.shot_identity,
        gap_temporal.shot_context,
        gap_temporal.shot_clothing,
        gap_temporal.shot_color_test,
        gap_temporal.gap_identity,
        gap_temporal.recover_novel,
        gap_temporal.recover_novel_single,
        gap_temporal.surface_decisions,
        gap_visibility.background_recheck,
        gap_visibility.clipped_fragment,
        gap_visibility.border_sliver,
        gap_visibility.occluded_support,
        gap_visibility.face_explanation,
        gap_visibility.native_face_probe,
        gap_visibility.native_face_dense,
        gap_visibility.head_ownership,
        gap_visibility.native_pose_probe,
        gap_visibility.final_candidates,
        gap_exports.export_candidate,
        gap_exports.export_shots,
        gap_exports.export_color,
        gap_exports.export_shot_tracks,
        gap_exports.export_gap_masks,
        gap_exports.export_reassociated,
        gap_exports.publish_reassociated,
        gap_exports.export_regions,
        gap_exports.export_final,
    )
}
