from copy import deepcopy
from importlib import import_module
from pathlib import Path
import hashlib
import math
import time
import traceback
from evaluation import read
from evaluation import save

ASSET_KEYS = (
    "pose",
    "sam31",
    "scrfd",
    "adaface",
    "shot_detector",
    "dino_body",
    "dino_garment",
)
NATIVE_FILES = (
    "NATIVE.json",
    "MASK_SUPPORT.json",
    "BODY.json",
    "SURFACES.json",
    "ANATOMY.json",
    "MIXED.json",
)


def _module(name):
    return import_module("evaluation." + name)


from evaluation import digest as _sha


def _attach_current_region_ledger(final, ledger_path):
    (final, ledger_path) = (Path(final), Path(ledger_path).resolve())
    observations = read(final / "observations.json")
    ledger = deepcopy(read(ledger_path))
    if ledger["video"] != observations["video"]:
        raise ValueError("Current region ledger video differs from final observations")
    if (
        "video_sha256" in observations
        and ledger["video_sha256"] != observations["video_sha256"]
    ):
        raise ValueError("Current region ledger video hash differs")
    for row in ledger["observations"]:
        descriptor = row.get("visible_region")
        if descriptor is not None:
            mask = Path(descriptor["mask_file"])
            if not mask.is_absolute():
                root = Path(ledger["source_root"])
                root = root if root.is_absolute() else ledger_path.parent / root
                mask = root / mask
            descriptor["mask_file"] = str(mask.resolve())
    ledger["current_region_source"] = dict(
        path=str(ledger_path), sha256=_sha(ledger_path)
    )
    snapshot = final / "SOURCE_REGION_LEDGER.json"
    if snapshot.exists():
        raise FileExistsError(snapshot)
    save(snapshot, ledger)
    observations["ledger_path"] = str(snapshot.resolve())
    observations["ledger_sha256"] = _sha(snapshot)
    save(final / "observations.json", observations)
    return snapshot


def _require(*paths):
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError("Missing required evidence: " + str(path))


class _Stages:

    def __init__(self, root):
        self.root = Path(root)
        self.stage = "preflight"
        self.started = time.time()

    def call(self, name, function, *, inputs=(), required=()):
        self.stage = name
        receipt = dict(
            stage=name, state="running", started=time.time(), final_count_ready=False
        )
        folder = self.root / "stages" / name
        save(self.root / "STATUS.json", receipt)
        save(folder / "STATUS.json", receipt)
        try:
            _require(*inputs)
            receipt["inputs"] = {str(Path(p).resolve()): _sha(p) for p in inputs}
            save(folder / "STATUS.json", receipt)
            result = function()
            _require(*required)
            if any((_sha(p) != digest for (p, digest) in receipt["inputs"].items())):
                raise ValueError("Stage modified an immutable input: " + name)
            receipt.update(state="complete", finished=time.time())
            save(folder / "STATUS.json", receipt)
            save(folder / "COMPLETE.json", receipt)
            return result
        except BaseException as error:
            receipt.update(
                state="failed", error=repr(error), traceback=traceback.format_exc()
            )
            save(folder / "STATUS.json", receipt)
            save(folder / "FAILED.json", receipt)
            raise

    def failed(self, error):
        receipt = dict(
            stage=self.stage,
            state="failed",
            error=repr(error),
            traceback=traceback.format_exc(),
            started=self.started,
            final_count_ready=False,
        )
        save(self.root / "STATUS.json", receipt)
        save(self.root / "FAILED.json", receipt)
        folder = self.root / "stages" / self.stage
        previous = (
            read(folder / "STATUS.json") if (folder / "STATUS.json").is_file() else {}
        )
        save(folder / "STATUS.json", dict(previous, **receipt))
        save(folder / "FAILED.json", dict(previous, **receipt))
        (folder / "COMPLETE.json").unlink(missing_ok=True)

    def complete(self, output, **extra):
        receipt = dict(
            state="complete",
            output=str(output),
            started=self.started,
            finished=time.time(),
            reference_used=False,
            labels_used=False,
            target_count_used=False,
            **extra
        )
        save(self.root / "STATUS.json", receipt)
        save(self.root / "COMPLETE.json", receipt)


def _assets(assets):
    result = {key: str(Path(assets[key]).expanduser().resolve()) for key in ASSET_KEYS}
    for key, path in result.items():
        if not Path(path).exists():
            raise FileNotFoundError(key + ": " + path)
    for key, width in (("dino_body", 768), ("dino_garment", 1024)):
        config = read(Path(result[key]) / "config.json")
        if config.get("hidden_size") != width or config.get("patch_size") != 16:
            raise ValueError(
                key + " must be DINOv3 ViT-" + ("B/16" if width == 768 else "L/16")
            )
        if "dinov3" not in str(config.get("model_type", "")).lower():
            raise ValueError(key + " is not a DINOv3 checkpoint")
    return result


def _shot_seeds(path, frame_count):
    shots = read(path)
    (scores, cuts) = (shots["scores"], shots["cuts"])
    if len(scores) != frame_count or not all(
        (
            isinstance(s, (int, float)) and math.isfinite(s) and (0 <= s <= 1)
            for s in scores
        )
    ):
        raise ValueError("Incomplete TransNet score evidence")
    if (
        not isinstance(cuts, list)
        or any((type(c) is not int for c in cuts))
        or cuts != sorted(set(cuts))
        or any((not 0 < c < frame_count or scores[c] <= 0.5 for c in cuts))
    ):
        raise ValueError("Invalid TransNet peak frames")
    runs = []
    for frame, score in enumerate(scores):
        if score > 0.5:
            if not runs or frame != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(frame)
    peaks = [max(run, key=lambda f: scores[f]) for run in runs]
    if cuts != [peak for peak in peaks if 0 < peak < frame_count]:
        raise ValueError("TransNet cuts do not match actual score peaks")
    return list(cuts)


def _accepted_shot_seeds(evidence, peaks):
    seeds = [
        row.get("transnet_peak", row["boundary"])
        for row in evidence
        if row.get("accepted")
    ]
    if any((type(seed) is not int or seed not in peaks for seed in seeds)):
        raise ValueError(
            "Accepted shot evidence does not match measured TransNet peaks"
        )
    return sorted(set(seeds))


def _seed_file(path, seeds):
    observations = read(path)
    observations["shot_boundary_seeds"] = list(seeds)
    save(path, observations)
    return observations


def _empty_faces():
    import numpy as np

    return np.empty((0, 512), dtype=np.float32)


def _conservation_input(observations, work):
    current = deepcopy(observations)
    recovery = None
    for person in current["persons"]:
        pair = person.get("native_pair")
        kind = "component_npz"
        if person.get("provenance") == "raw_pose_and_bidirectional_SAM31":
            if recovery is None:
                recovery = read(Path(work) / "components/RAW_RECOVERY.json")["entities"]
            matches = [row for row in recovery if row["frames"] == person["frames"]]
            if len(matches) != 1:
                raise ValueError("Recovered component has no unique current evidence")
            pair = matches[0]["native_pair"]
            kind = "reciprocal_npz"
        if pair is None:
            continue
        parts = pair.split(":") if isinstance(pair, str) else pair
        if len(parts) != 2:
            raise ValueError("Invalid actual bidirectional native pair")
        key = ":".join((str(int(part)) for part in parts))
        person["region_kind"] = kind
        person["region_keys"] = {str(frame): key for frame in person["frames"]}
    return current


def _regional_provenance(path, original, seeds):
    current = read(path)
    by_id = {p["person_id"]: p for p in original["persons"]}
    for person in current["persons"]:
        keys = {}
        for frame, routes in person["frame_sources"].items():
            source = by_id[routes[0]["source_person"]]
            key = source.get("region_keys", {}).get(frame)
            if key is not None:
                if source["frames"][frame] != person["frames"][frame]:
                    raise ValueError(
                        "Component source geometry changed during regional routing"
                    )
                keys[frame] = key
        if keys:
            person["region_keys"] = keys
            person["region_kind"] = "component_npz"
        else:
            person.pop("region_keys", None)
    current["shot_boundary_seeds"] = list(seeds)
    save(path, current)
    return current


def _inherited_regions(regional):
    from types import SimpleNamespace

    store = _module("detection.regions").IntermediateRegions(
        regional / "exported_regions"
    )
    return SimpleNamespace(
        root=regional / "exported_regions",
        get=store.get,
        observations=read(regional / "observations.json"),
    )


def _native_evidence(source, runtime, encoder, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    observations = read(Path(source) / "observations.json")
    evidence = _module("detection.native")
    models = runtime.video_models()
    native = evidence.native(deepcopy(observations), models["det"], models["ada"])
    save(out / "NATIVE.json", native)
    support = evidence.native_pipeline_support(deepcopy(observations), native)
    save(out / "MASK_SUPPORT.json", support)
    save(out / "BODY.json", evidence.body(deepcopy(observations), encoder))
    infer = _module("detection.segmentation").SemanticFrames(
        observations["video"],
        runtime,
        out / "semantic_frames",
        sequential=True,
        png=True,
    )
    save(out / "SURFACES.json", evidence.surfaces(deepcopy(observations), infer))
    save(out / "ANATOMY.json", evidence.anatomy(deepcopy(observations), support, infer))
    actions = evidence.mixed_candidates(deepcopy(observations), support)
    save(out / "MIXED_PROBE.json", actions)
    save(
        out / "MIXED.json",
        evidence.mixed_regions(deepcopy(observations), actions, infer, out / "mixed"),
    )
    _require(*(out / name for name in NATIVE_FILES))
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            source=str(source),
            source_sha256=_sha(Path(source) / "observations.json"),
            reconciliation_executed=False,
        ),
    )
    return out


def _sequence_directories(sequence):
    audit = read(sequence / "evidence/ALL_DECODE_AUDIT.json")
    if not audit["wrong"]:
        return (None, None)
    shots = sequence / "evidence/shot_repair/current"
    dense = sequence / "dense"
    _require(
        shots / "rows.json",
        shots / "features.npz",
        shots / "face_probe.npz",
        shots / "face_rows.json",
        shots / "RESULT.json",
        dense / "DENSE_COMPLETE.json",
        dense / "ASSIGNMENTS.json",
        dense / "UNASSIGNED.json",
    )
    return (shots, dense)


def run(video, assets, output, device="cuda:0"):
    video = Path(video).expanduser().resolve()
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    stages = _Stages(root)
    try:
        assets = stages.call("preflight", lambda: _assets(assets), inputs=(video,))
        (b, s) = (root / "backbone", root / "initial_scope")
        stages.call(
            "backbone",
            lambda: _module("detection.backbone").backbone_run(
                str(video), assets, b, device=device
            ),
            required=(
                b / "shots.json",
                b / "ledger.json",
                b / "regions/regions.json",
                b / "body_graph.json",
                b / "body_graph_details.json",
                b / "region_features/rows.json",
                b / "region_features/vectors.npz",
            ),
        )
        stages.call(
            "initial_scope",
            lambda: _module("detection.backbone").run(b, assets, s, device=device),
            required=(s / "result.json", s / "duration.json"),
        )
        seeds = stages.call(
            "shot_seeds",
            lambda: _shot_seeds(
                b / "shots.json",
                read(s / "result.json")["batch_receipt"]["source_frame_count"],
            ),
            inputs=(b / "shots.json",),
        )
        local = stages.call(
            "local",
            lambda: _module("detection.pipeline").run_local(
                b, s, assets, root / "local", device=device
            ),
            inputs=(s / "result.json", s / "duration.json"),
            required=(
                root / "local/scope/result.json",
                root / "local/scope/duration.json",
            ),
        )
        geometry = root / "geometry"
        stages.call(
            "geometry",
            lambda: _module("detection.geometry").run(
                b, local, assets, geometry, device=device
            ),
            inputs=(local / "result.json", local / "duration.json"),
            required=(geometry / "result.json", geometry / "current_ledger.json"),
        )
        ledger = read(geometry / "current_ledger.json")
        if ledger["feature_receipt"]["states"].get("needs_refresh", 0):
            raise ValueError("Geometry left stale region features")
        seeds = _accepted_shot_seeds(ledger["shot_boundary_evidence"], seeds)
        checkpoint_sha = _sha(assets["sam31"])
        conservation = root / "conservation"
        observations = stages.call(
            "conservation",
            lambda: _module("detection.conservation").run(
                read(geometry / "result.json"),
                deepcopy(ledger),
                b / "initial",
                checkpoint_sha,
                conservation,
            ),
            inputs=(geometry / "result.json", geometry / "current_ledger.json"),
            required=(conservation / "observations.json",),
        )
        exported = conservation / "exported_regions"

        def export_conservation():
            prepared = _conservation_input(observations, conservation)
            prepared["shot_boundary_seeds"] = list(seeds)
            reader = _module("detection.regions").ConservationRegions(
                prepared, ledger, conservation, b / "initial", checkpoint_sha
            )
            reader.export_available(prepared, exported)
            _seed_file(exported / "observations.json", seeds)
            save(conservation / "regional_input.json", prepared)
            return (
                prepared,
                _module("detection.regions").IntermediateRegions(exported),
            )

        (observations, source) = stages.call(
            "conservation_regions",
            export_conservation,
            required=(
                exported / "observations.json",
                conservation / "regional_input.json",
            ),
        )
        runtime = stages.call(
            "runtime", lambda: _module("models").Runtime(assets, device)
        )
        features = root / "video_features"
        stages.call(
            "video_features",
            lambda: _module("measurements.video_features").extract_video(
                str(video),
                None,
                _empty_faces(),
                features,
                runtime,
                region_reader=source,
            ),
            inputs=(exported / "observations.json",),
            required=(
                features / "features/meta.json",
                features / "features/faces.json",
                features / "features/identity.npz",
                features / "clothing.json",
            ),
        )
        regional = root / "regional_continuity"
        observations["shot_boundary_seeds"] = seeds
        stages.call(
            "regional_continuity",
            lambda: _module("detection.continuity").run(
                deepcopy(observations),
                deepcopy(ledger),
                source,
                features / "features",
                b / "initial",
                checkpoint_sha,
                runtime,
                regional,
            ),
            required=(
                regional / "observations.json",
                regional / "CONTINUITY.json",
                regional / "exported_regions/observations.json",
            ),
        )
        fragment = root / "fragment"

        def fragments():
            _seed_file(regional / "exported_regions/observations.json", seeds)
            obs = _regional_provenance(
                regional / "observations.json", observations, seeds
            )
            return _module("detection.fragments").run(
                obs,
                deepcopy(ledger),
                _module("detection.regions").IntermediateRegions(
                    regional / "exported_regions"
                ),
                b / "initial",
                checkpoint_sha,
                read(regional / "CONTINUITY.json")["cuts"],
                fragment,
            )

        (observations, routing, metadata) = stages.call(
            "fragment",
            fragments,
            required=(fragment / "observations.json", fragment / "REGIONS.json"),
        )
        fresh = root / "fresh"
        stages.call(
            "fresh",
            lambda: _module("detection.fresh").run(
                observations,
                metadata,
                routing,
                deepcopy(ledger),
                b / "initial",
                checkpoint_sha,
                runtime,
                fresh,
            ),
            required=(
                fresh / "final/observations.json",
                fresh / "final/REGIONS.json",
                fresh / "CORE_PROBE.json",
                fresh / "TRACKS.json",
            ),
        )
        encoder = stages.call(
            "body_encoder",
            lambda: _module("detection.appearance").Dinov3Associator(
                assets["dino_body"], device
            ),
        )
        appearance = root / "appearance"
        stages.call(
            "appearance",
            lambda: _module("detection.appearance").run(
                _seed_file(fresh / "final/observations.json", seeds),
                read(fresh / "final/REGIONS.json"),
                deepcopy(ledger),
                read(fresh / "CORE_PROBE.json"),
                read(fresh / "TRACKS.json"),
                fresh / "masks",
                encoder,
                appearance,
            ),
            required=(
                appearance / "final/observations.json",
                appearance / "final/REGIONS.json",
            ),
        )
        context = root / "context"
        stages.call(
            "context",
            lambda: _module("detection.context").run(
                _seed_file(appearance / "final/observations.json", seeds),
                read(appearance / "final/REGIONS.json"),
                deepcopy(ledger),
                _inherited_regions(regional),
                runtime,
                context,
            ),
            required=(
                context / "observations.json",
                context / "temporal_observations.json",
                context / "video_features/features/meta.json",
                context / "video_features/features/identity.npz",
            ),
        )
        ownership = root / "ownership"
        stages.call(
            "ownership_tail",
            lambda: _module("detection.ownership").run(
                _seed_file(context / "observations.json", seeds),
                deepcopy(ledger),
                read(context / "temporal_observations.json"),
                context / "video_features/features",
                runtime,
                encoder,
                ownership,
            ),
            required=(ownership / "final/observations.json",),
        )
        sequence = root / "sequence"
        stages.call(
            "sequence",
            lambda: _module("detection.sequence").run(
                ownership / "final", deepcopy(ledger), runtime, encoder, sequence
            ),
            required=(
                sequence / "final/observations.json",
                sequence / "evidence/ALL_DECODE_AUDIT.json",
            ),
        )
        (shot_dir, dense_dir) = stages.call(
            "sequence_evidence",
            lambda: _sequence_directories(sequence),
            inputs=(sequence / "evidence/ALL_DECODE_AUDIT.json",),
        )
        gap = root / "gap"
        stages.call(
            "gap",
            lambda: _module("detection.sequence").gap_pipeline_run(
                sequence / "final", deepcopy(ledger), gap, shot_dir, dense_dir
            ),
            required=(gap / "gap_mask_export_candidates.json",),
        )

        def finish_gap():
            infer = _module("detection.segmentation").SemanticFrames(
                str(video), runtime, gap / "semantic_frames", sequential=True, png=True
            )
            return _module("detection.sequence").finish(
                gap, deepcopy(ledger), infer, shot_dir, dense_dir
            )

        original = Path(stages.call("gap_finish", finish_gap)).resolve()
        _require(original / "observations.json")
        original_input = root / "gap_initial"
        original_input.mkdir()
        save(
            original_input / "observations.json",
            dict(read(original / "observations.json"), shot_boundary_seeds=seeds),
        )
        native = root / "native_evidence"
        stages.call(
            "native_evidence",
            lambda: _native_evidence(original_input, runtime, encoder, native),
            inputs=(original_input / "observations.json",),
            required=tuple((native / n for n in NATIVE_FILES)),
        )
        final = Path(
            stages.call(
                "late",
                lambda: _module("detection.late").run(
                    original_input, native, runtime, root / "base_refined"
                ),
                inputs=(original_input / "observations.json",)
                + tuple((native / n for n in NATIVE_FILES)),
            )
        ).resolve()
        _require(final / "observations.json", final / "COUNT_COMPLETE.json")
        result = read(final / "observations.json")
        if (
            result.get("count_release") != "base_refined"
            or result.get("shot_boundary_seeds") != seeds
        ):
            raise ValueError("Late release or original shot seeds were lost")
        stages.call(
            "region_provenance",
            lambda: _attach_current_region_ledger(
                final, geometry / "current_ledger.json"
            ),
            inputs=(geometry / "current_ledger.json",),
            required=(final / "SOURCE_REGION_LEDGER.json",),
        )
        stages.complete(
            final,
            version="base_refined",
            next_stage="base_refinement_then_autofinal",
            final_count_ready=False,
        )
        return final
    except BaseException as error:
        stages.failed(error)
        raise


from shutil import copyfile


def _refresh(base, make_current, assets, device, output):
    ledger = make_current(base)
    before = ledger["feature_receipt"]["states"].get("needs_refresh", 0)
    receipt = dict(
        refreshed=0, needs_refresh_before=before, previous_feature_not_reused=True
    )
    if before:
        encoder = _module("detection.appearance").Dinov3Associator(
            str(assets["dino_body"]), device
        )
        (base, refreshed) = _module("detection.appearance").refresh(
            base, ledger, encoder, output
        )
        receipt.update(refreshed)
        ledger = make_current(base)
    remaining = ledger["feature_receipt"]["states"].get("needs_refresh", 0)
    receipt["needs_refresh_after"] = remaining
    if remaining:
        raise ValueError(
            "Local installed regions still need fresh body features; old vectors forbidden"
        )
    return (base, ledger, receipt)


def run_local(backbone, scope, assets, output, device="cuda:0"):
    (b, s, out) = (Path(p).expanduser().resolve() for p in (backbone, scope, output))
    out.mkdir(parents=True, exist_ok=False)
    stages = _Stages(out)
    try:

        def load():
            _require(
                s / "result.json",
                s / "duration.json",
                b / "regions/regions.json",
                b / "ledger.json",
                b / "body_graph.json",
                b / "body_graph_details.json",
                b / "region_features/rows.json",
                b / "region_features/vectors.npz",
                b / "face/face_assignments.json",
            )
            base = read(s / "result.json")
            (reg, graph) = (
                read(b / "regions/regions.json"),
                read(b / "body_graph.json"),
            )
            reg["video_sha256"] = graph["video_sha256"] = base["video_sha256"]
            return (
                base,
                reg,
                graph,
                read(b / "ledger.json"),
                read(b / "body_graph_details.json"),
                read(b / "face/face_assignments.json"),
            )

        (base, reg, graph, raw, detail, faces) = stages.call(
            "inputs", load, inputs=(s / "result.json", s / "duration.json")
        )

        def make_current(result):
            return _module("detection.observations").materialize(
                result,
                reg,
                raw,
                graph,
                detail,
                b / "region_features/rows.json",
                b / "region_features/vectors.npz",
                b / "regions",
                b / "face",
            )[0]

        ledger = stages.call("current_observations", lambda: make_current(base))

        def plan_tasks():
            plan = _module("detection.local_ownership_ops.evidence").make_tasks(
                base, reg, raw, faces
            )
            plan.update(
                {
                    key: ledger[key]
                    for key in (
                        "model",
                        "sample_id",
                        "video",
                        "video_sha256",
                        "width",
                        "height",
                    )
                }
            )
            save(out / "PLAN.json", dict(plans=[plan]))
            return plan

        plan = stages.call("plan", plan_tasks, required=(out / "PLAN.json",))
        if plan["tasks"]:
            if device not in ("cuda", "cuda:0"):
                raise ValueError(
                    "Local SAM workers require device cuda:0 (logical ordinal); select the physical GPU with CUDA_VISIBLE_DEVICES before launch"
                )
            (hypothesis, poses) = stages.call(
                "hypotheses",
                lambda: _module("detection.local_ownership_ops.evidence").prepare(
                    plan, ledger
                ),
            )
            quality_path = out / "face_quality/RESULT.json"
            quality = stages.call(
                "face_quality",
                lambda: _module("detection.local_ownership_ops.evidence").analyze(
                    base, graph, detail, reg, raw, b / "face"
                ),
            )
            save(quality_path, quality)
            selection = stages.call(
                "prototypes",
                lambda: _module("detection.local_ownership_ops.evidence").select(
                    quality, ledger, faces
                ),
            )
            selection_path = out / "prototype_selection.json"
            save(selection_path, selection)
            sam = out / "sam"
            model_status = stages.call(
                "local_sam",
                lambda: _module("detection.local_ownership_ops.sam_probes").run(
                    plan, hypothesis, assets["sam31"], sam
                ),
                required=(sam / "MODEL_STATUS.json", sam / "hypothesis_ledger.json"),
            )
            save(sam / "pose_hypotheses.json", poses)
            if model_status["state"] != "complete" or model_status["unresolved"]:
                raise ValueError(
                    "Unresolved local SAM tasks; refusing partial installation"
                )
            ready = stages.call(
                "local_tail",
                lambda: _module(
                    "detection.local_ownership_ops.installation"
                ).local_tail_run(
                    sam,
                    s / "result.json",
                    selection_path,
                    quality_path,
                    b / "initial",
                    assets["sam31"],
                    assets["dino_body"],
                ),
                inputs=(s / "result.json", selection_path, quality_path),
                required=(sam / "EVIDENCE_READY.json",),
            )
            if (
                ready["state"] != "complete"
                or ready["unresolved"]
                or (not ready["windows"])
            ):
                raise ValueError(
                    "Local tail has no complete evidence for planned tasks"
                )
            (base, _) = stages.call(
                "local_install",
                lambda: _module("detection.local_ownership_ops.installation").run(
                    sam,
                    s / "result.json",
                    ledger,
                    reg,
                    b / "body_graph_details.json",
                    b / "body_graph.json",
                    make_current,
                    b / "initial",
                    assets["sam31"],
                ),
                inputs=(s / "result.json",),
                required=(sam / "INSTALLED.json", sam / "INSTALL_STATUS.json"),
            )
            selected = base["cold_local_evidence"]["selected_observations"]
            expected = [str(task["observation_id"]) for task in plan["tasks"]]
            if sorted(map(str, selected)) != sorted(expected):
                raise ValueError(
                    "Local installation omitted or duplicated planned observations"
                )
        else:
            save(
                out / "NO_TASKS.json",
                dict(
                    state="not_applicable",
                    reason="fresh_plan_has_no_tasks",
                    tasks=0,
                    no_model_evidence_required=True,
                ),
            )
        (base, ledger, receipt) = stages.call(
            "feature_refresh",
            lambda: _refresh(
                base, make_current, assets, device, out / "installed_features"
            ),
        )
        save(out / "FEATURE_REFRESH.json", receipt)
        installed = out / "scope"
        installed.mkdir()
        save(installed / "result.json", base)
        save(installed / "current_ledger.json", ledger)
        copyfile(s / "duration.json", installed / "duration.json")
        stages.complete(installed, tasks=len(plan["tasks"]), final_count_ready=False)
        return installed
    except BaseException as error:
        stages.failed(error)
        raise
