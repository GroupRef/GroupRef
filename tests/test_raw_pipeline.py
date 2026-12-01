def stage_location(module, name):
    return {
        ("detection.local_ownership_ops.local_pipeline", "run"): (
            "detection.pipeline",
            "run_local",
        ),
        ("detection.intermediate_regions", "IntermediateRegions"): (
            "detection.regions",
            "IntermediateRegions",
        ),
        ("detection.region_readers", "ConservationRegions"): (
            "detection.regions",
            "ConservationRegions",
        ),
        ("detection.fragment_pipeline", "run"): ("detection.fragments", "run"),
        ("detection.gap_pipeline", "finish"): ("detection.sequence", "finish"),
        ("detection.backbone", "run"): ("detection.backbone", "backbone_run"),
        ("detection.initial_scope", "run"): ("detection.backbone", "run"),
        ("detection.geometry_pipeline", "run"): ("detection.geometry", "run"),
        ("detection.conservation_pipeline", "run"): ("detection.conservation", "run"),
        ("gpu_runtime", "Runtime"): ("models", "Runtime"),
        ("detection.regional_continuity", "run"): ("detection.continuity", "run"),
        ("detection.fresh_pipeline", "run"): ("detection.fresh", "run"),
        ("detection.body_encoder", "Dinov3Associator"): (
            "detection.appearance",
            "Dinov3Associator",
        ),
        ("detection.appearance_pipeline", "run"): ("detection.appearance", "run"),
        ("detection.context_pipeline", "run"): ("detection.context", "run"),
        ("detection.ownership_tail", "run"): ("detection.ownership", "run"),
        ("detection.sequence_pipeline", "run"): ("detection.sequence", "run"),
        ("detection.gap_pipeline", "run"): ("detection.sequence", "gap_pipeline_run"),
        ("detection.late_pipeline", "run"): ("detection.late", "run"),
        ("detection.feature_refresh", "refresh"): ("detection.appearance", "refresh"),
        ("detection.local_ownership_ops.planning", "make_tasks"): (
            "detection.local_ownership_ops.evidence",
            "make_tasks",
        ),
        ("detection.current_evidence", "materialize"): (
            "detection.observations",
            "materialize",
        ),
        ("detection.local_ownership_ops.planning", "prepare"): (
            "detection.local_ownership_ops.evidence",
            "prepare",
        ),
        ("detection.local_ownership_ops.face_evidence", "analyze"): (
            "detection.local_ownership_ops.evidence",
            "analyze",
        ),
        ("detection.local_ownership_ops.face_evidence", "select"): (
            "detection.local_ownership_ops.evidence",
            "select",
        ),
        ("detection.local_ownership_ops.local_sam_pipeline", "run"): (
            "detection.local_ownership_ops.sam_probes",
            "run",
        ),
        ("detection.local_ownership_ops.local_tail", "run"): (
            "detection.local_ownership_ops.installation",
            "local_tail_run",
        ),
        ("detection.native_evidence", "native"): ("detection.native", "native"),
        ("detection.native_evidence", "support"): ("detection.native", "native_pipeline_support"),
        ("detection.native_evidence", "body"): ("detection.native", "body"),
        ("detection.native_evidence", "surfaces"): ("detection.native", "surfaces"),
        ("detection.native_evidence", "anatomy"): ("detection.native", "anatomy"),
        ("detection.native_evidence", "mixed_candidates"): (
            "detection.native",
            "mixed_candidates",
        ),
        ("detection.native_evidence", "mixed_regions"): (
            "detection.native",
            "mixed_regions",
        ),
    }.get((module, name), (module, name))


from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from evaluation.detection import pipeline
from evaluation.detection import pipeline as local_pipeline
from evaluation import read
from evaluation import save

ROOT = Path(__file__).resolve().parents[1]


def assets_in(root):
    root = root.resolve()
    assets = {}
    for key in pipeline.ASSET_KEYS:
        path = root / key
        if key.startswith("dino_"):
            save(
                path / "config.json",
                dict(
                    model_type="dinov3_vit",
                    patch_size=16,
                    hidden_size=768 if key == "dino_body" else 1024,
                ),
            )
        else:
            path.write_bytes(b"synthetic checkpoint fixture")
        assets[key] = str(path)
    return assets


def obs(version):
    return dict(
        video="synthetic-video",
        algorithm_version=version,
        frame_count=4,
        person_count=0,
        persons=[],
        shot_boundary_seeds=[2],
    )


class FakeGraph:

    def __init__(self, test, output, fail=None, omit=None, wrong_decode=False):
        (self.test, self.root) = (test, output)
        self.events = []
        (self.fail, self.omit, self.wrong_decode) = (fail, omit, wrong_decode)
        self.ledger = dict(
            video="synthetic-video",
            video_sha256="video-hash",
            height=8,
            width=8,
            feature_receipt=dict(states={}),
            observations=[],
            shot_boundary_evidence=[dict(accepted=True, boundary=1, transnet_peak=2)],
        )
        self.runtime = NS(
            video_models=lambda: dict(det="det", ada="ada", dino="garment-ViTL")
        )
        self.encoder = object()
        self.modules = {}
        self._configure()

    def function(self, module, name, callback):

        def run(*args, **kwargs):
            event = module.split(".")[-1] + "." + name
            self.events.append(event)
            if self.fail == event:
                raise RuntimeError("injected failure: " + event)
            return callback(*args, **kwargs)

        target, method = stage_location(module, name)
        setattr(self.modules.setdefault(target, NS()), method, run)

    def put(self, path, value):
        if self.omit is None or not str(path).endswith(self.omit):
            save(path, value)

    def _configure(self):
        t = self.test

        def backbone(video, assets, out, device):
            t.assertTrue(Path(video).is_absolute())
            t.assertEqual(device, "cuda:0")
            for name in (
                "ledger.json",
                "regions/regions.json",
                "body_graph.json",
                "body_graph_details.json",
                "region_features/rows.json",
                "region_features/vectors.npz",
            ):
                self.put(out / name, {})
            self.put(out / "shots.json", dict(scores=[0.0, 0.0, 0.8, 0.0], cuts=[2]))

        self.function("detection.backbone", "run", backbone)

        def scope(b, assets, out, device):
            t.assertEqual(b, self.root / "backbone")
            self.put(
                out / "result.json",
                dict(batch_receipt=dict(source_frame_count=4), original=True),
            )
            self.put(out / "duration.json", dict(immutable_duration=True))

        self.function("detection.initial_scope", "run", scope)

        def local(b, s, assets, out, device):
            self.put(out / "scope/result.json", dict(installed=True))
            self.put(out / "scope/duration.json", read(s / "duration.json"))
            return out / "scope"

        self.function("detection.local_ownership_ops.local_pipeline", "run", local)

        def geometry(b, s, assets, out, device):
            t.assertEqual(s, self.root / "local/scope")
            t.assertTrue(read(s / "result.json")["installed"])
            self.put(out / "result.json", dict(geometry=True))
            self.put(out / "current_ledger.json", self.ledger)

        self.function("detection.geometry_pipeline", "run", geometry)

        def conservation(base, ledger, native, digest, out):
            t.assertEqual(base, dict(geometry=True))
            t.assertEqual(native, self.root / "backbone/initial")
            ledger["should_not_leak"] = True
            result = obs("conservation")
            self.put(out / "observations.json", result)
            return result

        self.function("detection.conservation_pipeline", "run", conservation)

        def conservation_reader(observations, ledger, work, native, digest):
            t.assertNotIn("should_not_leak", ledger)
            t.assertEqual(work, self.root / "conservation")

            def export(o, dest):
                self.events.append("ConservationRegions.export")
                self.put(
                    dest / "observations.json",
                    dict(o, schema="intermediate-regions-v1"),
                )

            return NS(export_available=export)

        self.function(
            "detection.region_readers", "ConservationRegions", conservation_reader
        )
        self.function(
            "detection.intermediate_regions",
            "IntermediateRegions",
            lambda path: NS(
                root=path,
                observations=read(path / "observations.json"),
                get=lambda *args: None,
            ),
        )
        self.function("gpu_runtime", "Runtime", lambda assets, device: self.runtime)

        def extract(video, directory, refs, out, runtime, region_reader=None):
            t.assertEqual(refs.shape, (0, 512))
            t.assertIsNone(directory)
            t.assertEqual(region_reader.observations["shot_boundary_seeds"], [2])
            for name in (
                "features/meta.json",
                "features/faces.json",
                "features/identity.npz",
                "clothing.json",
            ):
                self.put(out / name, {})

        self.function("measurements.video_features", "extract_video", extract)

        def regional(o, ledger, source, faces, native, digest, runtime, out):
            t.assertEqual(o["algorithm_version"], "conservation")
            t.assertNotIn("schema", o)
            t.assertEqual(source.root, self.root / "conservation/exported_regions")
            t.assertEqual(faces, self.root / "video_features/features")
            self.put(out / "observations.json", obs("regional"))
            self.put(out / "CONTINUITY.json", dict(cuts=[1]))
            self.put(out / "exported_regions/observations.json", obs("regional-export"))
            return obs("regional")

        self.function("detection.regional_continuity", "run", regional)

        def fragment(o, ledger, source, native, digest, cuts, out):
            t.assertEqual(o["algorithm_version"], "regional")
            t.assertEqual(
                source.root, self.root / "regional_continuity/exported_regions"
            )
            t.assertEqual(cuts, [1])
            t.assertEqual(o["shot_boundary_seeds"], [2])
            self.put(out / "observations.json", obs("fragment"))
            self.put(out / "REGIONS.json", dict(kind="fragment_meta"))
            return (obs("fragment"), dict(kind="routing"), dict(kind="fragment_meta"))

        self.function("detection.fragment_pipeline", "run", fragment)

        def fresh(o, metadata, routing, ledger, native, digest, runtime, out):
            t.assertEqual(metadata["kind"], "fragment_meta")
            t.assertEqual(routing["kind"], "routing")
            self.put(out / "final/observations.json", obs("fresh"))
            self.put(out / "final/REGIONS.json", dict(kind="fresh_meta"))
            self.put(out / "CORE_PROBE.json", dict(kind="core"))
            self.put(out / "TRACKS.json", dict(kind="tracks"))

        self.function("detection.fresh_pipeline", "run", fresh)

        def encoder(checkpoint, device):
            t.assertEqual(Path(checkpoint).name, "dino_body")
            return self.encoder

        self.function("detection.body_encoder", "Dinov3Associator", encoder)

        def appearance(o, regions, ledger, core, tracking, masks, encoder, out):
            t.assertIs(encoder, self.encoder)
            t.assertEqual(masks, self.root / "fresh/masks")
            t.assertEqual(
                (
                    o["algorithm_version"],
                    regions["kind"],
                    core["kind"],
                    tracking["kind"],
                ),
                ("fresh", "fresh_meta", "core", "tracks"),
            )
            self.put(out / "final/observations.json", obs("appearance"))
            self.put(out / "final/REGIONS.json", dict(kind="appearance_meta"))

        self.function("detection.appearance_pipeline", "run", appearance)

        def context(o, regions, ledger, inherited, runtime, out):
            t.assertEqual(o["algorithm_version"], "appearance")
            t.assertEqual(
                inherited.root, self.root / "regional_continuity/exported_regions"
            )
            self.put(out / "observations.json", obs("context_final"))
            self.put(
                out / "temporal_observations.json",
                obs("context_temporal_before_continuity"),
            )
            for name in ("meta.json", "identity.npz"):
                self.put(out / "video_features/features" / name, {})

        self.function("detection.context_pipeline", "run", context)

        def ownership(o, ledger, temporal, faces, runtime, encoder, out):
            t.assertEqual(o["algorithm_version"], "context_final")
            t.assertEqual(
                temporal["algorithm_version"], "context_temporal_before_continuity"
            )
            t.assertEqual(faces, self.root / "context/video_features/features")
            self.put(out / "final/observations.json", obs("owned"))

        self.function("detection.ownership_tail", "run", ownership)

        def sequence(source, ledger, runtime, encoder, out):
            t.assertEqual(source, self.root / "ownership/final")
            self.put(out / "final/observations.json", obs("sequence"))
            self.put(
                out / "evidence/ALL_DECODE_AUDIT.json", dict(wrong=self.wrong_decode)
            )
            if self.wrong_decode:
                for name in (
                    "rows.json",
                    "features.npz",
                    "face_probe.npz",
                    "face_rows.json",
                    "RESULT.json",
                ):
                    self.put(out / "evidence/shot_repair/current" / name, {})
                for name in (
                    "DENSE_COMPLETE.json",
                    "ASSIGNMENTS.json",
                    "UNASSIGNED.json",
                ):
                    self.put(out / "dense" / name, {})

        self.function("detection.sequence_pipeline", "run", sequence)

        def check_directories(shots, dense):
            t.assertEqual(
                shots,
                (
                    self.root / "sequence/evidence/shot_repair/current"
                    if self.wrong_decode
                    else None
                ),
            )
            t.assertEqual(
                dense, self.root / "sequence/dense" if self.wrong_decode else None
            )

        def gap(source, ledger, out, shots, dense):
            check_directories(shots, dense)
            t.assertEqual(source, self.root / "sequence/final")
            self.put(out / "gap_mask_export_candidates.json", {})
            self.put(out / "gap_masks/observations.json", obs("gap_mask_must_not_reach_native"))
            return out / "gap_masks"

        self.function("detection.gap_pipeline", "run", gap)

        def finish(out, ledger, infer, shots, dense):
            check_directories(shots, dense)
            self.put(out / "gap_final/observations.json", obs("gap_initial"))
            return out / "gap_final"

        self.function("detection.gap_pipeline", "finish", finish)
        self.function(
            "detection.segmentation", "SemanticFrames", lambda *args, **kwargs: "infer"
        )

        def native(o, det, ada):
            t.assertEqual(o["algorithm_version"], "gap_initial")
            o["mutated_by_native"] = True
            return dict(frames=[])

        self.function("detection.native_evidence", "native", native)

        def evidence(o, *args):
            t.assertNotIn("mutated_by_native", o)
            t.assertEqual(o["algorithm_version"], "gap_initial")
            return dict(frames=[])

        for name in (
            "support",
            "body",
            "surfaces",
            "anatomy",
            "mixed_candidates",
            "mixed_regions",
        ):
            self.function("detection.native_evidence", name, evidence)

        def late(source, evidence_dir, runtime, out):
            t.assertEqual(source, self.root / "gap_initial")
            o = read(source / "observations.json")
            t.assertEqual(o, obs("gap_initial"))
            t.assertEqual(evidence_dir, self.root / "native_evidence")
            for name in pipeline.NATIVE_FILES:
                t.assertTrue((evidence_dir / name).is_file())
            self.put(
                out / "final/observations.json", dict(o, count_release="base_refined")
            )
            self.put(out / "final/COUNT_COMPLETE.json", dict(state="complete"))
            return out / "final"

        self.function("detection.late_pipeline", "run", late)

    def load(self, name):
        return self.modules[name]


class RawPipelineTests(unittest.TestCase):

    def setup_fixture(self, directory, **kwargs):
        root = Path(directory).resolve()
        video = root / "video.mp4"
        video.write_bytes(b"synthetic video fixture; not decoded")
        assets = assets_in(root)
        output = root / "attempt"
        return (video, assets, output, FakeGraph(self, output, **kwargs))

    def execute(self, video, assets, output, fake):
        with patch.object(pipeline, "_module", fake.load), patch.object(
            pipeline, "_empty_faces", return_value=NS(shape=(0, 512))
        ):
            return pipeline.run(video, assets, output)

    def test_current_region_ledger_preserves_explicit_nulls_and_absolute_mask_sources(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            final = root / "final"
            final.mkdir()
            ledger_path = root / "ledger.json"
            ledger = dict(
                video="video.mp4",
                video_sha256="a" * 64,
                source_root="measured_regions",
                observations=[
                    dict(id="1", frame=0, visible_region=None),
                    dict(
                        id="2",
                        frame=1,
                        visible_region=dict(
                            mask_file="masks/frame.npz", crop_box=[0, 0, 2, 2]
                        ),
                    ),
                ],
            )
            save(ledger_path, ledger)
            observations = dict(
                video="video.mp4", video_sha256="a" * 64, persons=[], person_count=0
            )
            save(final / "observations.json", observations)
            original = ledger_path.read_bytes()
            path = pipeline._attach_current_region_ledger(final, ledger_path)
            stored = read(path)
            self.assertIsNone(stored["observations"][0]["visible_region"])
            self.assertEqual(
                stored["observations"][1]["visible_region"]["mask_file"],
                str(root / "measured_regions/masks/frame.npz"),
            )
            self.assertEqual(ledger_path.read_bytes(), original)
            updated = read(final / "observations.json")
            self.assertEqual(updated["ledger_sha256"], pipeline._sha(path))
            self.assertEqual(updated["persons"], observations["persons"])
            with self.assertRaises(FileExistsError):
                pipeline._attach_current_region_ledger(final, ledger_path)

    def test_current_region_ledger_rejects_wrong_video_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            final = root / "final"
            final.mkdir()
            save(
                root / "ledger.json",
                dict(video="other.mp4", video_sha256="a" * 64, observations=[]),
            )
            save(
                final / "observations.json",
                dict(video="video.mp4", video_sha256="a" * 64),
            )
            with self.assertRaisesRegex(ValueError, "video differs"):
                pipeline._attach_current_region_ledger(final, root / "ledger.json")
            self.assertFalse((final / "SOURCE_REGION_LEDGER.json").exists())
            save(
                root / "ledger.json",
                dict(video="video.mp4", video_sha256="b" * 64, observations=[]),
            )
            with self.assertRaisesRegex(ValueError, "video hash differs"):
                pipeline._attach_current_region_ledger(final, root / "ledger.json")

    def test_full_order_original_snapshot_and_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            (video, assets, output, fake) = self.setup_fixture(td)
            final = self.execute(video, assets, output, fake)
            self.assertEqual(final, output / "base_refined/final")
            calls = [
                e for e in fake.events if e.endswith(".run") or e.endswith(".finish")
            ]
            self.assertEqual(
                calls,
                [
                    "backbone.run",
                    "initial_scope.run",
                    "local_pipeline.run",
                    "geometry_pipeline.run",
                    "conservation_pipeline.run",
                    "regional_continuity.run",
                    "fragment_pipeline.run",
                    "fresh_pipeline.run",
                    "appearance_pipeline.run",
                    "context_pipeline.run",
                    "ownership_tail.run",
                    "sequence_pipeline.run",
                    "gap_pipeline.run",
                    "gap_pipeline.finish",
                    "late_pipeline.run",
                ],
            )
            self.assertLess(
                fake.events.index("ConservationRegions.export"),
                fake.events.index("video_features.extract_video"),
            )
            self.assertEqual(
                read(final / "observations.json")["shot_boundary_seeds"], [2]
            )
            self.assertEqual(read(output / "gap_initial/observations.json"), obs("gap_initial"))
            receipt = read(output / "stages/late/COMPLETE.json")
            self.assertEqual(
                receipt["inputs"][str(output / "gap_initial/observations.json")],
                pipeline._sha(output / "gap_initial/observations.json"),
            )
            self.assertTrue(read(output / "initial_scope/result.json")["original"])
            self.assertFalse((output / "FAILED.json").exists())
            self.assertEqual(
                read(output / "COMPLETE.json")["next_stage"],
                "base_refinement_then_autofinal",
            )

    def test_failure_stops_without_final_or_complete(self):
        with tempfile.TemporaryDirectory() as td:
            (video, assets, output, fake) = self.setup_fixture(
                td, fail="fragment_pipeline.run"
            )
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                self.execute(video, assets, output, fake)
            self.assertNotIn("fresh_pipeline.run", fake.events)
            self.assertFalse((output / "COMPLETE.json").exists())
            self.assertFalse((output / "base_refined").exists())
            self.assertEqual(read(output / "FAILED.json")["stage"], "fragment")
            self.assertTrue((output / "stages/fragment/FAILED.json").exists())

    def test_missing_evidence_is_not_a_skip(self):
        with tempfile.TemporaryDirectory() as td:
            (video, assets, output, fake) = self.setup_fixture(
                td, omit="video_features/features/identity.npz"
            )
            with self.assertRaisesRegex(FileNotFoundError, "Missing required evidence"):
                self.execute(video, assets, output, fake)
            self.assertNotIn("regional_continuity.run", fake.events)
            self.assertEqual(read(output / "FAILED.json")["stage"], "video_features")

    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            (video, assets, output, fake) = self.setup_fixture(td)
            output.mkdir()
            sentinel = output / "STATUS.json"
            sentinel.write_text("do not overwrite")
            with self.assertRaises(FileExistsError):
                self.execute(video, assets, output, fake)
            self.assertEqual(sentinel.read_text(), "do not overwrite")
            self.assertEqual(fake.events, [])

    def test_sequence_directories_present_and_missing(self):
        for omit in (None, "dense/DENSE_COMPLETE.json"):
            with self.subTest(omit=omit), tempfile.TemporaryDirectory() as td:
                (video, assets, output, fake) = self.setup_fixture(
                    td, wrong_decode=True, omit=omit
                )
                if omit:
                    with self.assertRaises(FileNotFoundError):
                        self.execute(video, assets, output, fake)
                    self.assertNotIn("gap_pipeline.run", fake.events)
                else:
                    self.execute(video, assets, output, fake)

    def test_only_accepted_boundary_peaks_reach_feature_sampling(self):
        evidence = [
            dict(transnet_peak=2, boundary=1, accepted=True),
            dict(transnet_peak=7, boundary=8, accepted=False),
        ]
        self.assertEqual(pipeline._accepted_shot_seeds(evidence, [2, 7]), [2])
        self.assertEqual(pipeline._accepted_shot_seeds(evidence[1:], [2, 7]), [])
        with self.assertRaisesRegex(ValueError, "measured TransNet peaks"):
            pipeline._accepted_shot_seeds(evidence, [7])

    def test_shot_format_and_missing_peaks(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shots.json"
            save(path, dict(scores=[0.0, 0.7, 0.9, 0.0], cuts=[2]))
            self.assertEqual(pipeline._shot_seeds(path, 4), [2])
            save(path, dict(scores=[0.0, 0.0, 0.0, 0.0], cuts=[]))
            self.assertEqual(pipeline._shot_seeds(path, 4), [])
            for value in (
                dict(scores=[0.0, 0.8, 0.0, 0.0], cuts=[]),
                dict(scores=[0.0, 0.8, 0.9, 0.0], cuts=[1]),
                dict(scores=[0.0], cuts=[]),
                dict(scores=[0.0] * 4, cuts=[True]),
            ):
                save(path, value)
                with self.assertRaises(ValueError):
                    pipeline._shot_seeds(path, 4)

    def test_assets_enforce_distinct_body_and_garment_architectures(self):
        with tempfile.TemporaryDirectory() as td:
            assets = assets_in(Path(td))
            self.assertEqual(pipeline._assets(assets), assets)
            assets["dino_body"] = assets["dino_garment"]
            with self.assertRaisesRegex(ValueError, "ViT-B"):
                pipeline._assets(assets)

    def test_native_failure_never_runs_late(self):
        with tempfile.TemporaryDirectory() as td:
            (video, assets, output, fake) = self.setup_fixture(
                td, fail="native_evidence.anatomy"
            )
            with self.assertRaises(RuntimeError):
                self.execute(video, assets, output, fake)
            self.assertNotIn("late_pipeline.run", fake.events)
            self.assertFalse((output / "native_evidence/COMPLETE.json").exists())
            self.assertEqual(read(output / "FAILED.json")["stage"], "native_evidence")

    def test_input_mutation_is_a_failed_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            source = root / "input.json"
            save(source, dict(original=True))
            stages = pipeline._Stages(root)
            with self.assertRaisesRegex(ValueError, "immutable input"):
                stages.call("bad_stage", lambda: save(source, {}), inputs=(source,))
            self.assertTrue((root / "stages/bad_stage/FAILED.json").exists())
            self.assertFalse((root / "stages/bad_stage/COMPLETE.json").exists())

    def test_component_provenance_and_crossshot_routing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            frames = {"0": [0, 0, 4, 4]}
            raw_frames = {"3": [4, 0, 8, 4]}
            original = dict(
                persons=[
                    dict(person_id=7, frames=frames, native_pair="2:6"),
                    dict(
                        person_id=9,
                        frames=raw_frames,
                        provenance="raw_pose_and_bidirectional_SAM31",
                    ),
                ]
            )
            before = deepcopy(original)
            save(
                root / "components/RAW_RECOVERY.json",
                dict(entities=[dict(frames=raw_frames, native_pair=[5, 8])]),
            )
            prepared = pipeline._conservation_input(original, root)
            self.assertEqual(original, before)
            self.assertEqual(prepared["persons"][0]["region_keys"], {"0": "2:6"})
            self.assertEqual(prepared["persons"][1]["region_keys"], {"3": "5:8"})
            self.assertEqual(prepared["persons"][1]["region_kind"], "reciprocal_npz")
            joined = dict(
                persons=[
                    dict(
                        person_id=7,
                        frames={**frames, **raw_frames},
                        region_keys={"0": "2:6"},
                        frame_sources={
                            "0": [dict(source_person=7, bbox=frames["0"])],
                            "3": [dict(source_person=9, bbox=raw_frames["3"])],
                        },
                    )
                ]
            )
            path = root / "regional.json"
            save(path, joined)
            routed = pipeline._regional_provenance(path, prepared, [2])
            self.assertEqual(
                routed["persons"][0]["region_keys"], {"0": "2:6", "3": "5:8"}
            )
            self.assertEqual(routed["shot_boundary_seeds"], [2])
            save(root / "components/RAW_RECOVERY.json", dict(entities=[]))
            with self.assertRaisesRegex(ValueError, "unique current evidence"):
                pipeline._conservation_input(original, root)

    def test_inherited_masks_keep_their_own_index_and_rich_routes(self):
        with tempfile.TemporaryDirectory() as td:
            regional = Path(td).resolve()
            original_store = NS(
                observations=dict(schema="final-regions-v1"), get=lambda p, f: (p, f)
            )
            save(
                regional / "observations.json",
                dict(persons=[dict(region_keys={"1": "2:3"})]),
            )
            with patch.object(
                pipeline,
                "_module",
                return_value=NS(IntermediateRegions=lambda p: original_store),
            ):
                inherited = pipeline._inherited_regions(regional)
            self.assertEqual(inherited.get(8, 1), (8, 1))
            self.assertEqual(
                original_store.observations, dict(schema="final-regions-v1")
            )
            self.assertEqual(
                inherited.observations["persons"][0]["region_keys"], {"1": "2:3"}
            )

    def test_import_has_no_heavy_libraries(self):
        code = "\nimport sys\nclass BlockHeavy:\n    def find_spec(self, fullname, path=None, target=None):\n        if fullname.split('.')[0] in {'numpy', 'torch', 'cv2', 'transformers', 'sam3'}:\n            raise RuntimeError('Heavy import: ' + fullname)\nsys.meta_path.insert(0, BlockHeavy())\nfrom evaluation.detection import pipeline\nfrom evaluation.detection import pipeline as local_pipeline\nassert callable(pipeline.run) and callable(local_pipeline.run_local)\n"
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=tempfile.gettempdir(),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class ConservationRegionContract(unittest.TestCase):

    def test_missing_legacy_region_preserves_observation_and_bbox_face_policy(self):
        import importlib.util

        if importlib.util.find_spec("cv2") is None:
            self.skipTest("OpenCV is required by the native-region reader")
        from evaluation.detection.regions import ConservationRegions
        from evaluation.detection.regions import IntermediateRegions

        reader = object.__new__(ConservationRegions)
        person = dict(
            person_id=1, frames={"0": [1, 1, 6, 7]}, observation_ids={"0": "d0"}
        )
        reader.people = {1: person}
        reader.rows = {"d0": dict(frame=0, box=[1, 1, 6, 7], visible_region=None)}
        reader.region_reader = NS(load=lambda row: None)
        reader.shape = (8, 8)
        reader.shot_boundary_seeds = []
        observations = dict(
            algorithm_version="conservation",
            persons=[person],
            person_count=1,
            frame_count=1,
        )
        self.assertIsNone(reader.get(1, 0))
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "intermediate"
            reader.export_available(observations, destination)
            store = IntermediateRegions(destination)
            self.assertEqual(store.observations["person_count"], 1)
            self.assertEqual(
                store.observations["persons"][0]["frames"], person["frames"]
            )
            self.assertFalse(store.is_native(1))
            self.assertIsNone(store.get(1, 0))
            from evaluation.ops import region_assignments

            (assignments, checks) = region_assignments(
                [dict(box=[2, 2, 4, 4])], [(1, person["frames"]["0"])], store, 0
            )
            self.assertEqual([pair[:2] for pair in assignments], [(0, 0)])
            self.assertEqual(checks, [])
            with self.assertRaisesRegex(ValueError, "Missing actual region"):
                reader.export(observations, Path(temporary) / "final")
            self.assertFalse((Path(temporary) / "final").exists())


class LocalPipelineTests(unittest.TestCase):

    def prepare(self, directory, tasks=True, stale=False, unresolved=False):
        root = Path(directory).resolve()
        (b, s) = (root / "backbone", root / "initial_scope")
        base = dict(video_sha256="digest", original=True)
        save(s / "result.json", base)
        save(s / "duration.json", dict(duration="immutable"))
        for name in (
            "regions/regions.json",
            "ledger.json",
            "body_graph.json",
            "body_graph_details.json",
            "region_features/rows.json",
            "region_features/vectors.npz",
            "face/face_assignments.json",
        ):
            save(b / name, dict(kind=name))
        (modules, events) = ({}, [])

        def add(module, method, fn):

            def call(*args, **kwargs):
                events.append(module + "." + method)
                return fn(*args, **kwargs)

            destination = (
                "detection.local_ownership_ops.face_evidence"
                if module in ("local_face_quality", "local_prototypes")
                else (
                    "detection.local_ownership_ops."
                    if module.startswith("local_")
                    else "detection."
                )
                + module
            )
            destination = {
                "detection.local_ownership_ops.local_ownership_plan": "detection.local_ownership_ops.planning",
                "detection.local_ownership_ops.local_hypotheses": "detection.local_ownership_ops.planning",
                "detection.local_ownership_ops.local_install_pipeline": "detection.local_ownership_ops.installation",
            }.get(destination, destination)
            destination = (
                "detection.current_evidence"
                if destination == "detection.current_observations"
                else destination
            )
            target, attribute = stage_location(destination, method)
            setattr(modules.setdefault(target, NS()), attribute, call)

        def materialize(result, reg, raw, graph, details, rows, vectors, regions, face):
            self.assertEqual(reg["video_sha256"], "digest")
            self.assertEqual(graph["video_sha256"], "digest")
            self.assertEqual(
                (raw["kind"], details["kind"]),
                ("ledger.json", "body_graph_details.json"),
            )
            self.assertEqual(rows, b / "region_features/rows.json")
            self.assertEqual(vectors, b / "region_features/vectors.npz")
            ledger = dict(
                model="current",
                sample_id="current",
                video="synthetic-video",
                video_sha256="digest",
                width=8,
                height=8,
                feature_receipt=dict(
                    states=dict(
                        needs_refresh=int(
                            bool(
                                result.get("installed")
                                and (stale or not result.get("fresh"))
                            )
                        )
                    )
                ),
            )
            return (ledger, {})

        add("current_observations", "materialize", materialize)
        add(
            "local_ownership_plan",
            "make_tasks",
            lambda *args: dict(
                tasks=[dict(observation_id="generated")] if tasks else []
            ),
        )
        add(
            "local_hypotheses",
            "prepare",
            lambda plan, ledger: (dict(ledger, hypothesis=True), dict(pose=True)),
        )
        add("local_face_quality", "analyze", lambda *args: dict(quality=True))
        add(
            "local_prototypes",
            "select",
            lambda quality, ledger, faces: dict(selection=True),
        )

        def sam(plan, hypothesis, checkpoint, out):
            self.assertTrue(hypothesis["hypothesis"])
            state = dict(
                state="complete", unresolved=["unsupported"] if unresolved else []
            )
            save(out / "MODEL_STATUS.json", state)
            save(out / "hypothesis_ledger.json", hypothesis)
            return state

        add("local_sam_pipeline", "run", sam)

        def tail(
            out, base_path, selection, quality, native, sam_checkpoint, body_checkpoint
        ):
            self.assertEqual(base_path, s / "result.json")
            self.assertEqual(native, b / "initial")
            self.assertTrue(read(selection)["selection"])
            self.assertTrue(read(quality)["quality"])
            self.assertTrue(read(out / "pose_hypotheses.json")["pose"])
            state = dict(state="complete", windows=[{}], unresolved=[])
            save(out / "EVIDENCE_READY.json", state)
            return state

        add("local_tail", "run", tail)

        def install(
            out,
            bp,
            ledger,
            reg,
            graph_path,
            anchor_path,
            make_current,
            native,
            checkpoint,
        ):
            self.assertEqual(graph_path, b / "body_graph_details.json")
            self.assertEqual(anchor_path, b / "body_graph.json")
            self.assertEqual(bp, s / "result.json")
            result = dict(
                read(bp),
                installed=True,
                cold_local_evidence=dict(selected_observations=["generated"]),
            )
            current = make_current(result)
            self.assertEqual(current["feature_receipt"]["states"]["needs_refresh"], 1)
            save(out / "INSTALLED.json", result)
            save(out / "INSTALL_STATUS.json", dict(state="complete"))
            return (result, current)

        add("local_install_pipeline", "run", install)
        add("body_encoder", "Dinov3Associator", lambda checkpoint, device: "body-ViTB")

        def refresh(result, ledger, encoder, out):
            self.assertEqual(encoder, "body-ViTB")
            return (dict(result, fresh=True), dict(refreshed=1))

        add("feature_refresh", "refresh", refresh)
        return (b, s, modules, events)

    def test_local_order_independent_scope_and_post_install_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            (b, s, modules, events) = self.prepare(td)
            before = (s / "result.json").read_bytes()
            with patch.object(local_pipeline, "_module", modules.__getitem__):
                scope = local_pipeline.run_local(
                    b, s, dict(sam31="sam", dino_body="body"), Path(td) / "local"
                )
            self.assertEqual((s / "result.json").read_bytes(), before)
            self.assertNotEqual(scope, s)
            self.assertEqual(
                (scope / "duration.json").read_bytes(),
                (s / "duration.json").read_bytes(),
            )
            self.assertTrue(read(scope / "result.json")["fresh"])
            ordered = [
                "local_ownership_plan.make_tasks",
                "local_hypotheses.prepare",
                "local_face_quality.analyze",
                "local_prototypes.select",
                "local_sam_pipeline.run",
                "local_tail.run",
                "local_install_pipeline.run",
                "feature_refresh.refresh",
            ]
            self.assertEqual([e for e in events if e in ordered], ordered)
            self.assertEqual(
                read(scope.parent / "FEATURE_REFRESH.json")["needs_refresh_after"], 0
            )

    def test_empty_plan_skips_only_local_models(self):
        with tempfile.TemporaryDirectory() as td:
            (b, s, modules, events) = self.prepare(td, tasks=False)
            with patch.object(local_pipeline, "_module", modules.__getitem__):
                scope = local_pipeline.run_local(
                    b, s, {}, Path(td) / "local", device="cpu"
                )
            self.assertEqual(read(scope / "result.json"), read(s / "result.json"))
            self.assertNotIn("local_sam_pipeline.run", events)
            self.assertTrue((scope.parent / "NO_TASKS.json").exists())
            self.assertIn("current_observations.materialize", events)

    def test_stale_refresh_and_unresolved_sam_fail_closed(self):
        for failure in ("stale", "unresolved"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as td:
                (b, s, modules, events) = self.prepare(td, **{failure: True})
                output = Path(td) / "local"
                with patch.object(
                    local_pipeline, "_module", modules.__getitem__
                ), self.assertRaises(ValueError):
                    local_pipeline.run_local(
                        b, s, dict(sam31="sam", dino_body="body"), output
                    )
                self.assertFalse((output / "scope/result.json").exists())
                self.assertFalse((output / "COMPLETE.json").exists())
                self.assertTrue((output / "FAILED.json").exists())
                self.assertEqual(
                    read(s / "result.json"), dict(video_sha256="digest", original=True)
                )
                if failure == "unresolved":
                    self.assertNotIn("local_tail.run", events)
                    self.assertNotIn("local_install_pipeline.run", events)

    def test_nonzero_device_is_not_silently_redirected(self):
        with tempfile.TemporaryDirectory() as td:
            (b, s, modules, events) = self.prepare(td)
            with patch.object(
                local_pipeline, "_module", modules.__getitem__
            ), self.assertRaisesRegex(ValueError, "ordinal"):
                local_pipeline.run_local(b, s, {}, Path(td) / "local", device="cuda:1")
            self.assertNotIn("local_sam_pipeline.run", events)


class ConsolidatedStageTests(unittest.TestCase):

    def test_backbone_imports_from_a_clean_process(self):
        subprocess.run([sys.executable, "-c", "import evaluation.detection.backbone"], cwd=ROOT, check=True)

    def test_native_support_accepts_observations_and_evidence(self):
        import inspect
        from evaluation.detection.native import native_pipeline_support

        inspect.signature(native_pipeline_support).bind({}, {})

    def test_competing_points_only_affect_the_competing_probe(self):
        from evaluation.detection.local_ownership_ops.sam_probes import _negative_points

        first = {"positive_points": [[1, 2]], "negative_points": [[3, 4]]}
        second = {"positive_points": [[5, 6]], "negative_points": []}
        seeds = [first, second]
        self.assertEqual(_negative_points(first, seeds, False, "test"), ([[3, 4]], {}))
        points, audit = _negative_points(first, seeds, True, "test")
        self.assertEqual(points, [[3, 4], [5, 6]])
        self.assertEqual(audit["additional_negative_points"], [[5, 6]])
        self.assertEqual(first["negative_points"], [[3, 4]])


    def test_all_gap_stages_resolve_to_distinct_named_functions(self):
        import inspect
        from evaluation.detection.sequence import GAP_STAGES as STAGE_MODULES

        get_stage = STAGE_MODULES.__getitem__
        functions = [get_stage(name) for name in STAGE_MODULES]
        self.assertEqual(len(functions), 31)
        self.assertEqual(len(set(functions)), 31)
        for name, function in zip(STAGE_MODULES, functions):
            self.assertEqual(function.__name__, name)
            self.assertEqual(len(inspect.signature(function).parameters), 4)
        with self.assertRaises(KeyError):
            get_stage("unknown_stage")

    def test_continuity_policy_remains_configurable_and_immutable(self):
        from dataclasses import FrozenInstanceError
        from evaluation.detection.continuity import ContinuityPolicy

        policy = ContinuityPolicy(min_face_frames=4)
        self.assertEqual(policy.min_face_frames, 4)
        with self.assertRaises(FrozenInstanceError):
            policy.min_face_frames = 9


class CompactSamDispatchTests(unittest.TestCase):

    def test_spatial_and_temporal_arms_keep_distinct_probe_functions(self):
        from contextlib import ExitStack
        from evaluation.detection.local_ownership_ops import (
            sam_probes as local_sam_pipeline,
        )
        from evaluation.detection.local_ownership_ops import sam_probes
        from evaluation.detection.local_ownership_ops import (
            selection as region_selection,
        )

        calls = []
        names = [
            "probe_single",
            "probe_joint",
            "probe_competing",
            "probe_temporal",
            "probe_temporal_competing",
        ]
        tasks = [
            dict(
                frame=f,
                source_role=(
                    "unconfirmed_secondary" if i == 0 and f in (0, 2) else "primary"
                ),
                owned_faces=[{}] if i == 0 and f in (0, 2) else [],
            )
            for f in range(3)
            for i in range(2)
        ]
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            stack.enter_context(
                patch.object(local_sam_pipeline, "config", return_value={})
            )
            stack.enter_context(patch.object(region_selection, "select_spatial"))
            for name in names:
                stack.enter_context(
                    patch.object(
                        sam_probes,
                        name,
                        side_effect=lambda a, name=name: calls.append(name),
                    )
                )
            result = local_sam_pipeline.run(
                dict(model="test", sample_id="test", tasks=tasks),
                {},
                "unused",
                Path(td) / "out",
            )
            self.assertEqual(calls, names)
            self.assertEqual(len(result["windows"]), 1)
            self.assertEqual(len(result["windows"][0]["temporal"]), 2)


if __name__ == "__main__":
    unittest.main()
