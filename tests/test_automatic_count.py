import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from evaluation.entities.pipeline import dense_region_reasons
from evaluation.entities.pipeline import restoration_input
from evaluation.entities.pipeline import run
from evaluation.regions import RegionStore

SHAPE = (64, 96)
LEFT = [8, 8, 32, 56]
RIGHT = [56, 8, 80, 56]


def person(pid, frames, box=LEFT, role="main"):
    return dict(person_id=pid, role=role, frames={str(f): list(box) for f in frames})


def body_mask(box):
    (x, y, right, bottom) = box
    mask = np.zeros(SHAPE, dtype=bool)
    mask[y:bottom, x:right] = True
    mask[bottom - 4 : bottom - 2, x + 2 : x + 4] = False
    return mask


def head_mask(box):
    (x, y, right, bottom) = box
    mask = np.zeros(SHAPE, dtype=bool)
    (width, height) = (right - x, bottom - y)
    mask[y : y + max(1, height // 4), x + width // 4 : right - width // 4] = True
    return mask


def save_masks(path, masks):
    array = np.stack(masks) if masks else np.zeros((0, *SHAPE), dtype=bool)
    np.savez_compressed(path, packed=np.packbits(array, axis=-1), shape=array.shape)


def read_json(path):
    return json.loads(path.read_text())


class InjectedEvidence:

    def __init__(
        self,
        *,
        faces=False,
        cut=False,
        dense_fault=None,
        semantic_fault=None,
        semantic_error=None,
        unanchored=False,
        missing_archive_head=None,
        snowman=False,
        partial_dense=False,
        extra_probe_head=False,
    ):
        self.faces = faces
        self.cut = cut
        self.dense_fault = dense_fault
        self.semantic_fault = semantic_fault
        self.semantic_error = semantic_error
        self.unanchored = unanchored
        self.missing_archive_head = missing_archive_head
        self.snowman = snowman
        self.partial_dense = partial_dense
        self.extra_probe_head = extra_probe_head
        self.dense_calls = []
        self.semantic_calls = []

    def dense(self, observations, output_json):
        frames = sorted(
            set(range(0, observations["frame_count"], 2))
            | {observations["frame_count"] - 1}
        )
        rows = []
        for f in frames:
            faces = []
            if self.faces:
                for p in observations["persons"]:
                    if p.get("role", "main") != "main" or str(f) not in p["frames"]:
                        continue
                    (x, y, right, _) = p["frames"][str(f)]
                    faces.append(
                        dict(
                            box=[x + 4, y + 2, right - 4, y + 10],
                            det=0.99,
                            px=24.0,
                            vector=[1.0, 0.0],
                        )
                    )
            rows.append(
                dict(
                    frame=f,
                    faces=faces,
                    shape=list(SHAPE),
                    pixel_change=41 if self.cut and f == 6 else 0,
                )
            )
        if self.dense_fault == "missing_interior":
            rows = [row for row in rows if row["frame"] != 2]
        elif self.dense_fault == "missing_last":
            rows.pop()
        elif self.dense_fault == "duplicate":
            rows.append(copy.deepcopy(rows[-1]))
        elif self.dense_fault == "extra":
            rows.append(dict(frame=1, faces=[], pixel_change=0))
        result = dict(frames=rows)
        Path(output_json).write_text(json.dumps(result))
        self.dense_calls.append(copy.deepcopy(result))
        return result

    def semantic(self, observations, targets, prompts, output_dir):
        output_dir = Path(output_dir)
        stage = output_dir.name
        self.semantic_calls.append(
            dict(stage=stage, targets=copy.deepcopy(targets), prompts=list(prompts))
        )
        if self.semantic_error and stage == "dense_semantic":
            raise self.semantic_error
        output_dir.mkdir(parents=True, exist_ok=False)
        frames = []
        for f in sorted({f for times in targets.values() for f in times}):
            visible = [
                p
                for p in observations["persons"]
                if p.get("role", "main") in ("main", "archive_candidate")
                and str(f) in p["frames"]
            ]
            if self.partial_dense and stage == "dense_semantic":
                visible = visible[:1]
            parts = {}
            for prompt in prompts:
                masks = []
                for p in visible:
                    box = p["frames"][str(f)]
                    if self.unanchored and stage == "dense_semantic":
                        box = RIGHT
                    if self.snowman:
                        if prompt == "snowman":
                            masks.append(body_mask(box))
                    elif prompt == "person":
                        masks.append(body_mask(box))
                    elif prompt == "head":
                        if (
                            stage == "restore_full"
                            and p["person_id"] == 2
                            and (f == self.missing_archive_head)
                        ):
                            continue
                        masks.append(head_mask(box))
                        if self.extra_probe_head and stage == "region_probe":
                            (x, y, right, bottom) = box
                            masks.append(
                                head_mask([x, (y + bottom) // 2, right, bottom])
                            )
                save_masks(output_dir / f"{f}_{prompt}.npz", masks)
                parts[prompt] = []
                for index, mask in enumerate(masks):
                    (yy, xx) = np.where(mask)
                    supports = []
                    for p in observations["persons"]:
                        box = p["frames"].get(str(f))
                        if box is None:
                            continue
                        (x, y, right, bottom) = box
                        overlap = int(mask[y:bottom, x:right].sum())
                        supports.append(
                            dict(
                                pid=p["person_id"],
                                inside=overlap / int(mask.sum()),
                                coverage=overlap / ((right - x) * (bottom - y)),
                            )
                        )
                    parts[prompt].append(
                        dict(
                            mask=index,
                            pixels=int(mask.sum()),
                            box=[
                                int(xx.min()),
                                int(yy.min()),
                                int(xx.max()) + 1,
                                int(yy.max()) + 1,
                            ],
                            supports=supports,
                        )
                    )
            frames.append(dict(frame=f, parts=parts))
        result = dict(targets=copy.deepcopy(targets), frames=frames)
        if self.semantic_fault and stage == "semantic":
            if self.semantic_fault == "missing_frame":
                result["frames"].pop()
            elif self.semantic_fault == "duplicate_frame":
                result["frames"].append(copy.deepcopy(frames[0]))
            elif self.semantic_fault == "extra_frame":
                extra = copy.deepcopy(frames[0])
                extra["frame"] = 1
                result["frames"].append(extra)
            elif self.semantic_fault == "wrong_targets":
                result["targets"] = {}
            elif self.semantic_fault == "missing_prompt":
                frames[0]["parts"].pop("head")
            elif self.semantic_fault == "missing_npz":
                (output_dir / f"{frames[0]['frame']}_head.npz").unlink()
        (output_dir / "evidence.json").write_text(json.dumps(result, allow_nan=False))
        return result


class AutomaticCount(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def source(
        self, *, people=None, frame_count=12, archive=None, actions=None, name="source"
    ):
        directory = self.root / name
        directory.mkdir()
        video = directory / "video.mp4"
        video.write_bytes(b"injected backend does not decode this fixture")
        people = [person(1, range(frame_count))] if people is None else people
        (masks, index) = ([], {})
        for p in people:
            for f, box in p["frames"].items():
                index[f"{p['person_id']}/{f}"] = dict(row=len(masks), box=list(box))
                masks.append(body_mask(box))
        bundle = directory / "candidates.npz"
        save_masks(bundle, masks)
        observations = dict(
            algorithm_version="base_refined",
            frame_count=frame_count,
            person_count=sum((p["role"] == "main" for p in people)),
            persons=copy.deepcopy(people),
            shape=list(SHAPE),
            video=str(video),
            video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            candidate_region_bundle=str(bundle),
            candidate_region_index=index,
        )
        if archive is not None:
            observations["before_mixed_region_archive"] = copy.deepcopy(archive)
        if actions is not None:
            observations["standard_actions"] = copy.deepcopy(actions)
        path = directory / "observations.json"
        self.write_source(path, observations)
        return (path, observations)

    def write_source(self, path, observations):
        path.write_text(json.dumps(observations, allow_nan=False))

    def execute(self, source, backend, name="out"):
        output = self.root / name
        receipt = run(source, None, output, device="cpu", backend=backend)
        return (output, receipt)

    def complete(self, output, receipt, count):
        self.assertEqual(receipt["state"], "complete")
        self.assertEqual(receipt["count"], count)
        self.assertEqual(receipt["evidence_mode"], "injected")
        self.assertIs(receipt["fresh_evidence"], False)
        for key in (
            "reference_used",
            "labels_used",
            "target_count_used",
            "full_raw_video_pipeline",
        ):
            self.assertIs(receipt[key], False)
        self.assertEqual(read_json(output / "COMPLETE.json"), receipt)
        self.assertEqual(read_json(output / "STATUS.json")["state"], "complete")
        self.assertFalse((output / "FAILED.json").exists())
        final = read_json(output / "observations.json")
        self.assertEqual(final["algorithm_version"], "final-regions")
        self.assertEqual(final["person_count"], count)
        store = RegionStore(output / "final_regions")
        self.assertEqual(store.observations["person_count"], count)
        self.assertEqual(receipt["export"]["persons"], count)
        self.assertEqual(
            receipt["export"]["regions"], len(store.observations["regions"])
        )
        return (final, store)

    def failed(self, output, stage):
        self.assertFalse((output / "COMPLETE.json").exists())
        self.assertEqual(
            read_json(output / "STATUS.json"), dict(state="failed", stage=stage)
        )
        failure = read_json(output / "FAILED.json")
        self.assertEqual(failure["state"], "failed")
        self.assertEqual(failure["stage"], stage)
        return failure

    def stage(self, output, stage):
        return next(
            (
                row
                for row in read_json(output / "SCHEDULE.json")["stages"]
                if row["stage"] == stage
            )
        )

    def calls(self, backend, stage):
        return [call for call in backend.semantic_calls if call["stage"] == stage]

    def test_complete_chain_preserves_actual_masks_and_source(self):
        (source, _) = self.source()
        before = {path: path.read_bytes() for path in source.parent.iterdir()}
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        self.assertEqual(
            [row["stage"] for row in read_json(output / "SCHEDULE.json")["stages"]],
            ["nested_dedup", "semantic_ownership", "reentry", "restore", "refine", "recover"],
        )
        self.assertEqual(len(store.observations["regions"]), 12)
        for f in range(12):
            np.testing.assert_array_equal(store.get(1, f)[0], body_mask(LEFT))
        self.assertEqual(final["persons"][0]["frames"], person(1, range(12))["frames"])
        self.assertEqual(
            before, {path: path.read_bytes() for path in source.parent.iterdir()}
        )
        self.assertEqual(
            [call["stage"] for call in backend.semantic_calls],
            ["semantic", "region_probe"],
        )
        self.assertEqual(
            self.calls(backend, "semantic")[0]["prompts"], ["person", "head", "snowman"]
        )
        self.assertEqual(
            self.calls(backend, "region_probe")[0]["targets"], {"1": [0, 5, 11]}
        )
        self.assertEqual(
            self.stage(output, "refine")["reason"], "no_geometry_or_head_ambiguity"
        )
        self.assertFalse((output / "dense_semantic").exists())

    def test_dense_cadence_includes_last_frame_once(self):
        for count in (1, 12, 13):
            with self.subTest(frame_count=count):
                (source, _) = self.source(frame_count=count, name=f"source-{count}")
                backend = InjectedEvidence()
                (output, receipt) = self.execute(source, backend, f"out-{count}")
                self.complete(output, receipt, 1)
                expected = sorted(set(range(0, count, 2)) | {count - 1})
                self.assertEqual(
                    [
                        row["frame"]
                        for row in read_json(output / "DENSE_FACES.json")["frames"]
                    ],
                    expected,
                )
                self.assertEqual(len(backend.dense_calls), 1)

    def test_metadata_and_sample_id_do_not_select_tasks(self):
        (source, observations) = self.source(
            frame_count=24, archive=[person(9, [0], RIGHT)]
        )
        observations.update(
            sample_id="sample_22",
            metadata={"plan": "first"},
            target_count=99,
            reference_images=["not-read.jpg"],
            labels=["not-used"],
        )
        self.write_source(source, observations)
        first_backend = InjectedEvidence()
        (first, first_receipt) = self.execute(source, first_backend, "first")
        observations.update(
            sample_id="unseen-renamed-video",
            metadata={"plan": "opposite"},
            target_count=0,
            reference_images=[],
            labels=[],
        )
        alternate = source.parent / "renamed.json"
        self.write_source(alternate, observations)
        second_backend = InjectedEvidence()
        (second, second_receipt) = self.execute(alternate, second_backend, "second")
        (_, first_store) = self.complete(first, first_receipt, 1)
        (_, second_store) = self.complete(second, second_receipt, 1)
        self.assertEqual(first_backend.semantic_calls, second_backend.semantic_calls)
        self.assertEqual(
            read_json(first / "SCHEDULE.json"), read_json(second / "SCHEDULE.json")
        )
        first_tasks = {p.name: read_json(p) for p in first.glob("*_TASKS.json")}
        second_tasks = {p.name: read_json(p) for p in second.glob("*_TASKS.json")}
        self.assertEqual(first_tasks, second_tasks)
        self.assertEqual(first_store.observations, second_store.observations)
        for f in range(24):
            np.testing.assert_array_equal(
                first_store.get(1, f)[0], second_store.get(1, f)[0]
            )

    def test_missing_region_index_automatically_runs_recovery(self):
        for missing in ("some", "all"):
            with self.subTest(missing=missing):
                (source, observations) = self.source(name=f"source-{missing}")
                frames = [2, 9] if missing == "some" else list(range(12))
                if missing == "all":
                    observations.pop("candidate_region_index")
                else:
                    for f in frames:
                        observations["candidate_region_index"].pop(f"1/{f}")
                self.write_source(source, observations)
                backend = InjectedEvidence()
                (output, receipt) = self.execute(source, backend, f"out-{missing}")
                (final, store) = self.complete(output, receipt, 1)
                self.assertEqual(
                    self.calls(backend, "missing_semantic"),
                    [
                        dict(
                            stage="missing_semantic",
                            targets={"1": frames},
                            prompts=["person"],
                        )
                    ],
                )
                self.assertEqual(
                    self.stage(output, "recover")["repaired_frames"], len(frames)
                )
                self.assertIn(
                    "recover_missing_region_index",
                    [a["type"] for a in final["final_actions"]],
                )
                for f in frames:
                    entry = final["candidate_region_index"][f"1/{f}"]
                    self.assertTrue(Path(entry["extra_bundle"]).is_file())
                    np.testing.assert_array_equal(store.get(1, f)[0], body_mask(LEFT))

    def attach_current_ledger(self, source, observations, *, real=(), absent=()):
        rows = []
        person = observations["persons"][0]
        for frame in sorted(set(real) | set(absent)):
            oid = f"S:{frame}:0"
            person.setdefault("observation_ids", {})[str(frame)] = oid
            descriptor = None
            if frame in real:
                mask = body_mask(person["frames"][str(frame)])
                mask[20:24, 16:20] = False
                path = source.parent / f"crop-{frame}.npz"
                (x, y, right, bottom) = person["frames"][str(frame)]
                np.savez_compressed(
                    path, m0=np.packbits(mask[y:bottom, x:right], axis=-1)
                )
                descriptor = dict(
                    mask_file=str(path),
                    mask_index=0,
                    crop_box=person["frames"][str(frame)],
                    mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            rows.append(
                dict(
                    id=oid,
                    frame=frame,
                    box=person["frames"][str(frame)],
                    visible_region=descriptor,
                )
            )
        ledger = source.parent / "ledger.json"
        ledger.write_text(
            json.dumps(
                dict(
                    height=SHAPE[0],
                    width=SHAPE[1],
                    frame_count=observations["frame_count"],
                    video=observations["video"],
                    video_sha256=observations["video_sha256"],
                    observations=rows,
                )
            )
        )
        observations["ledger_path"] = "ledger.json"
        observations["ledger_sha256"] = hashlib.sha256(ledger.read_bytes()).hexdigest()
        self.write_source(source, observations)
        return ledger

    def test_current_ledger_all_absent_skips_only_r8_semantic(self):
        (source, observations) = self.source()
        observations["candidate_region_index"] = {}
        observations.pop("candidate_region_bundle")
        self.attach_current_ledger(source, observations, absent=range(12))
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        self.assertEqual(self.calls(backend, "missing_semantic"), [])
        self.assertEqual(read_json(output / "recover_TASKS.json")["targets"], {})
        self.assertFalse((output / "recovered").exists())
        self.assertEqual(store.observations["schema"], "final-regions-v2")
        self.assertEqual(store.observations["regions"], {})
        self.assertEqual(
            final["persons"][0]["frames"], observations["persons"][0]["frames"]
        )
        self.assertEqual(final["candidate_region_index"], {})
        self.assertEqual(receipt["recovered_mask_count"], 0)
        self.assertEqual(receipt["proven_absent_count"], 12)
        self.assertEqual(receipt["repaired_frames"], 0)
        self.assertEqual(self.stage(output, "recover")["proven_absent_count"], 12)
        for frame in range(12):
            self.assertIsNone(store.get(1, frame))
        self.assertEqual(
            [call["stage"] for call in backend.semantic_calls],
            ["semantic", "region_probe"],
        )

    def test_current_ledger_partial_resolution_schedules_only_unknown(self):
        (source, observations) = self.source()
        for frame in (1, 2, 3):
            observations["candidate_region_index"].pop(f"1/{frame}")
        self.attach_current_ledger(source, observations, real=[1], absent=[2])
        before = {path: path.read_bytes() for path in source.parent.iterdir()}
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        self.assertEqual(
            self.calls(backend, "missing_semantic"),
            [dict(stage="missing_semantic", targets={"1": [3]}, prompts=["person"])],
        )
        self.assertEqual(receipt["recovered_mask_count"], 1)
        self.assertEqual(receipt["proven_absent_count"], 1)
        self.assertEqual(receipt["repaired_frames"], 1)
        self.assertEqual(self.stage(output, "recover")["repaired_frames"], 1)
        self.assertEqual(
            final["persons"][0]["frames"], observations["persons"][0]["frames"]
        )
        for key, entry in observations["candidate_region_index"].items():
            self.assertEqual(final["candidate_region_index"][key], entry)
        measured = body_mask(LEFT)
        measured[20:24, 16:20] = False
        np.testing.assert_array_equal(store.get(1, 1)[0], measured)
        self.assertIsNone(store.get(1, 2))
        for frame in (0, 3):
            np.testing.assert_array_equal(store.get(1, frame)[0], body_mask(LEFT))
        self.assertEqual(
            before, {path: path.read_bytes() for path in source.parent.iterdir()}
        )
        with np.load(output / "current_region_availability" / "regions.npz") as bundle:
            self.assertEqual(bundle["packed"].shape[0], 1)

    def test_current_ledger_tampering_fails_before_r8_semantic(self):
        (source, observations) = self.source()
        observations["candidate_region_index"].pop("1/2")
        ledger = self.attach_current_ledger(source, observations, absent=[2])
        ledger.write_text(ledger.read_text() + "\n")
        backend = InjectedEvidence()
        output = self.root / "out"
        with self.assertRaisesRegex(ValueError, "ledger_sha256 mismatch"):
            run(source, None, output, device="cpu", backend=backend)
        self.failed(output, "recover")
        self.assertEqual(self.calls(backend, "missing_semantic"), [])
        self.assertFalse((output / "current_region_availability").exists())

    def test_empty_unknown_semantic_never_becomes_verified_absence(self):

        class EmptyMissingEvidence(InjectedEvidence):

            def semantic(self, observations, targets, prompts, output_dir):
                result = super().semantic(observations, targets, prompts, output_dir)
                if Path(output_dir).name == "missing_semantic":
                    for row in result["frames"]:
                        row["parts"]["person"] = []
                        save_masks(Path(output_dir) / f"{row['frame']}_person.npz", [])
                return result

        for ledger in (False, True):
            with self.subTest(ledger=ledger):
                (source, observations) = self.source(name=f"source-{ledger}")
                for frame in (1, 2, 3):
                    observations["candidate_region_index"].pop(f"1/{frame}")
                if ledger:
                    self.attach_current_ledger(
                        source, observations, real=[1], absent=[2]
                    )
                else:
                    self.write_source(source, observations)
                backend = EmptyMissingEvidence()
                output = self.root / f"out-{ledger}"
                with self.assertRaisesRegex(ValueError, "No unique missing region"):
                    run(source, None, output, device="cpu", backend=backend)
                self.failed(output, "recover")
                self.assertEqual(
                    self.calls(backend, "missing_semantic")[0]["targets"],
                    {"1": [3] if ledger else [1, 2, 3]},
                )
                self.assertFalse((output / "final_regions").exists())

    def test_unused_ledger_is_not_read_without_missing_tasks(self):
        (source, observations) = self.source()
        observations.update(
            ledger_path="absent-ledger.json", ledger_sha256="not-consumed"
        )
        self.write_source(source, observations)
        (output, receipt) = self.execute(source, InjectedEvidence())
        self.complete(output, receipt, 1)
        self.assertIsNone(receipt["current_region_availability"])
        self.assertFalse((output / "current_region_availability").exists())

    def test_invalid_source_fails_without_complete_or_backend_calls(self):
        cases = (
            "version",
            "count",
            "frame_count",
            "frame",
            "duplicate_person",
            "row",
            "index_box",
            "box",
            "sha256",
            "video",
            "bundle",
            "json",
        )
        for case in cases:
            with self.subTest(case=case):
                (source, observations) = self.source(name=f"source-{case}")
                if case == "version":
                    observations["algorithm_version"] = "base_variant"
                elif case == "count":
                    observations["person_count"] = 2
                elif case == "frame_count":
                    observations["frame_count"] = 0
                elif case == "frame":
                    observations["persons"][0]["frames"]["12"] = LEFT
                elif case == "duplicate_person":
                    observations["persons"].append(
                        copy.deepcopy(observations["persons"][0])
                    )
                elif case == "row":
                    observations["candidate_region_index"]["1/0"]["row"] = 999
                elif case == "index_box":
                    observations["candidate_region_index"]["1/0"]["box"] = RIGHT
                elif case == "box":
                    observations["persons"][0]["frames"]["0"] = [-1, 0, 32, 56]
                elif case == "sha256":
                    observations["video_sha256"] = "0" * 64
                elif case == "video":
                    observations["video"] = str(source.parent / "absent.mp4")
                elif case == "bundle":
                    observations["candidate_region_bundle"] = str(
                        source.parent / "absent.npz"
                    )
                self.write_source(source, observations)
                if case == "json":
                    source.write_text("{broken")
                backend = InjectedEvidence()
                output = self.root / f"out-{case}"
                with self.assertRaises(ValueError):
                    run(source, None, output, device="cpu", backend=backend)
                self.failed(output, "input")
                self.assertEqual(backend.dense_calls, [])
                self.assertEqual(backend.semantic_calls, [])

    def test_incomplete_or_duplicate_dense_evidence_is_rejected(self):
        (source, _) = self.source()
        for fault in ("missing_interior", "missing_last", "duplicate", "extra"):
            with self.subTest(fault=fault):
                backend = InjectedEvidence(dense_fault=fault)
                output = self.root / fault
                with self.assertRaisesRegex(ValueError, "Dense face evidence"):
                    run(source, None, output, device="cpu", backend=backend)
                self.failed(output, "dense_faces")
                self.assertEqual(backend.semantic_calls, [])

    def test_invalid_semantic_evidence_is_rejected(self):
        (source, _) = self.source()
        for fault in (
            "missing_frame",
            "duplicate_frame",
            "extra_frame",
            "wrong_targets",
            "missing_prompt",
            "missing_npz",
        ):
            with self.subTest(fault=fault):
                backend = InjectedEvidence(semantic_fault=fault)
                output = self.root / fault
                error = FileNotFoundError if fault == "missing_npz" else ValueError
                with self.assertRaises(error):
                    run(source, None, output, device="cpu", backend=backend)
                self.failed(output, "semantic_ownership")

    def test_existing_output_is_never_overwritten(self):
        (source, _) = self.source()
        (output, receipt) = self.execute(source, InjectedEvidence())
        self.complete(output, receipt, 1)
        before = {
            str(p.relative_to(output)): p.read_bytes()
            for p in output.rglob("*")
            if p.is_file()
        }
        backend = InjectedEvidence()
        with self.assertRaises(FileExistsError):
            run(source, None, output, device="cpu", backend=backend)
        self.assertEqual(
            before,
            {
                str(p.relative_to(output)): p.read_bytes()
                for p in output.rglob("*")
                if p.is_file()
            },
        )
        self.assertEqual(backend.dense_calls, [])
        self.assertEqual(backend.semantic_calls, [])

    def test_before_mixed_archive_alone_preserves_regions_without_reconstruction(self):
        (source, observations) = self.source(
            frame_count=24, archive=[person(1, range(24)), person(9, range(24), RIGHT)]
        )
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        self.assertEqual(
            self.calls(backend, "region_probe")[0]["targets"], {"1": [0, 11, 23]}
        )
        self.assertEqual(self.calls(backend, "dense_semantic"), [])
        self.assertEqual(self.calls(backend, "restore_probe"), [])
        self.assertEqual(read_json(output / "refine_TASKS.json")["reasons"], [])
        self.assertIs(self.stage(output, "refine")["applied"], False)
        self.assertEqual(
            final["candidate_region_index"], observations["candidate_region_index"]
        )
        self.assertEqual(
            final["persons"][0]["frames"], observations["persons"][0]["frames"]
        )
        self.assertEqual(receipt["policy"], "mask_supported_ambiguity_v3")
        for f in range(24):
            np.testing.assert_array_equal(store.get(1, f)[0], body_mask(LEFT))

    def test_r1_removes_short_nested_repeat_without_independent_face(self):
        (source, _) = self.source(
            frame_count=40,
            people=[person(1, range(40)), person(2, [0, 2], [12, 36, 28, 52])],
        )
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        nested = read_json(output / "nested_dedup_observations.json")
        duplicate = next((p for p in nested["persons"] if p["person_id"] == 2))
        self.assertEqual(
            (duplicate["role"], duplicate["alias_target"]), ("duplicate_observation", 1)
        )
        action = next(
            (
                a
                for a in final["final_actions"]
                if a["type"] == "short_nested_region_without_independent_head"
            )
        )
        self.assertEqual(action["face_frames_checked"], 2)
        self.assertEqual(
            self.calls(backend, "semantic")[0]["targets"], {"1": [0, 19, 39]}
        )
        self.assertEqual({p["person_id"] for p in store.observations["persons"]}, {1})
        self.assertTrue(any((p["person_id"] == 2 for p in final["final_archive"])))

    def test_r4_snowman_can_reduce_main_count_to_zero(self):
        (source, _) = self.source()
        backend = InjectedEvidence(snowman=True)
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 0)
        self.assertEqual(final["persons"][0]["role"], "nonphysical_snowman")
        self.assertEqual(store.observations["regions"], {})
        self.assertEqual(
            [call["stage"] for call in backend.semantic_calls], ["semantic"]
        )

    def test_r5_same_face_reentry_merges_but_shot_cut_blocks(self):
        (source, _) = self.source(people=[person(1, range(4)), person(2, range(6, 12))])
        for cut in (False, True):
            with self.subTest(cut=cut):
                backend = InjectedEvidence(faces=True, cut=cut)
                (output, receipt) = self.execute(source, backend, f"out-{cut}")
                (final, store) = self.complete(output, receipt, 2 if cut else 1)
                pairs = read_json(output / "reentry_TASKS.json")["pairs"]
                self.assertEqual(len(pairs), 1)
                self.assertEqual(pairs[0]["kind"], "reentry")
                self.assertEqual(pairs[0]["gap"], 3)
                self.assertGreaterEqual(pairs[0]["face"], 0.6)
                actions = [a["type"] for a in final["final_actions"]]
                if cut:
                    self.assertNotIn("single_shot_face_supported_reentry", actions)
                    self.assertEqual({p["person_id"] for p in final["persons"]}, {1, 2})
                else:
                    self.assertIn("single_shot_face_supported_reentry", actions)
                    self.assertEqual([p["person_id"] for p in final["persons"]], [2])
                    self.assertEqual(
                        set(final["persons"][0]["frames"]),
                        {str(f) for f in list(range(4)) + list(range(6, 12))},
                    )
                    self.assertNotIn("1/0", final["candidate_region_index"])
                    np.testing.assert_array_equal(store.get(2, 0)[0], body_mask(LEFT))
                self.assertEqual(self.calls(backend, "dense_semantic"), [])

    def test_r6_three_sample_probe_then_independent_head_full_frame_restore(self):
        (source, observations) = self.source(
            archive=[person(2, range(1, 9), RIGHT)],
            actions=[dict(type="retire", person=2, reason="mixed_duplicate")],
        )
        observations["mixed_region_archive"] = []
        self.write_source(source, observations)
        backend = InjectedEvidence()
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 2)
        self.assertEqual(
            self.calls(backend, "restore_probe"),
            [
                dict(
                    stage="restore_probe",
                    targets={"2": [1, 4, 8]},
                    prompts=["person", "head"],
                )
            ],
        )
        self.assertEqual(
            self.calls(backend, "restore_full"),
            [
                dict(
                    stage="restore_full",
                    targets={"2": list(range(1, 9))},
                    prompts=["person", "head"],
                )
            ],
        )
        calls = [call["stage"] for call in backend.semantic_calls]
        self.assertLess(calls.index("restore_probe"), calls.index("restore_full"))
        restored = next(
            (
                p
                for p in read_json(output / "restore_observations.json")["persons"]
                if p["person_id"] == 2
            )
        )
        self.assertEqual(restored["region_kind"], "final_sam31_independent_head")
        self.assertEqual(set(restored["frames"]), {str(f) for f in range(1, 9)})
        self.assertEqual(
            self.stage(output, "restore")["full_targets"], {"2": list(range(1, 9))}
        )
        self.assertEqual(
            [
                a["pid"]
                for a in final["final_actions"]
                if a["type"] == "restore_independent_head_person"
            ],
            [2],
        )
        for f in range(1, 9):
            np.testing.assert_array_equal(store.get(2, f)[0], body_mask(RIGHT))
            self.assertNotEqual(
                final["candidate_region_index"][f"2/{f}"].get("extra_bundle"),
                final["candidate_region_bundle"],
            )

    def test_r6_full_evidence_rechecks_unsampled_frames(self):
        (source, observations) = self.source(
            archive=[person(2, range(1, 9), RIGHT)],
            actions=[dict(type="retire", person=2, reason="mixed_duplicate")],
        )
        observations["mixed_region_archive"] = []
        self.write_source(source, observations)
        backend = InjectedEvidence(missing_archive_head=2)
        (output, receipt) = self.execute(source, backend)
        (final, _) = self.complete(output, receipt, 1)
        restored = self.stage(output, "restore")
        self.assertEqual(
            [candidate["pid"] for candidate in restored["sampled_candidates"]], [2]
        )
        self.assertEqual(restored["full_frame_accepted"], [])
        self.assertEqual(
            self.calls(backend, "restore_full")[0]["targets"], {"2": list(range(1, 9))}
        )
        self.assertNotIn(
            "restore_independent_head_person",
            [a["type"] for a in final["final_actions"]],
        )
        self.assertFalse((output / "restored").exists())

    def test_r7_stable_unanchored_track_fails_instead_of_succeeding(self):
        (source, _) = self.source(frame_count=24)
        backend = InjectedEvidence(unanchored=True, extra_probe_head=True)
        output = self.root / "out"
        with self.assertRaisesRegex(ValueError, "Unanchored canonical track"):
            run(source, None, output, device="cpu", backend=backend)
        failure = self.failed(output, "refine")
        self.assertEqual(failure["error_type"], "ValueError")
        canonical = read_json(output / "CANONICAL.json")
        self.assertEqual(len(canonical["valid"]), 1)
        self.assertEqual(canonical["scores"], [[0.0]])
        self.assertEqual(len(canonical["tracks"][0]["frames"]), 24)
        self.assertEqual(len(canonical["tracks"][0]["head_frames"]), 24)
        self.assertEqual(
            [call["stage"] for call in backend.semantic_calls][-2:],
            ["region_probe", "dense_semantic"],
        )
        self.assertFalse((output / "final_regions").exists())
        self.assertFalse((output / "recover_TASKS.json").exists())

    def test_r7_no_stable_tracks_is_not_eligible_and_preserves_count(self):
        (source, observations) = self.source()
        backend = InjectedEvidence(extra_probe_head=True)
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 1)
        refined = self.stage(output, "refine")
        self.assertIs(refined["applied"], False)
        self.assertEqual(refined["reason"], "no_stable_canonical_tracks")
        self.assertEqual(read_json(output / "CANONICAL.json")["valid"], [])
        self.assertEqual(
            self.calls(backend, "dense_semantic")[0]["targets"], {"1": list(range(12))}
        )
        self.assertEqual(
            final["persons"][0]["frames"], observations["persons"][0]["frames"]
        )
        self.assertEqual(
            final["candidate_region_index"], observations["candidate_region_index"]
        )
        self.assertFalse((output / "refined").exists())
        np.testing.assert_array_equal(store.get(1, 11)[0], body_mask(LEFT))

    def test_r7_partial_tracking_does_not_delete_unrepresented_people(self):
        (source, observations) = self.source(
            frame_count=24, people=[person(1, range(24)), person(2, range(24), RIGHT)]
        )
        backend = InjectedEvidence(partial_dense=True, extra_probe_head=True)
        (output, receipt) = self.execute(source, backend)
        (final, store) = self.complete(output, receipt, 2)
        refined = self.stage(output, "refine")
        self.assertFalse(refined["applied"])
        self.assertEqual(refined["reason"], "unexplained_observations")
        self.assertFalse(refined["replacement"]["accepted"])
        self.assertEqual(
            refined["replacement"]["replaced_observations"],
            [dict(person=2, frames_checked=24, unexplained_frames=list(range(24)))],
        )
        self.assertEqual({p["person_id"] for p in final["persons"]}, {1, 2})
        np.testing.assert_array_equal(store.get(2, 0)[0], body_mask(RIGHT))

    def test_r7_replaces_duplicate_observations_only_with_full_frame_explanation(self):
        (source, _) = self.source(
            frame_count=24, people=[person(1, range(24)), person(2, range(24))]
        )
        backend = InjectedEvidence(partial_dense=True)
        (output, receipt) = self.execute(source, backend)
        self.complete(output, receipt, 1)
        refined = self.stage(output, "refine")
        self.assertTrue(refined["applied"])
        self.assertTrue(refined["replacement"]["accepted"])
        self.assertEqual(
            refined["replacement"]["replaced_observations"],
            [dict(person=2, frames_checked=24, unexplained_frames=[])],
        )

    def test_r7_cut_guard_does_not_merge_regions_across_identity_changes(self):
        (source, _) = self.source(frame_count=24)
        backend = InjectedEvidence(cut=True, extra_probe_head=True)
        (output, receipt) = self.execute(source, backend)
        self.complete(output, receipt, 1)
        refined = self.stage(output, "refine")
        self.assertFalse(refined["applied"])
        self.assertEqual(refined["reason"], "shot_transition_requires_identity_evidence")
        self.assertEqual(refined["abrupt_frames"], [6])
        self.assertEqual(self.calls(backend, "dense_semantic"), [])

    def test_r7_backend_errors_propagate_and_do_not_become_not_eligible(self):
        (source, _) = self.source()
        for error in (
            ValueError("invalid dense masks"),
            RuntimeError("backend unavailable"),
        ):
            with self.subTest(error=type(error).__name__):
                backend = InjectedEvidence(semantic_error=error, extra_probe_head=True)
                output = self.root / type(error).__name__
                with self.assertRaises(type(error)) as caught:
                    run(source, None, output, device="cpu", backend=backend)
                self.assertIs(caught.exception, error)
                self.failed(output, "refine")
                self.assertFalse((output / "recover_TASKS.json").exists())
                self.assertEqual(
                    [call["stage"] for call in backend.semantic_calls][-2:],
                    ["region_probe", "dense_semantic"],
                )

    def test_r6_only_absent_mixed_retirements_are_scheduled(self):
        cases = (
            (
                "background",
                "background",
                [dict(type="retire", person=2, reason="mixed_duplicate")],
            ),
            (
                "duplicate",
                "duplicate_observation",
                [dict(type="retire", person=2, reason="mixed_duplicate")],
            ),
            ("main", "main", [dict(type="retire", person=2, reason="mixed_duplicate")]),
            ("no_retirement", None, []),
            (
                "other_reason",
                None,
                [dict(type="retire", person=2, reason="background")],
            ),
            (
                "other_person",
                None,
                [dict(type="retire", person=3, reason="mixed_duplicate")],
            ),
            (
                "other_type",
                None,
                [dict(type="merge", person=2, reason="mixed_duplicate")],
            ),
        )
        for name, role, actions in cases:
            with self.subTest(case=name):
                people = [person(1, range(12))]
                if role is not None:
                    people.append(person(2, range(12), RIGHT, role=role))
                (source, observations) = self.source(
                    people=people,
                    archive=[person(2, range(12), RIGHT)],
                    actions=actions,
                    name=name,
                )
                before = copy.deepcopy(observations)
                (current, archived) = restoration_input(observations)
                self.assertEqual(archived, [])
                self.assertEqual(current, before)
                self.assertEqual(observations, before)
                backend = InjectedEvidence()
                (output, receipt) = self.execute(source, backend, f"out-{name}")
                (final, _) = self.complete(output, receipt, 2 if role == "main" else 1)
                self.assertEqual(self.calls(backend, "restore_probe"), [])
                self.assertEqual(self.calls(backend, "restore_full"), [])
                self.assertEqual(
                    [(p["person_id"], p["role"]) for p in final["persons"]],
                    [(p["person_id"], p["role"]) for p in people],
                )

    def test_r6_retired_archive_needs_three_observed_frames_and_preserves_background(
        self,
    ):
        observations = dict(
            persons=[person(1, range(4)), person(4, range(4), RIGHT, "background")],
            before_mixed_region_archive=[
                person(2, range(3), RIGHT),
                person(3, range(2), RIGHT),
            ],
            mixed_region_archive=[],
            **{
                "standard_actions": [
                    dict(type="retire", person=p, reason="mixed_duplicate")
                    for p in (2, 3)
                ]
            },
        )
        before = copy.deepcopy(observations)
        (current, archived) = restoration_input(observations)
        self.assertEqual([p["person_id"] for p in archived], [2])
        self.assertEqual(current["persons"][:2], before["persons"])
        self.assertEqual(current["persons"][2]["role"], "archive_candidate")
        self.assertEqual(observations, before)

    def pixel_fixture(self, people, masks, heads=(), name="pixels"):
        (source, observations) = self.source(people=people, frame_count=5, name=name)
        rows = []
        for key, entry in observations["candidate_region_index"].items():
            mask = masks[int(key.split("/")[0])]
            (yy, xx) = np.where(mask)
            entry["box"] = [
                int(xx.min()),
                int(yy.min()),
                int(xx.max()) + 1,
                int(yy.max()) + 1,
            ]
            rows.append(mask)
        save_masks(Path(observations["candidate_region_bundle"]), rows)
        directory = source.parent / "region_probe"
        directory.mkdir()
        save_masks(directory / "0_head.npz", list(heads))
        parts = []
        for i, mask in enumerate(heads):
            supports = []
            for p in people:
                (x, y, right, bottom) = p["frames"]["0"]
                n = int(mask[y:bottom, x:right].sum())
                supports.append(
                    dict(
                        pid=p["person_id"],
                        inside=n / int(mask.sum()),
                        coverage=n / ((right - x) * (bottom - y)),
                    )
                )
            parts.append(dict(mask=i, supports=supports))
        semantic = dict(frames=[dict(frame=0, parts=dict(head=parts))])
        return (observations, semantic, dict(frames=[]), directory)

    def test_r7_head_support_uses_pixels_not_enclosing_boxes(self):
        (first, second) = (head_mask(LEFT), head_mask([8, 32, 32, 56]))
        self.assertFalse((first & second).any())
        for supported in (False, True):
            with self.subTest(supported=supported):
                mask = body_mask(LEFT)
                if not supported:
                    mask[second] = False
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5))],
                    {1: mask},
                    [first, second],
                    name=f"heads-{supported}",
                )
                self.assertTrue(
                    all(
                        (
                            h["supports"][0]["inside"] == 1
                            for h in sem["frames"][0]["parts"]["head"]
                        )
                    )
                )
                before = copy.deepcopy(o)
                reasons = dense_region_reasons(o, sem, dense, directory)
                self.assertEqual(o, before)
                self.assertEqual(len(reasons), int(supported))
                if supported:
                    self.assertEqual(reasons[0]["kind"], "multiple_heads_in_region")
                    self.assertEqual(reasons[0]["heads"], [0, 1])
                    self.assertTrue(
                        all(
                            (
                                p["inside"] == 1 and p["coverage"] > 0.015
                                for p in reasons[0]["pixel_evidence"]
                            )
                        )
                    )

    def test_r7_nested_boxes_require_actual_containment_and_temporal_coverage(self):
        outer = [4, 4, 36, 60]
        for overlap, missing in ((False, 0), (True, 0), (True, 1), (True, 2)):
            with self.subTest(overlap=overlap, missing=missing):
                (inner_mask, outer_mask) = (body_mask(LEFT), body_mask(outer))
                if not overlap:
                    outer_mask[inner_mask] = False
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5)), person(2, range(5), outer)],
                    {1: inner_mask, 2: outer_mask},
                    name=f"nested-{overlap}-{missing}",
                )
                for f in range(missing):
                    del o["candidate_region_index"][f"2/{f}"]
                reasons = dense_region_reasons(o, sem, dense, directory)
                self.assertEqual(len(reasons), int(overlap and missing <= 1))
                if reasons:
                    self.assertEqual(reasons[0]["kind"], "nested_region_pair")
                    self.assertEqual(reasons[0]["actual_coverage"], (5 - missing) / 5)
                    self.assertTrue(
                        all(
                            (
                                p["containment"] == 1
                                for p in reasons[0]["pixel_evidence"]
                            )
                        )
                    )

    def test_r7_shared_face_requires_same_face_in_both_actual_masks_twice(self):
        (left, right, face_box) = ([8, 8, 48, 56], [28, 8, 68, 56], [32, 10, 44, 18])
        cases = ((False, 2, 0.99), (True, 2, 0.99), (True, 1, 0.99), (True, 2, 0.7))
        for supported, frames, det in cases:
            with self.subTest(supported=supported, frames=frames, det=det):
                masks = {1: body_mask(left), 2: body_mask(right)}
                if not supported:
                    masks[2][10:18, 32:44] = False
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5), left), person(2, range(5), right)],
                    masks,
                    name=f"face-{supported}-{frames}-{det}",
                )
                dense["frames"] = [
                    dict(
                        frame=f, shape=list(SHAPE), faces=[dict(box=face_box, det=det)]
                    )
                    for f in (0, 2)[:frames]
                ]
                reasons = dense_region_reasons(o, sem, dense, directory)
                self.assertEqual(
                    len(reasons), int(supported and frames == 2 and (det > 0.7))
                )
                if reasons:
                    self.assertEqual(reasons[0]["kind"], "shared_face_observation")
                    self.assertEqual(len(reasons[0]["pixel_evidence"]), 2)
                    self.assertTrue(
                        all(
                            (
                                p["inside"] == [1.0, 1.0]
                                for p in reasons[0]["pixel_evidence"]
                            )
                        )
                    )

    def test_r7_shared_face_needs_two_pixel_supported_frames_not_just_nominations(self):
        (left, right) = ([8, 8, 48, 56], [28, 8, 68, 56])
        (o, sem, dense, directory) = self.pixel_fixture(
            [person(1, range(5), left), person(2, range(5), right)],
            {1: body_mask(left), 2: body_mask(right)},
        )
        unsupported = body_mask(right)
        unsupported[10:18, 32:44] = False
        bundle = directory / "unsupported.npz"
        save_masks(bundle, [unsupported])
        o["candidate_region_index"]["2/2"] = dict(row=0, extra_bundle=str(bundle))
        dense["frames"] = [
            dict(frame=f, faces=[dict(box=[32, 10, 44, 18], det=0.99)]) for f in (0, 2)
        ]
        self.assertEqual(dense_region_reasons(o, sem, dense, directory), [])

    def test_r7_pixel_containment_preserves_point85_boundary(self):
        outer = [4, 4, 36, 60]
        inner = np.zeros(SHAPE, dtype=bool)
        inner[10:20, 10:20] = True
        for n in (84, 85):
            with self.subTest(intersection=n):
                mask = body_mask(outer)
                mask[inner] = False
                (yy, xx) = np.where(inner)
                mask[yy[:n], xx[:n]] = True
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5)), person(2, range(5), outer)],
                    {1: inner, 2: mask},
                    name=f"containment-{n}",
                )
                reasons = dense_region_reasons(o, sem, dense, directory)
                self.assertEqual(len(reasons), int(n == 85))

    def test_r7_head_pixel_support_and_coverage_boundaries_are_strict(self):
        box = [8, 8, 48, 58]
        full = np.zeros(SHAPE, dtype=bool)
        full[8:58, 8:48] = True
        first = np.zeros(SHAPE, dtype=bool)
        first[10:20, 10:20] = True
        for criterion in ("inside", "coverage"):
            for passes in (False, True):
                with self.subTest(criterion=criterion, passes=passes):
                    second = np.zeros(SHAPE, dtype=bool)
                    mask = full.copy()
                    if criterion == "inside":
                        second[30:40, 10:20] = True
                        (yy, xx) = np.where(second)
                        removed = 19 if passes else 20
                        mask[yy[:removed], xx[:removed]] = False
                    else:
                        second[30, 10 : 10 + (31 if passes else 30)] = True
                    (o, sem, dense, directory) = self.pixel_fixture(
                        [person(1, range(5), box)],
                        {1: mask},
                        [first, second],
                        name=f"{criterion}-{passes}",
                    )
                    reasons = dense_region_reasons(o, sem, dense, directory)
                    self.assertEqual(len(reasons), int(passes))

    def test_r7_extra_bundle_and_both_shape_forms(self):
        (first, second) = (head_mask(LEFT), head_mask([8, 32, 32, 56]))
        for short_shape in (False, True):
            with self.subTest(short_shape=short_shape):
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5))],
                    {1: body_mask(LEFT)},
                    [first, second],
                    name=f"extra-{short_shape}",
                )
                bundle = Path(o.pop("candidate_region_bundle"))
                for entry in o["candidate_region_index"].values():
                    entry["extra_bundle"] = str(bundle)
                if short_shape:
                    for path in (bundle, directory / "0_head.npz"):
                        with np.load(path, allow_pickle=False) as data:
                            packed = data["packed"]
                        np.savez_compressed(path, packed=packed, shape=SHAPE)
                before = copy.deepcopy(o)
                reasons = dense_region_reasons(o, sem, dense, directory)
                self.assertEqual(len(reasons), 1)
                self.assertEqual(o, before)

    def test_r7_missing_actual_masks_do_not_substitute_rectangles(self):
        heads = [head_mask(LEFT), head_mask([8, 32, 32, 56])]
        (o, sem, dense, directory) = self.pixel_fixture(
            [person(1, range(5)), person(2, range(5))],
            {1: body_mask(LEFT), 2: body_mask(LEFT)},
            heads,
        )
        o.pop("candidate_region_index")
        o.pop("candidate_region_bundle")
        dense["frames"] = [
            dict(frame=f, faces=[dict(box=[12, 10, 28, 18], det=0.99)]) for f in (0, 2)
        ]
        self.assertEqual(dense_region_reasons(o, sem, dense, directory), [])
        (source, observations) = self.source()
        observations.pop("candidate_region_index")
        self.write_source(source, observations)
        backend = InjectedEvidence(extra_probe_head=True)
        (output, receipt) = self.execute(source, backend)
        self.complete(output, receipt, 1)
        self.assertEqual(self.calls(backend, "dense_semantic"), [])
        self.assertEqual(self.stage(output, "recover")["repaired_frames"], 12)

    def test_r7_bad_pixel_evidence_errors_instead_of_authorizing_or_skipping(self):
        cases = (
            "candidate_row",
            "candidate_npz",
            "candidate_dimensions",
            "head_row",
            "head_npz",
            "head_dimensions",
            "head_packed",
            "head_missing",
        )
        for fault in cases:
            with self.subTest(fault=fault):
                (o, sem, dense, directory) = self.pixel_fixture(
                    [person(1, range(5))],
                    {1: body_mask(LEFT)},
                    [head_mask(LEFT)],
                    name=fault,
                )
                head_path = directory / "0_head.npz"
                candidate_path = Path(o["candidate_region_bundle"])
                if fault == "candidate_row":
                    o["candidate_region_index"]["1/0"]["row"] = 999
                elif fault == "candidate_npz":
                    candidate_path.write_bytes(b"not an npz")
                elif fault == "candidate_dimensions":
                    np.savez_compressed(
                        candidate_path,
                        packed=np.zeros((5, 32, 12), np.uint8),
                        shape=[5, 32, 96],
                    )
                elif fault == "head_row":
                    sem["frames"][0]["parts"]["head"][0]["mask"] = 9
                elif fault == "head_npz":
                    head_path.write_bytes(b"not an npz")
                elif fault == "head_dimensions":
                    np.savez_compressed(
                        head_path,
                        packed=np.zeros((1, 32, 12), np.uint8),
                        shape=[1, 32, 96],
                    )
                elif fault == "head_packed":
                    np.savez_compressed(
                        head_path,
                        packed=np.zeros((1, 64, 11), np.uint8),
                        shape=[1, *SHAPE],
                    )
                else:
                    head_path.unlink()
                with self.assertRaises(ValueError):
                    dense_region_reasons(o, sem, dense, directory)

    def test_zero_main_count_exports_without_semantic_tasks(self):
        for inactive in (False, True):
            with self.subTest(inactive=inactive):
                people = (
                    [person(1, range(12), role="duplicate_observation")]
                    if inactive
                    else []
                )
                (source, _) = self.source(people=people, name=f"source-{inactive}")
                backend = InjectedEvidence()
                (output, receipt) = self.execute(source, backend, f"out-{inactive}")
                (_, store) = self.complete(output, receipt, 0)
                self.assertEqual(store.observations["persons"], [])
                self.assertEqual(store.observations["regions"], {})
                self.assertEqual(len(backend.dense_calls), 1)
                self.assertEqual(backend.semantic_calls, [])
                self.assertEqual(read_json(output / "recover_TASKS.json")["targets"], {})


if __name__ == "__main__":
    unittest.main()
