import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from evaluation.regions import materialize
from evaluation.regions import RegionStore


class Regions(unittest.TestCase):

    def test_relocated_without_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "private_source"
            source.mkdir()
            mask = np.zeros((5, 7), bool)
            mask[1:4, 2:6] = True
            np.save(source / "mask.npy", mask)
            obs = dict(
                shot_boundary_seeds=[1],
                algorithm_version="base_refined",
                frame_count=2,
                person_count=1,
                video="/private/video",
                ledger_path="/private/ledger",
                persons=[dict(person_id=9, frames={"0": [2, 1, 6, 4]})],
            )
            materialize(
                obs,
                (5, 7),
                lambda p, f: (np.load(source / "mask.npy"), (0, 0, 7, 5)),
                base / "out",
            )
            shutil.rmtree(source)
            shutil.move(base / "out", base / "moved")
            store = RegionStore(base / "moved")
            np.testing.assert_array_equal(store.get(9, 0)[0], mask)
            self.assertNotIn("private", (base / "moved/observations.json").read_text())
            self.assertEqual(store.observations["shot_boundary_seeds"], [1])

    def test_bad_geometry_no_partial_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            obs = dict(
                algorithm_version="base_refined",
                frame_count=1,
                person_count=1,
                persons=[dict(person_id=0, frames={"0": [0, 0, 1, 1]})],
            )
            with self.assertRaises(ValueError):
                materialize(
                    obs,
                    (2, 2),
                    lambda p, f: (np.ones((2, 2), bool), (0, 0, 2, 2)),
                    dest,
                )
            self.assertFalse(dest.exists())

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                materialize({}, (2, 2), None, Path(tmp))


class FinalOwnership(unittest.TestCase):

    def fixture(self):
        mask = np.zeros((20, 20), bool)
        mask[:, :8] = True
        obs = dict(
            algorithm_version="final-regions",
            frame_count=1,
            person_count=1,
            persons=[
                dict(
                    person_id=4,
                    role="main",
                    frames={"0": [0, 0, 20, 20]},
                    box_contract="observed_detection",
                    native_region=False,
                )
            ],
        )
        return (obs, mask)

    def test_final_observed_box_rejects_face_outside_actual_mask(self):
        from evaluation.ops import region_assignments

        with tempfile.TemporaryDirectory() as tmp:
            (obs, mask) = self.fixture()
            output = Path(tmp) / "regions"
            materialize(obs, mask.shape, lambda p, f: (mask, (0, 0, 20, 20)), output)
            reader = RegionStore(output)
            (assignments, checks) = region_assignments(
                [dict(box=[12, 2, 16, 6])], [(4, [0, 0, 20, 20])], reader, 0
            )
            self.assertEqual(assignments, [])
            self.assertEqual(checks[0]["region_face_coverage"], 0.0)
            self.assertFalse(checks[0]["eligible"])
            self.assertEqual(
                reader.observations["persons"][0]["frames"], obs["persons"][0]["frames"]
            )
            self.assertFalse(reader.observations["persons"][0]["native_region"])
            np.testing.assert_array_equal(reader.get(4, 0)[0], mask)

    def test_final_mask_gate_keeps_half_coverage_boundary(self):
        from evaluation.ops import region_assignments

        with tempfile.TemporaryDirectory() as tmp:
            (obs, mask) = self.fixture()
            output = Path(tmp) / "regions"
            materialize(obs, mask.shape, lambda p, f: (mask, (0, 0, 20, 20)), output)
            reader = RegionStore(output)
            for box, accepted, coverage in [
                ([4, 2, 12, 6], True, 0.5),
                ([5, 2, 13, 6], False, 0.375),
            ]:
                (assignments, checks) = region_assignments(
                    [dict(box=box)], [(4, [0, 0, 20, 20])], reader, 0
                )
                self.assertEqual(bool(assignments), accepted)
                self.assertEqual(checks[0]["region_face_coverage"], coverage)

    def test_intermediate_legacy_keeps_bbox_assignment_with_or_without_mask(self):
        from evaluation.detection.regions import IntermediateRegions
        from evaluation.detection.regions import materialize as intermediate
        from evaluation.ops import region_assignments

        with tempfile.TemporaryDirectory() as tmp:
            for available in (False, True):
                (obs, mask) = self.fixture()
                output = Path(tmp) / str(available)
                intermediate(
                    obs,
                    mask.shape,
                    lambda p, f: (mask, (0, 0, 20, 20)) if available else None,
                    output,
                )
                reader = IntermediateRegions(output)
                self.assertFalse(reader.is_native(4))
                (assignments, checks) = region_assignments(
                    [dict(box=[12, 2, 16, 6])], [(4, [0, 0, 20, 20])], reader, 0
                )
                self.assertEqual(len(assignments), 1)
                self.assertEqual(checks, [])

    def test_final_legacy_flag_never_allows_missing_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            (obs, _) = self.fixture()
            output = Path(tmp) / "regions"
            with self.assertRaisesRegex(ValueError, "Missing actual region"):
                materialize(obs, (20, 20), lambda p, f: None, output)
            self.assertFalse(output.exists())


class ProvenUnavailableRegions(unittest.TestCase):

    def fixture(self):
        obs = dict(
            algorithm_version="base_refined",
            frame_count=2,
            person_count=1,
            video_sha256="a" * 64,
            video="/private/video",
            ledger_path="/private/ledger",
            persons=[
                dict(
                    person_id=4,
                    role="main",
                    frames={"0": [0, 0, 20, 20], "1": [0, 0, 20, 20]},
                    box_contract="observed_detection",
                    native_region=False,
                ),
                dict(
                    person_id=5,
                    role="secondary",
                    frames={"0": [0, 0, 20, 20], "1": [0, 0, 20, 20]},
                    box_contract="observed_detection",
                    native_region=False,
                ),
            ],
        )
        proofs = {
            "4/0": dict(
                reason="visible_region_null",
                person_id=4,
                frame=0,
                observation_id=37,
                box=[0, 0, 20, 20],
                source_ledger_sha256="b" * 64,
                source_video_sha256="a" * 64,
            )
        }
        return (obs, proofs)

    def load(self, pid, frame):
        if (pid, frame) == (4, 0):
            return None
        mask = np.zeros((20, 20), bool)
        if pid == 4:
            mask[:, :8] = True
        else:
            mask[:, 8:] = True
        return (mask, (0, 0, 20, 20))

    def test_proven_absence_preserves_entities_frames_count_and_relocates(self):
        (obs, proofs) = self.fixture()
        original = deepcopy(obs)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "source"
            source.mkdir()
            output = source / "regions"
            clean = materialize(
                obs, (20, 20), self.load, output, unavailable_regions=proofs
            )
            self.assertEqual(obs, original)
            self.assertEqual(clean["schema"], "final-regions-v2")
            self.assertEqual(clean["video_sha256"], obs["video_sha256"])
            self.assertEqual(clean["unavailable_regions"], proofs)
            self.assertEqual(clean["persons"], obs["persons"])
            self.assertEqual(clean["person_count"], 1)
            self.assertEqual(set(clean["regions"]), {"4/1", "5/0", "5/1"})
            self.assertEqual(len(list((output / "masks").iterdir())), 3)
            shutil.move(output, base / "moved")
            shutil.rmtree(source)
            store = RegionStore(base / "moved")
            self.assertNotIn("private", (base / "moved/observations.json").read_text())
            self.assertIsNone(store.get(4, 0))
            self.assertEqual(store.face_coverage(store.get(4, 0), [0, 0, 4, 4]), 0.0)
            self.assertTrue(store.is_native(4))
            np.testing.assert_array_equal(store.get(4, 1)[0], self.load(4, 1)[0])
            for key in [(4, 2), (99, 0)]:
                with self.assertRaises(KeyError):
                    store.get(*key)

    def test_absence_alone_creates_no_mask_file(self):
        (obs, proofs) = self.fixture()
        obs["persons"] = obs["persons"][:1]
        obs["persons"][0]["frames"].pop("1")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "regions"
            materialize(obs, (20, 20), self.load, output, unavailable_regions=proofs)
            self.assertEqual(list((output / "masks").iterdir()), [])
            self.assertIsNone(RegionStore(output).get(4, 0))

    def test_no_proof_and_empty_proof_map_remain_strict_v1(self):
        for proofs in (None, {}):
            with self.subTest(proofs=proofs), tempfile.TemporaryDirectory() as tmp:
                (obs, _) = self.fixture()
                output = Path(tmp) / "regions"
                with self.assertRaisesRegex(ValueError, "Missing actual region"):
                    materialize(
                        obs, (20, 20), self.load, output, unavailable_regions=proofs
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [])
                clean = materialize(
                    obs,
                    (20, 20),
                    lambda p, f: self.load(5, f),
                    output,
                    unavailable_regions=proofs,
                )
                self.assertEqual(clean["schema"], "final-regions-v1")
                self.assertNotIn("unavailable_regions", clean)
                self.assertNotIn("video_sha256", clean)

    def test_tampered_proofs_rejected_by_writer_and_reader(self):
        cases = [
            ("person_id", 5),
            ("person_id", True),
            ("frame", 1),
            ("frame", False),
            ("observation_id", -1),
            ("observation_id", True),
            ("observation_id", "37"),
            ("box", [0, 0, 19, 20]),
            ("box", [False, 0, 20, 20]),
            ("box", [0, 0, float("nan"), 20]),
            ("box", [0, 0, 20]),
            ("reason", "missing"),
            ("reason", None),
            ("extra", "field"),
            ("source_video_sha256", "c" * 64),
            ("source_video_sha256", "g" * 64),
            ("source_ledger_sha256", "g" * 64),
            ("source_ledger_sha256", "b" * 63),
            ("source_ledger_sha256", None),
        ]
        for field, value in cases:
            with self.subTest(
                field=field, value=value
            ), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"
                bad = deepcopy(proofs)
                if field == "reason" and value is None:
                    bad["4/0"].pop(field)
                else:
                    bad["4/0"][field] = value
                with self.assertRaises(ValueError):
                    materialize(
                        obs, (20, 20), self.load, output, unavailable_regions=bad
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [])
                clean = materialize(
                    obs, (20, 20), self.load, output, unavailable_regions=proofs
                )
                clean["unavailable_regions"] = bad
                (output / "observations.json").write_text(json.dumps(clean))
                with self.assertRaises(ValueError):
                    RegionStore(output)

    def test_video_hash_required_and_bound(self):
        for video in (None, "bad", "c" * 64, True):
            with self.subTest(video=video), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"
                bad = deepcopy(obs)
                if video is None:
                    bad.pop("video_sha256")
                else:
                    bad["video_sha256"] = video
                with self.assertRaises(ValueError):
                    materialize(
                        bad, (20, 20), self.load, output, unavailable_regions=proofs
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [])
                clean = materialize(
                    obs, (20, 20), self.load, output, unavailable_regions=proofs
                )
                clean["video_sha256"] = video
                (output / "observations.json").write_text(json.dumps(clean))
                with self.assertRaises(ValueError):
                    RegionStore(output)

    def test_orphan_overlap_missing_and_mask_tight_are_rejected(self):
        for problem in (
            "orphan",
            "overlap",
            "missing",
            "mask_tight",
            "empty",
            "v1",
            "dangling",
        ):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"
                clean = materialize(
                    obs, (20, 20), self.load, output, unavailable_regions=proofs
                )
                if problem == "orphan":
                    clean["unavailable_regions"]["9/0"] = deepcopy(proofs["4/0"])
                elif problem == "overlap":
                    clean["regions"]["4/0"] = clean["regions"]["4/1"]
                elif problem == "missing":
                    clean["regions"].pop("5/0")
                elif problem == "mask_tight":
                    clean["persons"][0]["box_contract"] = "mask_tight"
                elif problem == "empty":
                    clean["unavailable_regions"] = {}
                elif problem == "v1":
                    clean["schema"] = "final-regions-v1"
                else:
                    clean["regions"]["9/0"] = clean["regions"]["4/1"]
                (output / "observations.json").write_text(json.dumps(clean))
                with self.assertRaises(ValueError):
                    RegionStore(output)

    def test_invalid_observations_and_unused_proofs_leave_no_output(self):
        for problem in (
            "orphan",
            "mask_tight",
            "duplicate_person",
            "duplicate_frame",
            "out_of_range",
            "count",
        ):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"
                if problem == "orphan":
                    proofs["9/0"] = deepcopy(proofs["4/0"])
                elif problem == "mask_tight":
                    obs["persons"][0]["box_contract"] = "mask_tight"
                elif problem == "duplicate_person":
                    obs["persons"].append(deepcopy(obs["persons"][0]))
                elif problem == "duplicate_frame":
                    obs["persons"][0]["frames"][0] = [0, 0, 20, 20]
                elif problem == "out_of_range":
                    obs["persons"][0]["frames"]["2"] = [0, 0, 20, 20]
                else:
                    obs["person_count"] = 2
                with self.assertRaises(ValueError):
                    materialize(
                        obs, (20, 20), self.load, output, unavailable_regions=proofs
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_proof_with_actual_mask_and_undeclared_missing_mask_fail(self):
        for loader in (lambda p, f: self.load(5, f), lambda p, f: None):
            with self.subTest(loader=loader), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                with self.assertRaises(ValueError):
                    materialize(
                        obs,
                        (20, 20),
                        loader,
                        Path(tmp) / "regions",
                        unavailable_regions=proofs,
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_missing_or_corrupt_actual_file_never_becomes_absence(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"
                clean = materialize(
                    obs, (20, 20), self.load, output, unavailable_regions=proofs
                )
                store = RegionStore(output)
                mask = output / clean["regions"]["4/1"]
                if corrupt:
                    mask.write_bytes(b"not an npz")
                else:
                    mask.unlink()
                for read in (lambda: store.get(4, 1), lambda: RegionStore(output)):
                    with self.assertRaises((ValueError, OSError)):
                        read()

    def test_duplicate_json_keys_fail(self):
        (obs, proofs) = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "regions"
            materialize(obs, (20, 20), self.load, output, unavailable_regions=proofs)
            metadata = output / "observations.json"
            metadata.write_text(
                metadata.read_text().replace(
                    '"observation_id": 37', '"observation_id": 36, "observation_id": 37'
                )
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                RegionStore(output)

    def test_existing_destination_is_preserved(self):
        (obs, proofs) = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "regions"
            output.mkdir()
            sentinel = output / "keep"
            sentinel.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                materialize(
                    obs, (20, 20), self.load, output, unavailable_regions=proofs
                )
            self.assertEqual(sentinel.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [output])

    def test_loader_publish_and_late_destination_failures_clean_stage(self):
        for problem in ("loader", "publish", "late_destination"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                (obs, proofs) = self.fixture()
                output = Path(tmp) / "regions"

                def loader(pid, frame):
                    if (pid, frame) == (5, 1):
                        if problem == "loader":
                            raise RuntimeError("Loader failed after writing masks")
                        if problem == "late_destination":
                            output.mkdir()
                            (output / "keep").write_bytes(b"original")
                    return self.load(pid, frame)

                if problem == "publish":
                    with patch(
                        "evaluation.regions.os.rename",
                        side_effect=OSError("Publish failed"),
                    ):
                        with self.assertRaises(OSError):
                            materialize(
                                obs,
                                (20, 20),
                                loader,
                                output,
                                unavailable_regions=proofs,
                            )
                else:
                    with self.assertRaises(
                        RuntimeError if problem == "loader" else FileExistsError
                    ):
                        materialize(
                            obs, (20, 20), loader, output, unavailable_regions=proofs
                        )
                if problem == "late_destination":
                    self.assertEqual((output / "keep").read_bytes(), b"original")
                    self.assertEqual(list(Path(tmp).iterdir()), [output])
                else:
                    self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_zero_people_still_writes_v1(self):
        (obs, proofs) = self.fixture()
        obs.update(persons=[], person_count=0)
        with tempfile.TemporaryDirectory() as tmp:
            for i, empty in enumerate((None, {})):
                output = Path(tmp) / str(i)
                clean = materialize(
                    obs,
                    (20, 20),
                    lambda p, f: self.fail("Unexpected loader call"),
                    output,
                    unavailable_regions=empty,
                )
                self.assertEqual(clean["schema"], "final-regions-v1")
                store = RegionStore(output)
                self.assertEqual(store.observations["person_count"], 0)
                self.assertEqual(store.observations["persons"], [])
                self.assertEqual(store.observations["regions"], {})
                self.assertEqual(list((output / "masks").iterdir()), [])
            with self.assertRaisesRegex(ValueError, "Unused"):
                materialize(
                    obs,
                    (20, 20),
                    self.load,
                    Path(tmp) / "bad",
                    unavailable_regions=proofs,
                )
            self.assertFalse((Path(tmp) / "bad").exists())


class ProvenUnavailableOwnership(unittest.TestCase):
    fixture = ProvenUnavailableRegions.fixture
    load = ProvenUnavailableRegions.load

    def test_null_region_disqualifies_face_without_dropping_person(self):
        from evaluation.ops import region_assignments

        (obs, proofs) = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "regions"
            materialize(obs, (20, 20), self.load, output, unavailable_regions=proofs)
            store = RegionStore(output)
            (assignments, checks) = region_assignments(
                [dict(box=[2, 2, 6, 6])],
                [(4, [0, 0, 20, 20]), (5, [0, 0, 20, 20])],
                store,
                0,
            )
            self.assertEqual(assignments, [])
            self.assertEqual(checks[0]["region_face_coverage"], 0.0)
            self.assertFalse(checks[0]["eligible"])
            self.assertEqual(store.observations["person_count"], 1)
            self.assertEqual(store.observations["persons"], obs["persons"])

    def test_available_frame_uses_own_person_mask_not_neighbours(self):
        from evaluation.ops import region_assignments

        (obs, proofs) = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "regions"
            materialize(obs, (20, 20), self.load, output, unavailable_regions=proofs)
            store = RegionStore(output)
            for box, owner in [([2, 2, 6, 6], 0), ([12, 2, 16, 6], 1)]:
                (assignments, checks) = region_assignments(
                    [dict(box=box)],
                    [(4, [0, 0, 20, 20]), (5, [0, 0, 20, 20])],
                    store,
                    1,
                )
                self.assertEqual(assignments, [(owner, 0, 1.0)])
                self.assertEqual(checks[owner]["region_face_coverage"], 1.0)
                self.assertTrue(checks[owner]["eligible"])
                self.assertEqual(checks[1 - owner]["region_face_coverage"], 0.0)
                self.assertFalse(checks[1 - owner]["eligible"])
