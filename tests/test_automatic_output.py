import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from evaluation.entities.regions import export_final
from evaluation.entities.regions import missing_regions
from evaluation.entities.regions import validate_source
from evaluation.regions import RegionStore

ROOT = Path(__file__).resolve().parent


class AutomaticOutput(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="automatic-output-", dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "video.mp4").write_bytes(
            b"synthetic video bytes for source hashing"
        )
        self.mask = np.zeros((5, 9), dtype=bool)
        self.mask[1:4, 2:7] = True
        self.mask[2, 4] = False
        self.save_bundle(self.source / "candidate.npz", self.mask[None])
        self.save_bundle(self.source / "extra.npz", self.mask[None])
        self.observations_path = self.source / "observations.json"
        self.o = dict(
            algorithm_version="base_refined",
            video="video.mp4",
            frame_count=4,
            video_sha256=hashlib.sha256(
                (self.source / "video.mp4").read_bytes()
            ).hexdigest(),
            person_count=1,
            persons=[dict(person_id=7, frames={"0": [0, 0, 9, 5], "2": [0, 0, 9, 5]})],
            candidate_region_bundle="candidate.npz",
            candidate_region_index={
                "7/0": dict(row=0, box=[2, 1, 7, 4]),
                "7/2": dict(row=0, box=[2, 1, 7, 4], extra_bundle="extra.npz"),
            },
            ledger_path="/must/not/read/private-ledger.json",
        )
        self.observations_path.write_text(json.dumps(self.o))
        self.destination = self.root / "output"

    def save_bundle(self, path, masks):
        np.savez_compressed(path, packed=np.packbits(masks, axis=-1), shape=masks.shape)

    def validate(self, o=None, video=None):
        return validate_source(
            self.o if o is None else o, self.observations_path, video
        )

    def test_normalization_is_deep_copy_and_paths_use_original_json(self):
        self.o["persons"][0]["frames"] = {0: [0, 0, 9, 5], "02": [0, 0, 9, 5]}
        self.o["candidate_region_index"]["07/02"] = self.o[
            "candidate_region_index"
        ].pop("7/2")
        original = copy.deepcopy(self.o)
        o = self.validate()
        self.assertEqual(self.o, original)
        self.assertEqual(o["video"], str(self.source / "video.mp4"))
        self.assertEqual(
            o["candidate_region_bundle"], str(self.source / "candidate.npz")
        )
        self.assertEqual(
            o["candidate_region_index"]["7/2"]["extra_bundle"],
            str(self.source / "extra.npz"),
        )
        self.assertEqual(set(o["persons"][0]["frames"]), {"0", "2"})
        self.assertEqual(o["persons"][0]["box_contract"], "observed_detection")
        self.assertIs(o["persons"][0]["native_region"], False)
        o["persons"][0]["frames"]["0"][0] = 1
        o["candidate_region_index"]["7/0"]["box"][0] = 1
        self.assertEqual(self.o, original)

    def test_only_complete_base_2_base_is_accepted(self):
        for version in ("base", "base_variant", "final-regions", None):
            with self.subTest(version=version):
                o = copy.deepcopy(self.o)
                o["algorithm_version"] = version
                with self.assertRaises(ValueError):
                    self.validate(o)

    def test_integer_unique_ids_and_main_count(self):
        for pid in ("7", True, 7.0, None):
            with self.subTest(pid=pid):
                o = copy.deepcopy(self.o)
                o["persons"][0]["person_id"] = pid
                with self.assertRaises(ValueError):
                    self.validate(o)
        o = copy.deepcopy(self.o)
        o["persons"].append(copy.deepcopy(o["persons"][0]))
        o["person_count"] = 2
        with self.assertRaisesRegex(ValueError, "Duplicate person ID"):
            self.validate(o)
        for count in (0, 2, -1, True, 1.0):
            with self.subTest(count=count):
                o = copy.deepcopy(self.o)
                o["person_count"] = count
                with self.assertRaises(ValueError):
                    self.validate(o)

    def test_invalid_frames_and_bboxes_fail(self):
        for frames in (
            {},
            {"-1": [0, 0, 1, 1]},
            {"4": [0, 0, 1, 1]},
            {"0.5": [0, 0, 1, 1]},
            {True: [0, 0, 1, 1]},
            {0: [0, 0, 1, 1], "00": [0, 0, 1, 1]},
        ):
            with self.subTest(frames=frames):
                o = copy.deepcopy(self.o)
                o["persons"][0]["frames"] = frames
                with self.assertRaises(ValueError):
                    self.validate(o)
        for box in (
            [0, 0, 0, 1],
            [-1, 0, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 10, 5],
            [0, 0, 9, 6],
            [0, 0, float("nan"), 1],
            [0, 0, float("inf"), 1],
            [0, 0, 1],
            [False, 0, 1, 1],
            ["0", 0, 1, 1],
        ):
            with self.subTest(box=box):
                o = copy.deepcopy(self.o)
                o["persons"][0]["frames"]["0"] = box
                with self.assertRaises(ValueError):
                    self.validate(o)
        for frame_count in (0, -1, True, 4.0):
            with self.subTest(frame_count=frame_count):
                o = copy.deepcopy(self.o)
                o["frame_count"] = frame_count
                with self.assertRaises(ValueError):
                    self.validate(o)

    def test_archive_validated_separately_and_can_share_active_id(self):
        self.o["before_mixed_region_archive"] = [copy.deepcopy(self.o["persons"][0])]
        self.validate()
        for changes in (
            dict(person_id="7"),
            dict(frames={}),
            dict(frames={"4": [0, 0, 1, 1]}),
            dict(frames={"0": [-1, 0, 1, 1]}),
        ):
            with self.subTest(changes=changes):
                o = copy.deepcopy(self.o)
                o["before_mixed_region_archive"][0].update(changes)
                with self.assertRaises(ValueError):
                    self.validate(o)
        self.o["before_mixed_region_archive"].append(
            copy.deepcopy(self.o["persons"][0])
        )
        with self.assertRaisesRegex(ValueError, "Duplicate person ID"):
            self.validate()

    def test_hash_mismatch_and_invalid_source_file_fail(self):
        for sha in ("0" * 64, "not-a-digest", None):
            with self.subTest(sha=sha):
                o = copy.deepcopy(self.o)
                o["video_sha256"] = sha
                with self.assertRaises(ValueError):
                    self.validate(o)
        for video in ("missing.mp4", ".", ""):
            with self.subTest(video=video):
                o = copy.deepcopy(self.o)
                o["video"] = video
                with self.assertRaises(ValueError):
                    self.validate(o)

    def test_video_override_must_have_identical_content_even_without_hash(self):
        self.o.pop("video_sha256")
        other = self.source / "other.mp4"
        other.write_bytes(b"not the source video")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.validate(video="other.mp4")
        shutil.copyfile(self.source / "video.mp4", other)
        self.assertEqual(self.validate(video="other.mp4")["video"], str(other))

    def test_relocated_video_requires_verified_hash(self):
        alternate = self.source / "alternate.mp4"
        shutil.copyfile(self.source / "video.mp4", alternate)
        (self.source / "video.mp4").unlink()
        self.assertEqual(self.validate(video="alternate.mp4")["video"], str(alternate))
        self.o.pop("video_sha256")
        with self.assertRaisesRegex(ValueError, "requires source file or video_sha256"):
            self.validate(video="alternate.mp4")

    def test_missing_regions_only_main_observed_frames(self):
        self.o["persons"][0]["frames"] = {
            "3": [0, 0, 9, 5],
            "0": [0, 0, 9, 5],
            "1": [0, 0, 9, 5],
        }
        self.o["persons"].append(
            dict(person_id=8, role="duplicate_observation", frames={"2": [0, 0, 9, 5]})
        )
        self.o["before_mixed_region_archive"] = [
            dict(person_id=9, frames={"0": [0, 0, 9, 5]})
        ]
        o = self.validate()
        self.assertEqual(missing_regions(o), {"7": [1, 3]})
        with self.assertRaisesRegex(ValueError, "region recovery"):
            export_final(o, self.destination)
        self.assertFalse(self.destination.exists())

    def test_absent_index_is_recoverable_without_synthesizing_bundle(self):
        self.o.pop("candidate_region_index")
        self.o.pop("candidate_region_bundle")
        o = self.validate()
        self.assertEqual(missing_regions(o), {"7": [0, 2]})
        self.assertNotIn("candidate_region_bundle", o)
        self.assertEqual(o["candidate_region_index"], {})

    def test_existing_invalid_index_is_not_missing(self):
        for entry in (
            None,
            {},
            dict(row=-1),
            dict(row=1),
            dict(row=True),
            dict(row=0.5),
            dict(row="0"),
            dict(row=0, extra_bundle="missing.npz"),
            dict(row=0, extra_bundle=None),
            dict(row=0, box=[0, 0, 1, 1]),
        ):
            with self.subTest(entry=entry):
                o = copy.deepcopy(self.o)
                o["candidate_region_index"]["7/0"] = entry
                with self.assertRaises(ValueError):
                    self.validate(o)
        o = copy.deepcopy(self.o)
        o.pop("candidate_region_bundle")
        with self.assertRaisesRegex(ValueError, "no candidate bundle"):
            self.validate(o)
        self.o["candidate_region_index"] = None
        with self.assertRaises(ValueError):
            self.validate()

    def test_all_index_entries_checked_including_unobserved_or_nonmain(self):
        o = self.validate()
        for key, entry in (
            ("8/1", dict(row=-1)),
            ("7/3", dict(row=5)),
            ("bad", dict(row=0)),
            ("7/4", dict(row=0)),
            ("7/-1", dict(row=0)),
            ("7/0.5", dict(row=0)),
            ("7/00", dict(row=0)),
        ):
            with self.subTest(key=key):
                invalid = copy.deepcopy(o)
                invalid["candidate_region_index"][key] = entry
                with self.assertRaises(ValueError):
                    export_final(invalid, self.destination)
                self.assertFalse(self.destination.exists())

    def test_corrupt_and_nonexistent_bundle_are_not_missing_index(self):
        (self.source / "extra.npz").write_bytes(b"corrupt npz")
        with self.assertRaisesRegex(ValueError, "Cannot read candidate bundle"):
            self.validate()
        (self.source / "extra.npz").unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read candidate bundle"):
            self.validate()
        self.o["candidate_region_index"] = {}
        (self.source / "candidate.npz").unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read candidate bundle"):
            self.validate()

    def test_legacy_empty_bundle_allows_missing_evidence_to_be_recovered(self):
        self.o["candidate_region_index"] = {}
        np.savez_compressed(
            self.source / "candidate.npz",
            packed=np.array([], dtype=np.uint8),
            shape=[5, 9],
        )
        o = self.validate()
        self.assertEqual(missing_regions(o), {"7": [0, 2]})
        with self.assertRaisesRegex(ValueError, "Missing main actual regions"):
            export_final(o, self.destination)
        self.assertFalse(self.destination.exists())

    def test_legacy_empty_default_does_not_reject_complete_extra_bundle(self):
        for entry in self.o["candidate_region_index"].values():
            entry["extra_bundle"] = "extra.npz"
        np.savez_compressed(
            self.source / "candidate.npz",
            packed=np.array([], dtype=np.uint8),
            shape=[5, 9],
        )
        o = self.validate()
        self.assertEqual(missing_regions(o), {})
        export_final(o, self.destination)
        store = RegionStore(self.destination)
        for frame in (0, 2):
            np.testing.assert_array_equal(store.get(7, frame)[0], self.mask)

    def test_empty_candidate_bundle_with_zero_people_exports_honest_empty_store(self):
        self.o["persons"] = []
        self.o["person_count"] = 0
        self.o["candidate_region_index"] = {}
        np.savez_compressed(
            self.source / "candidate.npz",
            packed=np.array([], dtype=np.uint8),
            shape=[5, 9],
        )
        o = self.validate()
        result = export_final(o, self.destination)
        self.assertEqual(result["persons"], 0)
        self.assertEqual(result["regions"], 0)
        self.assertEqual(RegionStore(self.destination).observations["regions"], {})

    def test_empty_encoding_does_not_make_nonexistent_rows_valid(self):
        np.savez_compressed(
            self.source / "candidate.npz",
            packed=np.array([], dtype=np.uint8),
            shape=[5, 9],
        )
        with self.assertRaisesRegex(ValueError, "Candidate row out of range"):
            self.validate()

    def test_empty_encoding_does_not_hide_nonempty_header_or_wrong_dtype(self):
        self.o["candidate_region_index"] = {}
        for shape, packed in [
            ([1, 5, 9], np.array([], dtype=np.uint8)),
            ([5, 9], np.array([], dtype=np.int64)),
            ([0, 5, 9], np.zeros((0, 1), dtype=np.uint8)),
        ]:
            with self.subTest(
                shape=shape, dtype=packed.dtype, packed_shape=packed.shape
            ):
                np.savez_compressed(
                    self.source / "candidate.npz", packed=packed, shape=shape
                )
                with self.assertRaisesRegex(ValueError, "shape/dtype mismatch"):
                    self.validate()

    def test_bundle_shape_dtype_and_empty_masks_fail(self):
        good_packed = np.packbits(self.mask[None], axis=-1)
        cases = [
            dict(shape=[1, 5, 9], packed=good_packed[:, :, :1]),
            dict(shape=[2, 5, 9], packed=good_packed),
            dict(shape=[1, 5, 9], packed=good_packed.astype(np.int32)),
            dict(shape=[1.0, 5, 9], packed=good_packed),
            dict(shape=[1, 5], packed=good_packed),
            dict(shape=[1, 0, 9], packed=good_packed),
            dict(shape=[1, 5, 9], packed=np.zeros_like(good_packed)),
            dict(shape=[1, 5, 9], packed=np.array([object()], dtype=object)),
            dict(shape=[1, 5, 9]),
        ]
        for contents in cases:
            with self.subTest(shape=contents["shape"]):
                np.savez_compressed(self.source / "extra.npz", **contents)
                with self.assertRaises(ValueError):
                    self.validate()
        self.save_bundle(self.source / "extra.npz", np.ones((1, 6, 9), dtype=bool))
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            self.validate()

    def test_production_bundle_with_two_dimension_shape(self):
        packed = np.packbits(self.mask[None], axis=-1)
        for name in ("candidate.npz", "extra.npz"):
            np.savez_compressed(
                self.source / name, packed=packed, shape=self.mask.shape
            )
        o = self.validate()
        export_final(o, self.destination)
        np.testing.assert_array_equal(
            RegionStore(self.destination).get(7, 0)[0], self.mask
        )

    def test_export_revalidates_bundle_after_source_validation(self):
        o = self.validate()
        (self.source / "extra.npz").write_bytes(b"corrupt after validation")
        with self.assertRaises(ValueError):
            export_final(o, self.destination)
        self.assertFalse(self.destination.exists())

    def test_export_is_independent_relocatable_and_preserves_actual_mask(self):
        self.o["persons"].append(
            dict(person_id=8, role="background", frames={"1": [0, 0, 9, 5]})
        )
        self.o["shot_boundary_seeds"] = [2]
        o = self.validate()
        o["algorithm_version"] = "final-regions"
        original = copy.deepcopy(o)
        receipt = export_final(o, self.destination)
        self.assertEqual(o, original)
        self.assertEqual(
            receipt,
            dict(persons=1, regions=2, shape=[5, 9], path=str(self.destination)),
        )
        self.assertTrue((self.destination / "observations.json").is_file())
        self.assertFalse((self.destination / "final").exists())
        clean = json.loads((self.destination / "observations.json").read_text())
        self.assertEqual(clean["schema"], "final-regions-v1")
        self.assertEqual(clean["algorithm_version"], "final-regions")
        self.assertEqual(clean["shot_boundary_seeds"], [2])
        self.assertEqual(len(clean["persons"]), 1)
        self.assertEqual(clean["persons"][0]["frames"], self.o["persons"][0]["frames"])
        for field in (
            "video",
            "ledger_path",
            "candidate_region_bundle",
            "candidate_region_index",
            "before_mixed_region_archive",
        ):
            self.assertNotIn(field, clean)
        self.assertNotIn(str(self.source), json.dumps(clean))
        self.assertEqual(len(set(clean["regions"].values())), 2)
        for ref in clean["regions"].values():
            self.assertFalse((self.destination / ref).is_symlink())
        relocated = self.root / "relocated"
        shutil.move(self.destination, relocated)
        shutil.rmtree(self.source)
        store = RegionStore(relocated)
        self.assertTrue(store.is_native(7))
        for frame in (0, 2):
            (actual, crop) = store.get(7, frame)
            np.testing.assert_array_equal(actual, self.mask)
            self.assertEqual(crop, (0, 0, 9, 5))

    def test_export_with_only_extra_bundles_needs_no_primary_bundle(self):
        self.o.pop("candidate_region_bundle")
        self.o["candidate_region_index"]["7/0"]["extra_bundle"] = "extra.npz"
        (self.source / "candidate.npz").unlink()
        o = self.validate()
        export_final(o, self.destination)
        np.testing.assert_array_equal(
            RegionStore(self.destination).get(7, 0)[0], self.mask
        )
        self.assertFalse((self.source / "candidate.npz").exists())

    def test_new_final_regions_force_tight_boxes_and_fail_without_output(self):
        o = self.validate()
        for policy in (None, "observed_detection", "mask_tight"):
            with self.subTest(policy=policy):
                modified = copy.deepcopy(o)
                person = modified["persons"][0]
                person["region_kind"] = "final_sam31_independent_head"
                if policy is None:
                    person.pop("box_contract")
                else:
                    person["box_contract"] = policy
                with self.assertRaisesRegex(ValueError, "mask_tight"):
                    export_final(modified, self.destination)
                self.assertFalse(self.destination.exists())
        o["persons"][0].update(
            region_kind="final_sam31_independent_head",
            frames={"0": [2, 1, 7, 4], "2": [2, 1, 7, 4]},
        )
        export_final(o, self.destination)
        store = RegionStore(self.destination)
        self.assertEqual(store.observations["persons"][0]["box_contract"], "mask_tight")
        self.assertTrue(store.is_native(7))

    def test_explicit_mask_tight_is_never_downgraded(self):
        self.o["persons"][0]["box_contract"] = "mask_tight"
        with self.assertRaisesRegex(ValueError, "mask_tight"):
            self.validate()
        self.o["persons"][0]["frames"] = {"0": [2, 1, 7, 4], "2": [2, 1, 7, 4]}
        o = self.validate()
        export_final(o, self.destination)
        self.assertEqual(
            RegionStore(self.destination).observations["persons"][0]["box_contract"],
            "mask_tight",
        )
        o["persons"][0]["frames"]["0"] = [0, 0, 9, 5]
        with self.assertRaisesRegex(ValueError, "mask_tight"):
            export_final(o, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def test_existing_outputs_and_dangling_symlinks_are_not_overwritten(self):
        o = self.validate()
        export_final(o, self.destination)
        previous = (self.destination / "observations.json").read_bytes()
        with self.assertRaises(FileExistsError):
            export_final({}, self.destination)
        self.assertEqual(
            (self.destination / "observations.json").read_bytes(), previous
        )
        empty = self.root / "empty"
        empty.mkdir()
        file = self.root / "existing-file"
        file.write_bytes(b"keep")
        symlink = self.root / "dangling"
        symlink.symlink_to(self.root / "missing-target")
        for path in (empty, file, symlink):
            with self.subTest(path=path), self.assertRaises(FileExistsError):
                export_final(o, path)
        self.assertEqual(file.read_bytes(), b"keep")
        self.assertTrue(symlink.is_symlink())

    def test_boundary_evidence_uses_only_accepted_entries_without_ledger_reads(self):
        self.o["shot_boundary_evidence"] = [
            dict(accepted=True, transnet_peak=0, boundary=1),
            dict(accepted=True, transnet_peak=None, boundary=2),
            dict(accepted=True, boundary=2),
            dict(accepted=False, transnet_peak=3),
            dict(boundary=3),
        ]
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            self.assertNotEqual(str(path), self.o["ledger_path"])
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            export_final(self.validate(), self.destination)
        self.assertEqual(
            RegionStore(self.destination).observations["shot_boundary_seeds"], [0, 2]
        )
        self.o["shot_boundary_seeds"] = [3, 1]
        export_final(self.validate(), self.root / "explicit-seeds")
        self.assertEqual(
            RegionStore(self.root / "explicit-seeds").observations[
                "shot_boundary_seeds"
            ],
            [3, 1],
        )

    def test_invalid_boundary_seeds_fail_without_publishing(self):
        for update in (
            dict(shot_boundary_seeds=[4]),
            dict(shot_boundary_seeds=[True]),
            dict(shot_boundary_evidence=[dict(accepted=True)]),
            dict(shot_boundary_evidence=[dict(accepted=True, boundary=-1)]),
        ):
            with self.subTest(update=update):
                o = self.validate()
                o.update(update)
                with self.assertRaises(ValueError):
                    export_final(o, self.destination)
                self.assertFalse(self.destination.exists())

    def test_empty_people_export_uses_empty_candidate_bundle_shape(self):
        self.o.update(persons=[], person_count=0, candidate_region_index={})
        self.save_bundle(self.source / "candidate.npz", np.empty((0, 5, 9), dtype=bool))
        o = self.validate()
        self.assertEqual(missing_regions(o), {})
        receipt = export_final(o, self.destination)
        self.assertEqual(
            receipt,
            dict(persons=0, regions=0, shape=[5, 9], path=str(self.destination)),
        )
        shutil.rmtree(self.source)
        store = RegionStore(self.destination)
        self.assertEqual(store.observations["persons"], [])
        self.assertEqual(store.observations["regions"], {})
        self.assertEqual(store.observations["shape"], [5, 9])
        self.assertEqual(list((self.destination / "masks").iterdir()), [])

    def test_empty_export_requires_real_candidate_shape_not_metadata_only(self):
        self.o.update(
            persons=[], person_count=0, candidate_region_index={}, shape=[5, 9]
        )
        self.o.pop("candidate_region_bundle")
        o = self.validate()
        with self.assertRaisesRegex(ValueError, "No candidate bundle shape"):
            export_final(o, self.destination)
        self.assertFalse(self.destination.exists())

    def test_declared_shape_must_match_candidates(self):
        self.o["shape"] = [6, 9]
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            self.validate()
        for shape in (np.array(5), [0, 9], [5, 9.0], [True, 9]):
            with self.subTest(shape=shape):
                self.o["shape"] = shape
                with self.assertRaises(ValueError):
                    self.validate()


if __name__ == "__main__":
    unittest.main()
