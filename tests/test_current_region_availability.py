import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from evaluation.entities.regions import _Candidates
from evaluation.entities.regions import export_final
from evaluation.entities.regions import missing_regions
from evaluation.entities.regions import validate_source
from evaluation.regions import resolve_current_regions
from evaluation.regions import RegionStore


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CurrentRegionAvailability(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"local synthetic video identity; no decoder")
        self.mask = np.zeros((5, 9), dtype=bool)
        self.mask[1:4, 2:7] = True
        self.mask[2, 4] = False
        self.box = [0, 0, 9, 5]
        self.tight = [2, 1, 7, 4]
        association = self.root / "evidence" / "mask_body_association"
        association.mkdir(parents=True)
        self.mask_file = association / "crop.npz"
        np.savez_compressed(
            self.mask_file, m0=np.packbits(self.mask[1:4, 2:7], axis=-1)
        )
        self.bundle = self.root / "candidate.npz"
        np.savez_compressed(
            self.bundle, packed=np.packbits(self.mask[None], axis=-1), shape=[1, 5, 9]
        )
        self.ledger_path = self.root / "ledger.json"
        self.ledger = dict(
            height=5,
            width=9,
            frame_count=4,
            video="video.mp4",
            video_sha256=sha(self.video),
            observations=[
                dict(
                    id=10,
                    frame=1,
                    box=self.box,
                    visible_region=dict(
                        mask_file=str(self.mask_file),
                        mask_index=0,
                        crop_box=self.tight,
                        mask_shape=[3, 5],
                        mask_sha256=sha(self.mask_file),
                    ),
                ),
                dict(id="S:2:0", frame=2, box=self.box, visible_region=None),
            ],
        )
        self.o = dict(
            algorithm_version="base_refined",
            frame_count=4,
            person_count=1,
            video="video.mp4",
            video_sha256=sha(self.video),
            ledger_path="ledger.json",
            candidate_region_bundle="candidate.npz",
            candidate_region_index={"7/0": dict(row=0, box=self.tight)},
            persons=[
                dict(
                    person_id=7,
                    frames={str(f): self.box for f in range(4)},
                    observation_ids={"1": 10, "2": "S:2:0"},
                )
            ],
        )
        self.source = self.root / "observations.json"
        self.output = self.root / "availability"

    def validated(self):
        self.ledger_path.write_text(json.dumps(self.ledger))
        self.o["ledger_sha256"] = sha(self.ledger_path)
        self.source.write_text(json.dumps(self.o))
        return validate_source(self.o, self.source)

    def test_partial_resolution_preserves_indices_frames_count_and_source(self):
        original = self.validated()
        before = copy.deepcopy(original)
        files = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        (o, proofs, receipt) = resolve_current_regions(original, self.output)
        self.assertEqual(original, before)
        self.assertEqual(o["persons"], original["persons"])
        self.assertEqual(o["person_count"], original["person_count"])
        self.assertEqual(
            o["candidate_region_index"]["7/0"],
            original["candidate_region_index"]["7/0"],
        )
        self.assertEqual(set(o["candidate_region_index"]), {"7/0", "7/1"})
        self.assertEqual(missing_regions(o), {"7": [2, 3]})
        self.assertEqual(
            proofs,
            {
                "7/2": dict(
                    reason="visible_region_null",
                    person_id=7,
                    frame=2,
                    observation_id="S:2:0",
                    box=self.box,
                    source_ledger_sha256=sha(self.ledger_path),
                    source_video_sha256=sha(self.video),
                )
            },
        )
        self.assertEqual(
            receipt["counts"],
            dict(indexed=1, ledger=1, proven_unavailable=1, unresolved=1),
        )
        self.assertEqual(
            (receipt["recovered_mask_count"], receipt["proven_absent_count"]), (1, 1)
        )
        provenance = json.loads(Path(receipt["provenance"]).read_text())
        self.assertEqual(
            provenance["source_hashes_before"], provenance["source_hashes_after"]
        )
        self.assertEqual(
            provenance["source_hashes_before"][str(self.mask_file)], sha(self.mask_file)
        )
        self.assertEqual(
            {key: value["category"] for (key, value) in provenance["frames"].items()},
            {
                "7/0": "indexed",
                "7/1": "ledger",
                "7/2": "proven_unavailable",
                "7/3": "unresolved",
            },
        )
        entry = o["candidate_region_index"]["7/1"]
        self.assertEqual(entry["row"], 0)
        self.assertEqual(entry["extra_bundle"], str(self.output / "regions.npz"))
        self.assertEqual(entry["provenance"]["mask_path"], str(self.mask_file))
        with np.load(entry["extra_bundle"], allow_pickle=False) as bundle:
            self.assertEqual(bundle["packed"].shape, (1, 5, 2))
        for frame in (0, 1):
            np.testing.assert_array_equal(
                _Candidates(copy.deepcopy(o)).get(f"7/{frame}")[0], self.mask
            )
        for path, content in files.items():
            self.assertEqual(path.read_bytes(), content)
        with self.assertRaisesRegex(ValueError, "Missing main actual regions"):
            export_final(o, self.root / "unknown", unavailable_regions=proofs)
        del o["persons"][0]["frames"]["3"]
        export_final(o, self.root / "final", unavailable_regions=proofs)
        store = RegionStore(self.root / "final")
        self.assertEqual(store.observations["schema"], "final-regions-v2")
        self.assertIsNone(store.get(7, 2))
        np.testing.assert_array_equal(store.get(7, 1)[0], self.mask)

    def test_current_automatic_revisions_preserve_the_algorithm(self):
        for version in ("final", "final_regions_restored", "final_regions_canonical"):
            with self.subTest(version=version):
                o = self.validated()
                o["algorithm_version"] = version
                (resolved, proofs, _) = resolve_current_regions(o, self.root / version)
                self.assertEqual(resolved["algorithm_version"], version)
                self.assertEqual(set(proofs), {"7/2"})

    def test_all_absent_without_candidate_bundle_exports_verified_dimensions(self):
        self.o.pop("candidate_region_bundle")
        self.o["candidate_region_index"] = {}
        self.o["persons"][0]["frames"] = {"2": self.box}
        (o, proofs, receipt) = resolve_current_regions(self.validated(), self.output)
        self.assertEqual(receipt["recovered_mask_count"], 0)
        self.assertFalse((self.output / "regions.npz").exists())
        self.assertEqual(missing_regions(o), {"7": [2]})
        export_final(o, self.root / "final", unavailable_regions=proofs)
        self.assertIsNone(RegionStore(self.root / "final").get(7, 2))

    def test_unmatched_ids_frames_and_boxes_remain_unresolved(self):
        original_ledger = copy.deepcopy(self.ledger)
        for fault in ("missing_id", "unknown_id", "frame", "box"):
            with self.subTest(fault=fault):
                self.ledger = copy.deepcopy(original_ledger)
                self.o["persons"][0]["observation_ids"] = {"1": 10, "2": "S:2:0"}
                if fault == "missing_id":
                    self.o["persons"][0]["observation_ids"].pop("2")
                elif fault == "unknown_id":
                    self.o["persons"][0]["observation_ids"]["2"] = 99
                elif fault == "frame":
                    self.ledger["observations"][1]["frame"] = 3
                else:
                    self.ledger["observations"][1]["box"] = self.tight
                (o, proofs, receipt) = resolve_current_regions(
                    self.validated(), self.root / fault
                )
                self.assertEqual(proofs, {})
                self.assertEqual(missing_regions(o), {"7": [2, 3]})
                self.assertEqual(receipt["counts"]["unresolved"], 2)

    def test_new_geometry_never_uses_old_mask_or_null(self):
        self.o["candidate_region_index"] = {}
        self.o["persons"][0]["frames"] = {"1": self.box, "2": self.box}
        for update in (
            dict(box_contract="mask_tight"),
            dict(region_kind="final_native"),
            dict(region_kind="component_npz"),
            dict(region_kind="reciprocal_npz"),
        ):
            with self.subTest(update=update):
                o = self.validated()
                o["persons"][0].update(update)
                (resolved, proofs, receipt) = resolve_current_regions(
                    o, self.root / next(iter(update.values()))
                )
                self.assertEqual(resolved["candidate_region_index"], {})
                self.assertEqual(proofs, {})
                self.assertEqual(receipt["counts"]["unresolved"], 2)

    def test_tampered_declared_hashes_fail_without_publishing(self):
        for field in ("ledger_sha256", "video_sha256"):
            with self.subTest(field=field):
                o = self.validated()
                o[field] = "0" * 64
                with self.assertRaisesRegex(ValueError, field + " mismatch"):
                    resolve_current_regions(o, self.output)
                self.assertFalse(self.output.exists())
        o = self.validated()
        self.ledger_path.write_text(self.ledger_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "ledger_sha256 mismatch"):
            resolve_current_regions(o, self.output)
        o = self.validated()
        self.video.write_bytes(b"changed after initial validation")
        with self.assertRaisesRegex(ValueError, "video_sha256 mismatch"):
            resolve_current_regions(o, self.output)
        self.assertFalse(self.output.exists())

    def test_source_changed_during_decode_is_rejected(self):
        from evaluation import regions as regions_module

        decode = regions_module._ledger_mask
        o = self.validated()

        def changed(*args):
            result = decode(*args)
            self.video.write_bytes(b"changed during decoding")
            return result

        with patch.object(regions_module, "_ledger_mask", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                resolve_current_regions(o, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".current-regions-*")), [])

    def test_malformed_declared_ids_and_ledger_rows_fail(self):
        for value in (None, True, -1, 10.0, "S:bad:0"):
            with self.subTest(value=value):
                self.o["persons"][0]["observation_ids"]["1"] = value
                with self.assertRaises(ValueError):
                    resolve_current_regions(self.validated(), self.output)
                self.assertFalse(self.output.exists())
        self.o["persons"][0]["observation_ids"]["1"] = 10
        baseline = copy.deepcopy(self.ledger)
        for fault in ("duplicate", "id", "frame", "box", "shape", "video"):
            with self.subTest(fault=fault):
                self.ledger = copy.deepcopy(baseline)
                if fault == "duplicate":
                    self.ledger["observations"].append(
                        copy.deepcopy(self.ledger["observations"][0])
                    )
                elif fault == "id":
                    self.ledger["observations"][0]["id"] = False
                elif fault == "frame":
                    self.ledger["observations"][0]["frame"] = 4
                elif fault == "box":
                    self.ledger["observations"][0]["box"] = [0, 0, 99, 5]
                elif fault == "shape":
                    self.ledger["width"] = 10
                else:
                    self.ledger["video_sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    resolve_current_regions(self.validated(), self.output)
                self.assertFalse(self.output.exists())

    def test_bad_or_empty_descriptor_is_not_absence(self):
        baseline = copy.deepcopy(self.ledger)
        for fault in (
            "missing",
            "descriptor",
            "file",
            "corrupt",
            "dtype",
            "shape",
            "padding",
            "empty",
            "hash",
            "crop_shape",
        ):
            with self.subTest(fault=fault):
                self.ledger = copy.deepcopy(baseline)
                np.savez_compressed(
                    self.mask_file, m0=np.packbits(self.mask[1:4, 2:7], axis=-1)
                )
                row = self.ledger["observations"][0]
                descriptor = row["visible_region"]
                if fault == "missing":
                    row.pop("visible_region")
                elif fault == "descriptor":
                    row["visible_region"] = {}
                elif fault == "file":
                    descriptor["mask_file"] = str(self.root / "absent.npz")
                elif fault == "corrupt":
                    self.mask_file.write_bytes(b"invalid archive")
                elif fault in ("dtype", "shape", "padding", "empty"):
                    packed = np.zeros((3, 1), dtype=np.uint8)
                    if fault == "dtype":
                        packed = packed.astype(np.int64)
                    elif fault == "shape":
                        packed = np.zeros((2, 1), dtype=np.uint8)
                    elif fault == "padding":
                        packed[:] = 255
                    np.savez_compressed(self.mask_file, m0=packed)
                elif fault == "crop_shape":
                    descriptor["mask_shape"] = [2, 5]
                descriptor["mask_sha256"] = (
                    "0" * 64 if fault == "hash" else sha(self.mask_file)
                )
                with self.assertRaises(ValueError):
                    resolve_current_regions(self.validated(), self.output)
                self.assertFalse(self.output.exists())

    def test_relative_legacy_descriptor_semantics_and_absolute_source_paths(self):
        self.ledger["source_root"] = "evidence"
        self.ledger["observations"][0]["visible_region"]["mask_file"] = "crop.npz"
        o = self.validated()
        self.assertEqual(o["ledger_path"], str(self.ledger_path))
        (resolved, _, _) = resolve_current_regions(o, self.output)
        np.testing.assert_array_equal(_Candidates(resolved).get("7/1")[0], self.mask)
        with self.assertRaisesRegex(ValueError, "Relative candidate path"):
            resolve_current_regions(self.o, self.root / "unvalidated")

    def test_export_revalidates_proof_binding_and_default_stays_strict(self):
        (o, proofs, _) = resolve_current_regions(self.validated(), self.output)
        del o["persons"][0]["frames"]["3"]
        o["unavailable_regions"] = proofs
        with self.assertRaisesRegex(ValueError, "Missing main actual regions"):
            export_final(o, self.root / "implicit")
        for fault in ("frame", "box", "mask_tight", "actual", "unused", "video"):
            with self.subTest(fault=fault):
                (current, supplied) = (copy.deepcopy(o), copy.deepcopy(proofs))
                if fault in ("frame", "box"):
                    supplied["7/2"][fault] = 1 if fault == "frame" else self.tight
                elif fault == "mask_tight":
                    current["persons"][0]["box_contract"] = "mask_tight"
                    current["persons"][0]["frames"] = {"2": self.box}
                elif fault == "actual":
                    current["candidate_region_index"]["7/2"] = copy.deepcopy(
                        current["candidate_region_index"]["7/0"]
                    )
                elif fault == "unused":
                    supplied["7/3"] = copy.deepcopy(supplied["7/2"])
                else:
                    supplied["7/2"]["source_video_sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    export_final(
                        current, self.root / fault, unavailable_regions=supplied
                    )
                self.assertFalse((self.root / fault).exists())
        o["persons"][0]["frames"] = {"0": self.box}
        export_final(o, self.root / "v1")
        self.assertEqual(
            RegionStore(self.root / "v1").observations["schema"], "final-regions-v1"
        )

    def test_existing_output_or_symlink_is_refused(self):
        o = self.validated()
        self.output.mkdir()
        marker = self.output / "marker"
        marker.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            resolve_current_regions(o, self.output)
        self.assertEqual(marker.read_bytes(), b"preserve")
        link = self.root / "link"
        link.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            resolve_current_regions(o, link)


if __name__ == "__main__":
    unittest.main()
