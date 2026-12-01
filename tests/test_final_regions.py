import tempfile
import unittest
from pathlib import Path
import numpy as np
from evaluation.regions import materialize
from evaluation.regions import RegionStore


class ObservedGeometry(unittest.TestCase):

    def test_explicit_detector_box_preserves_real_mask(self):
        with tempfile.TemporaryDirectory() as d:
            mask = np.zeros((4, 4), bool)
            mask[1:3, 1:3] = True
            o = dict(
                algorithm_version="final-regions",
                frame_count=1,
                person_count=1,
                persons=[
                    dict(
                        person_id=1,
                        frames={"0": [0, 0, 4, 4]},
                        box_contract="observed_detection",
                        native_region=False,
                    )
                ],
            )
            materialize(
                o, (4, 4), lambda p, f: (mask, (0, 0, 4, 4)), Path(d) / "regions"
            )
            r = RegionStore(Path(d) / "regions")
            self.assertTrue(r.is_native(1))
            np.testing.assert_array_equal(r.get(1, 0)[0], mask)


class RestoredGeometry(unittest.TestCase):

    def fixture(self, root, targets):
        masks = np.zeros((2, 4, 8), bool)
        masks[0, 1:3, 1:3] = True
        masks[1, 1:3, 5:7] = True
        boxes = [[1, 1, 3, 3], [5, 1, 7, 3]]
        people = [
            dict(
                person_id=i + 1, frames={str(f): boxes[i] for f in targets[str(i + 1)]}
            )
            for i in range(2)
        ]
        observations = dict(
            person_count=0,
            persons=[],
            before_mixed_region_archive=people,
            candidate_region_index={},
        )
        frames = []
        for f in sorted({f for times in targets.values() for f in times}):
            parts = {}
            for kind in ("head", "person"):
                np.savez_compressed(
                    root / f"{f}_{kind}.npz",
                    packed=np.packbits(masks, axis=-1),
                    shape=masks.shape,
                )
                parts[kind] = [
                    dict(mask=i, box=boxes[i], supports=[dict(pid=i + 1, inside=1.0)])
                    for i in range(2)
                ]
            frames.append(dict(frame=f, parts=parts))
        return (observations, dict(targets=targets, frames=frames), masks)

    def check_restored(self, root, targets):
        import copy
        from evaluation.entities.regions import restore

        (observations, evidence, masks) = self.fixture(root, targets)
        original = copy.deepcopy(observations)
        result = restore(
            observations, [dict(pid=1), dict(pid=2)], evidence, root, root / "out"
        )
        self.assertEqual(observations, original)
        self.assertEqual(result["person_count"], 2)
        with np.load(root / "out/restored_regions.npz", allow_pickle=False) as z:
            packed = z["packed"]
            width = int(z["shape"][-1])
            self.assertEqual(len(packed), sum(map(len, targets.values())))
            for person in result["persons"]:
                pid = person["person_id"]
                self.assertEqual(
                    set(person["frames"]), set(map(str, targets[str(pid)]))
                )
                for f in person["frames"]:
                    entry = result["candidate_region_index"][f"{pid}/{f}"]
                    restored = np.unpackbits(packed[entry["row"]], axis=-1)[
                        ..., :width
                    ].astype(bool)
                    np.testing.assert_array_equal(restored, masks[pid - 1])

    def test_multiple_people_keep_distinct_masks(self):
        with tempfile.TemporaryDirectory() as d:
            self.check_restored(Path(d), {"1": [0, 1, 2], "2": [0, 1, 2]})

    def test_each_person_uses_own_target_frames(self):
        with tempfile.TemporaryDirectory() as d:
            self.check_restored(Path(d), {"1": [0, 1, 2], "2": [3, 4, 5]})

    def test_missing_frame_does_not_publish_bundle(self):
        from evaluation.entities.regions import restore

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (observations, evidence, _) = self.fixture(
                root, {"1": [0, 1, 2], "2": [3, 4, 5]}
            )
            evidence["frames"] = [f for f in evidence["frames"] if f["frame"] != 1]
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                restore(observations, [dict(pid=1)], evidence, root, root / "out")
            self.assertFalse((root / "out/restored_regions.npz").exists())

    def test_existing_bundle_is_preserved(self):
        from evaluation.entities.regions import restore

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (observations, evidence, _) = self.fixture(
                root, {"1": [0, 1, 2], "2": [3, 4, 5]}
            )
            restore(observations, [dict(pid=1)], evidence, root, root / "out")
            bundle = root / "out/restored_regions.npz"
            previous = bundle.read_bytes()
            with self.assertRaises(FileExistsError):
                restore(observations, [dict(pid=2)], evidence, root, root / "out")
            self.assertEqual(bundle.read_bytes(), previous)

    def test_empty_acceptance_needs_no_evidence(self):
        from evaluation.entities.regions import restore

        with tempfile.TemporaryDirectory() as d:
            result = restore(
                dict(persons=[], person_count=0), [], None, None, Path(d) / "out"
            )
            self.assertEqual(result["person_count"], 0)
            self.assertFalse((Path(d) / "out").exists())

    def test_inactive_person_is_replaced_not_duplicated(self):
        from evaluation.entities.regions import restore

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (observations, evidence, _) = self.fixture(
                root, {"1": [0, 1, 2], "2": [3, 4, 5]}
            )
            observations["persons"] = [
                dict(person_id=1, frames={}, role="duplicate_observation")
            ]
            result = restore(observations, [dict(pid=1)], evidence, root, root / "out")
            self.assertEqual(len(result["persons"]), 1)
            self.assertEqual(result["person_count"], 1)
