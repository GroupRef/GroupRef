from contextlib import contextmanager
import copy
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import numpy as np
from evaluation.detection import regions as intermediate
from evaluation.detection.regions import IntermediateRegions
from evaluation.detection.regions import materialize
from evaluation.detection.regions import declared_region
from evaluation.pipeline import files_under
from evaluation.regions import RegionStore
from evaluation.regions import materialize as final_materialize


@contextmanager
def failing_native_rename(error, platform="linux"):
    name = "renamex_np" if platform == "darwin" else "renameat2"
    rename = Mock(return_value=-1)
    libc = Mock(spec=[name], **{name: rename})
    with patch.object(intermediate.sys, "platform", platform), patch.object(
        intermediate.ctypes, "CDLL", return_value=libc
    ), patch.object(intermediate.ctypes, "get_errno", return_value=error):
        yield rename


class IntermediateRegionTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.shape = (5, 10)
        self.crop = (2, 1, 6, 4)
        self.mask = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 0, 1]], dtype=bool)
        self.full = np.zeros(self.shape, bool)
        self.full[1:4, 2:6] = self.mask
        self.source = self.root / "source.npz"
        np.savez_compressed(
            self.source,
            packed=np.packbits(self.mask, axis=-1),
            shape=np.array(self.mask.shape),
        )

    def observations(self):
        return dict(
            algorithm_version="test-intermediate",
            frame_count=2,
            person_count=1,
            shot_boundary_seeds=[1],
            video="/private/input.mp4",
            persons=[
                dict(
                    person_id=7,
                    frames={"0": [0.25, 0.5, 9.75, 4.75], "1": [1, 0, 8, 5]},
                )
            ],
        )

    def load(self, pid, frame):
        with np.load(self.source, allow_pickle=False) as data:
            mask = np.unpackbits(data["packed"], axis=-1)[
                :, : int(data["shape"][1])
            ].astype(bool)
        return (mask, self.crop)

    def manifest(self, directory, observations):
        (directory / "observations.json").write_text(json.dumps(observations))

    def test_189_missing_frames_preserve_every_person_and_detection(self):
        obs = self.observations()
        obs.update(frame_count=100, person_count=2)
        obs["persons"] = [
            dict(
                person_id=7,
                frames={str(f): [0.25, 0.5, 9.75, 4.75] for f in range(100)},
            ),
            dict(person_id=8, frames={str(f): [1, 0, 8, 5] for f in range(89)}),
            dict(person_id=9, role="secondary", frames={"0": [0, 0, 10, 5]}),
        ]
        before = copy.deepcopy(obs)
        calls = []
        destination = self.root / "out"

        def loader(pid, frame):
            calls.append((pid, frame))
            self.assertFalse(destination.exists())
            return self.load(pid, frame) if (pid, frame) == (7, 0) else None

        clean = materialize(obs, self.shape, loader, destination)
        self.assertEqual(obs, before)
        self.assertEqual(clean["person_count"], 2)
        self.assertEqual(clean["frame_count"], 100)
        self.assertEqual([p["person_id"] for p in clean["persons"]], [7, 8, 9])
        self.assertEqual(
            [p["frames"] for p in clean["persons"]],
            [p["frames"] for p in obs["persons"]],
        )
        self.assertEqual(len(calls), 190)
        self.assertEqual(len(set(calls)), 190)
        self.assertEqual(len(clean["missing_regions"]), 189)
        self.assertEqual(set(clean["regions"]), {"7/0"})
        self.assertEqual(len(list(destination.rglob("*.npz"))), 1)
        self.assertNotIn("/private/", (destination / "observations.json").read_text())
        with np.load(destination / clean["regions"]["7/0"], allow_pickle=False) as data:
            np.testing.assert_array_equal(
                data["packed"], np.packbits(self.full, axis=-1)
            )
            np.testing.assert_array_equal(data["shape"], self.shape)
        self.source.unlink()
        moved = self.root / "moved"
        shutil.move(destination, moved)
        reader = IntermediateRegions(moved)
        self.assertIsInstance(reader, RegionStore)
        self.assertEqual((reader.h, reader.w), self.shape)
        self.assertEqual(reader.observations, clean)
        self.assertEqual(reader.observations["shot_boundary_seeds"], [1])
        np.testing.assert_array_equal(reader.get(7, 0)[0], self.full)
        self.assertEqual(reader.get(7, 0)[1], (0, 0, 10, 5))
        self.assertTrue(declared_region(reader, 7, 0))
        for pid, frame in calls[1:]:
            self.assertIsNone(reader.get(pid, frame))
            self.assertFalse(declared_region(reader, pid, frame))
        self.assertEqual(
            reader.face_coverage(reader.get(7, 0), [2, 1, 6, 4]), self.mask.mean()
        )
        self.assertEqual(reader.face_coverage(reader.get(8, 0), [2, 1, 6, 4]), 0.0)
        for pid, frame in ((999, 0), (7, 100), (7, -1)):
            with self.assertRaises(KeyError):
                reader.get(pid, frame)
        clean["persons"][0]["frames"]["0"][0] = 0
        clean["shot_boundary_seeds"].append(2)
        self.assertEqual(obs, before)

    def test_contract_and_native_defaults_and_explicit_overrides(self):
        obs = self.observations()
        kinds = [
            "legacy_ledger",
            "component_npz",
            "reciprocal_npz",
            "component_npz",
            "legacy_ledger",
        ]
        obs["persons"] = [
            dict(person_id=pid, region_kind=kind, frames={"0": [0, 0, 10, 5]})
            for (pid, kind) in enumerate(kinds)
        ]
        obs["person_count"] = len(kinds)
        obs["persons"][3]["native_region"] = False
        obs["persons"][4].update(
            native_region=True, box_contract="mask_tight", frames={"0": [2, 1, 6, 4]}
        )
        before = copy.deepcopy(obs)
        destination = self.root / "out"
        clean = materialize(obs, self.shape, self.load, destination)
        reader = IntermediateRegions(destination)
        self.assertEqual(
            [reader.is_native(pid) for pid in range(5)],
            [False, True, True, False, True],
        )
        self.assertEqual(
            [p["box_contract"] for p in clean["persons"]],
            ["observed_detection"] * 4 + ["mask_tight"],
        )
        self.assertEqual(clean["missing_regions"], [])
        self.assertEqual(obs, before)
        for pid in range(5):
            np.testing.assert_array_equal(reader.get(pid, 0)[0], self.full)
        obs["persons"][0]["frames"] = {0: [0, 0, 10, 5]}
        clean = materialize(obs, self.shape, self.load, self.root / "integer-frames")
        self.assertEqual(clean["persons"][0]["frames"], {"0": [0, 0, 10, 5]})

    def test_mask_tight_missing_or_mismatched_masks_fail(self):
        for case in ("missing", "mismatch"):
            with self.subTest(case=case):
                obs = self.observations()
                obs["persons"][0]["box_contract"] = "mask_tight"
                before = copy.deepcopy(obs)
                destination = self.root / case
                loader = (lambda pid, frame: None) if case == "missing" else self.load
                with self.assertRaises(ValueError):
                    materialize(obs, self.shape, loader, destination)
                self.assertFalse(destination.exists())
                self.assertEqual(obs, before)
                self.assertEqual(list(self.root.glob(".intermediate-regions-*")), [])
        destination = self.root / "missing-store"
        clean = materialize(
            self.observations(), self.shape, lambda pid, frame: None, destination
        )
        self.assertEqual(list(destination.rglob("*.npz")), [])
        clean["persons"][0]["box_contract"] = "mask_tight"
        self.manifest(destination, clean)
        with self.assertRaisesRegex(ValueError, "Missing actual region"):
            IntermediateRegions(destination)

    def test_invalid_loader_masks_and_crops_clean_only_owned_stage(self):
        untouched = self.root / ".intermediate-regions-other-job"
        untouched.mkdir()
        (untouched / "keep").write_text("unchanged")
        bad = [
            (self.mask.astype(np.uint8), self.crop),
            (self.mask.astype(float), self.crop),
            (self.mask.tolist(), self.crop),
            (np.zeros_like(self.mask), self.crop),
            (self.mask[:, :2], self.crop),
            (self.mask[None], self.crop),
            (self.mask, (-1, 1, 3, 4)),
            (self.mask, (7, 1, 11, 4)),
            (self.mask, (2, 3, 6, 6)),
            (self.mask, (2, 1, 2, 4)),
            (self.mask, (2.5, 1, 6.5, 4)),
            (self.mask, (False, 1, 4, 4)),
            (self.mask, (2, 1, 6)),
        ]
        obs = self.observations()
        before = copy.deepcopy(obs)
        for index, loaded in enumerate(bad):
            with self.subTest(index=index):
                destination = self.root / ("bad-" + str(index))
                with self.assertRaises(ValueError):
                    materialize(
                        obs,
                        self.shape,
                        lambda pid, frame: (
                            self.load(pid, frame) if frame == 0 else loaded
                        ),
                        destination,
                    )
                self.assertFalse(destination.exists())
                self.assertEqual(
                    list(self.root.glob(".intermediate-regions-*")), [untouched]
                )
                self.assertEqual(obs, before)
        np.testing.assert_array_equal(self.mask, self.full[1:4, 2:6])
        self.assertEqual((untouched / "keep").read_text(), "unchanged")

    def test_invalid_metadata_fails_on_export_and_read(self):
        destination = self.root / "valid"
        clean = materialize(self.observations(), self.shape, self.load, destination)
        cases = []
        for field, values in (
            (
                "shape",
                [
                    [0, 10],
                    [5, -1],
                    [5],
                    [5, 10, 3],
                    [5.5, 10],
                    [True, True],
                    [True, 10],
                    ["5", "10"],
                ],
            ),
            ("frame_count", [0, -1, 1, 2.5, True]),
            ("person_count", [0, 2, -1, 1.5, True]),
        ):
            for value in values:
                invalid = copy.deepcopy(clean)
                invalid[field] = value
                cases.append(invalid)
        for field, values in (
            ("person_id", [-1, "7", True, 7.5]),
            (
                "frames",
                [
                    {},
                    {"-1": [0, 0, 1, 1]},
                    {"2": [0, 0, 1, 1]},
                    {"01": [0, 0, 1, 1]},
                    {"1.5": [0, 0, 1, 1]},
                ],
            ),
            ("box_contract", ["unknown", None]),
            ("native_region", [1, "yes", None]),
        ):
            for value in values:
                invalid = copy.deepcopy(clean)
                invalid["persons"][0][field] = value
                cases.append(invalid)
        for box in (
            [0, 0, 0, 1],
            [-1, 0, 2, 2],
            [0, 0, 11, 2],
            [0, 0, 2, 6],
            [0, 0, float("nan"), 2],
            [0, 0, float("inf"), 2],
            [0, 1, 2],
            ["0", "0", "1", "1"],
            [False, False, True, True],
            [False, 0, 1, 1],
        ):
            invalid = copy.deepcopy(clean)
            invalid["persons"][0]["frames"]["0"] = box
            cases.append(invalid)
        duplicate = copy.deepcopy(clean)
        duplicate["persons"].append(copy.deepcopy(duplicate["persons"][0]))
        duplicate["person_count"] = 2
        cases.append(duplicate)
        for index, invalid in enumerate(cases):
            with self.subTest(index=index):
                target = self.root / ("bad-" + str(index))
                with self.assertRaises(ValueError):
                    materialize(invalid, invalid["shape"], self.load, target)
                self.assertFalse(target.exists())
                self.manifest(destination, invalid)
                with self.assertRaises(ValueError):
                    IntermediateRegions(destination)
        duplicate_frame = self.observations()
        duplicate_frame["persons"][0]["frames"][0] = [0, 0, 1, 1]
        with self.assertRaisesRegex(ValueError, "Duplicate detection frame"):
            materialize(
                duplicate_frame, self.shape, self.load, self.root / "duplicate-frame"
            )
        with self.assertRaisesRegex(ValueError, "Observation dimensions differ"):
            materialize(clean, (6, 10), self.load, self.root / "wrong-shape")

    def test_region_declarations_and_paths_are_strict(self):
        destination = self.root / "out"
        clean = materialize(
            self.observations(),
            self.shape,
            lambda pid, frame: self.load(pid, frame) if frame == 0 else None,
            destination,
        )
        external = self.root / "outside.npz"
        shutil.copyfile(destination / clean["regions"]["7/0"], external)
        (destination / "escape.npz").symlink_to(external)
        cases = [
            dict(missing_regions=[]),
            dict(missing_regions=["7/1", "7/1"]),
            dict(missing_regions=["7/0", "7/1"]),
            dict(missing_regions=["7/1", "99/0"]),
            dict(missing_regions=["7/1", 3]),
            dict(missing_regions={}),
            dict(regions={}),
            dict(regions={"7/0": "masks/0.npz", "99/0": "masks/0.npz"}),
            dict(schema="final-regions-v1"),
        ]
        for ref in (
            None,
            "",
            "../outside.npz",
            str(external),
            str(destination / "masks/0.npz"),
            "escape.npz",
            "missing.npz",
            "observations.json",
        ):
            cases.append(dict(regions={"7/0": ref}))
        for index, changes in enumerate(cases):
            with self.subTest(index=index):
                self.manifest(destination, dict(clean, **changes))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    IntermediateRegions(destination)
        self.manifest(destination, clean)
        reader = IntermediateRegions(destination)
        (destination / clean["regions"]["7/0"]).unlink()
        with self.assertRaises(FileNotFoundError):
            reader.get(7, 0)

    def test_corrupt_npz_encoding_shape_and_empty_masks_are_rejected(self):
        destination = self.root / "out"
        clean = materialize(self.observations(), self.shape, self.load, destination)
        path = destination / clean["regions"]["7/0"]
        packed = np.packbits(self.full, axis=-1)
        padding = packed.copy()
        padding[0, -1] |= 1
        cases = [
            dict(packed=packed, shape=np.array([5, 9])),
            dict(packed=packed, shape=np.array([5.5, 10])),
            dict(packed=packed, shape=np.array([5, 10, 1])),
            dict(packed=packed.astype(bool), shape=np.array(self.shape)),
            dict(packed=packed.astype(np.int64), shape=np.array(self.shape)),
            dict(packed=packed[:, :1], shape=np.array(self.shape)),
            dict(packed=np.pad(packed, ((0, 0), (0, 1))), shape=np.array(self.shape)),
            dict(packed=np.zeros_like(packed), shape=np.array(self.shape)),
            dict(packed=padding, shape=np.array(self.shape)),
            dict(packed=packed),
        ]
        for index, fields in enumerate(cases):
            with self.subTest(index=index):
                np.savez_compressed(path, **fields)
                with self.assertRaises(ValueError):
                    IntermediateRegions(destination)
        path.write_bytes(b"not an npz")
        with self.assertRaises(ValueError):
            IntermediateRegions(destination)

    def test_no_overwrite_and_loader_or_publish_failure_cleanup(self):
        obs = self.observations()
        for kind in ("directory", "file", "symlink", "dangling"):
            with self.subTest(kind=kind):
                destination = self.root / kind
                if kind == "directory":
                    destination.mkdir()
                elif kind == "file":
                    destination.write_text("keep")
                else:
                    destination.symlink_to(
                        self.source if kind == "symlink" else self.root / "absent"
                    )
                with self.assertRaises(FileExistsError):
                    materialize(
                        obs,
                        self.shape,
                        lambda pid, frame: self.fail("Loader must not run"),
                        destination,
                    )
                if kind == "file":
                    self.assertEqual(destination.read_text(), "keep")
                elif kind in ("symlink", "dangling"):
                    self.assertTrue(destination.is_symlink())
                else:
                    self.assertEqual(list(destination.iterdir()), [])
        destination = self.root / "raced"

        def racing_loader(pid, frame):
            if frame == 1:
                destination.mkdir()
            return self.load(pid, frame)

        with self.assertRaises(FileExistsError):
            materialize(obs, self.shape, racing_loader, destination)
        self.assertEqual(list(destination.iterdir()), [])
        with patch.object(intermediate.os.path, "lexists", return_value=False):
            with self.assertRaises(FileExistsError):
                materialize(obs, self.shape, self.load, destination)
        self.assertEqual(list(destination.iterdir()), [])
        failed = self.root / "failed"

        def failing_loader(pid, frame):
            if frame == 1:
                raise RuntimeError("loader failure")
            return self.load(pid, frame)

        with self.assertRaisesRegex(RuntimeError, "loader failure"):
            materialize(obs, self.shape, failing_loader, failed)
        with patch.object(
            intermediate, "_publish", side_effect=OSError("publish failure")
        ):
            with self.assertRaisesRegex(OSError, "publish failure"):
                materialize(obs, self.shape, self.load, failed)
        self.assertFalse(failed.exists())
        self.assertEqual(list(self.root.glob(".intermediate-regions-*")), [])
        self.assertEqual(obs, self.observations())

    def test_unsupported_rename_relocation_copy_and_stage_hashes(self):
        for platform in ("linux", "darwin"):
            for error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                with self.subTest(platform=platform, error=error):
                    container = self.root / f"{platform}-{error}"
                    destination = container / "regions"
                    with failing_native_rename(error, platform) as rename:
                        clean = materialize(
                            self.observations(),
                            self.shape,
                            lambda pid, frame: (
                                self.load(pid, frame) if frame == 0 else None
                            ),
                            destination,
                        )
                    rename.assert_called_once()
                    self.assertTrue(destination.is_symlink())
                    link = Path(os.readlink(destination))
                    self.assertFalse(link.is_absolute())
                    self.assertTrue(link.parts[0].startswith(".published-regions-"))
                    self.assertEqual(
                        list(container.glob(".intermediate-regions-*")), []
                    )
                    hashes = files_under(container)
                    for ref in ("observations.json", *clean["regions"].values()):
                        self.assertIn(str(link / ref), hashes)
                    moved = self.root / (container.name + "-moved")
                    container.rename(moved)
                    self.assertEqual(files_under(moved), hashes)
                    reader = IntermediateRegions(moved / "regions")
                    self.assertEqual(reader.observations, clean)
                    np.testing.assert_array_equal(reader.get(7, 0)[0], self.full)
                    self.assertIsNone(reader.get(7, 1))
                    standalone = self.root / (container.name + "-standalone")
                    shutil.copytree(moved / "regions", standalone)
                    self.assertFalse(standalone.is_symlink())
                    self.assertFalse(
                        any((p.is_symlink() for p in standalone.rglob("*")))
                    )
                    shutil.rmtree(moved)
                    reader = IntermediateRegions(standalone)
                    self.assertEqual(reader.observations, clean)
                    np.testing.assert_array_equal(reader.get(7, 0)[0], self.full)
                    self.assertIsNone(reader.get(7, 1))

    def test_fallback_failure_cleans_stage_and_only_own_holding_directory(self):
        other = self.root / ".published-regions-other-job"
        other.mkdir()
        (other / "keep").write_text("unchanged")
        for operation in ("rename", "symlink"):
            with self.subTest(operation=operation):
                destination = self.root / operation
                with failing_native_rename(errno.EINVAL), patch.object(
                    intermediate.os,
                    operation,
                    side_effect=OSError(errno.EACCES, "denied"),
                ):
                    with self.assertRaises(OSError) as caught:
                        materialize(
                            self.observations(), self.shape, self.load, destination
                        )
                self.assertEqual(caught.exception.errno, errno.EACCES)
                self.assertFalse(os.path.lexists(destination))
                self.assertEqual(list(self.root.glob(".published-regions-*")), [other])
                self.assertEqual(list(self.root.glob(".intermediate-regions-*")), [])
                self.assertEqual((other / "keep").read_text(), "unchanged")

    def test_final_store_and_materializer_remain_strict(self):
        obs = self.observations()
        destination = self.root / "intermediate"
        materialize(obs, self.shape, self.load, destination)
        with self.assertRaisesRegex(ValueError, "Unsupported final region schema"):
            RegionStore(destination)
        obs["persons"][0]["box_contract"] = "observed_detection"
        final = self.root / "final-missing"
        with self.assertRaisesRegex(ValueError, "Missing actual region"):
            final_materialize(
                obs,
                self.shape,
                lambda pid, frame: self.load(pid, frame) if frame == 0 else None,
                final,
            )
        self.assertFalse(final.exists())
        self.assertEqual(list(self.root.glob(".regions-*")), [])
        final_materialize(obs, self.shape, self.load, self.root / "final-complete")
        reader = RegionStore(self.root / "final-complete")
        np.testing.assert_array_equal(reader.get(7, 0)[0], self.full)
        with self.assertRaisesRegex(
            ValueError, "Unsupported intermediate region schema"
        ):
            IntermediateRegions(self.root / "final-complete")


class PublicationTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / "stage"
        self.stage.mkdir()
        (self.stage / "complete").write_bytes(b"validated data")
        self.destination = self.root / "published"

    def test_native_success_does_not_use_symlink_or_holding_directory(self):
        for platform in ("linux", "darwin"):
            with self.subTest(platform=platform):
                destination = self.root / platform
                stage = self.root / ("stage-" + platform)
                shutil.copytree(self.stage, stage)

                def native_success(*args):
                    os.rename(stage, destination)
                    return 0

                with failing_native_rename(
                    errno.EINVAL, platform
                ) as rename, patch.object(
                    intermediate.os,
                    "symlink",
                    side_effect=AssertionError("Unexpected fallback"),
                ):
                    rename.side_effect = native_success
                    intermediate._publish(stage, destination)
                rename.assert_called_once()
                expected = (
                    (os.fsencode(stage), os.fsencode(destination), 4)
                    if platform == "darwin"
                    else (-100, os.fsencode(stage), -100, os.fsencode(destination), 1)
                )
                self.assertEqual(rename.call_args.args, expected)
                self.assertFalse(destination.is_symlink())
                self.assertFalse(stage.exists())
                self.assertEqual(
                    (destination / "complete").read_bytes(), b"validated data"
                )
                self.assertEqual(list(self.root.glob(".published-regions-*")), [])

    def test_platform_without_native_primitive_uses_symlink(self):
        for platform in ("linux", "darwin", "other"):
            with self.subTest(platform=platform):
                destination = self.root / platform
                stage = self.root / ("stage-" + platform)
                shutil.copytree(self.stage, stage)
                with patch.object(intermediate.sys, "platform", platform), patch.object(
                    intermediate.ctypes, "CDLL", return_value=Mock(spec=[])
                ):
                    intermediate._publish(stage, destination)
                self.assertTrue(destination.is_symlink())
                self.assertEqual(
                    (destination / "complete").read_bytes(), b"validated data"
                )
                self.assertFalse(stage.exists())

    def test_normal_native_errors_never_fall_back(self):
        for error in (
            errno.EACCES,
            errno.EPERM,
            errno.EIO,
            errno.ENOSPC,
            errno.EXDEV,
            errno.ENOENT,
            errno.EEXIST,
            errno.ENOTEMPTY,
        ):
            with self.subTest(error=error):
                with failing_native_rename(error), patch.object(
                    intermediate.os, "symlink"
                ) as symlink, patch.object(intermediate.tempfile, "mkdtemp") as mkdtemp:
                    with self.assertRaises(OSError) as caught:
                        intermediate._publish(self.stage, self.destination)
                self.assertEqual(caught.exception.errno, error)
                self.assertEqual(caught.exception.filename, str(self.destination))
                symlink.assert_not_called()
                mkdtemp.assert_not_called()
                self.assertEqual(
                    (self.stage / "complete").read_bytes(), b"validated data"
                )
                self.assertFalse(os.path.lexists(self.destination))

    def test_existing_and_racing_destinations_are_never_replaced(self):
        real_symlink = os.symlink
        other = self.root / ".published-regions-other-job"
        other.mkdir()
        (other / "keep").write_bytes(b"other writer")
        for race in (False, True):
            for kind in ("empty-directory", "directory", "file", "symlink", "dangling"):
                with self.subTest(race=race, kind=kind):
                    destination = self.root / f"{race}-{kind}"
                    stage = self.root / f"stage-{race}-{kind}"
                    shutil.copytree(self.stage, stage)

                    def competitor():
                        if kind in ("empty-directory", "directory"):
                            destination.mkdir()
                            if kind == "directory":
                                (destination / "keep").write_bytes(b"other writer")
                        elif kind == "file":
                            destination.write_bytes(b"other writer")
                        else:
                            real_symlink(
                                "absent" if kind == "dangling" else other.name,
                                destination,
                                target_is_directory=True,
                            )

                    def racing_symlink(target, path, **kwargs):
                        self.assertEqual(Path(path), destination)
                        self.assertFalse(os.path.lexists(destination))
                        self.assertFalse(stage.exists())
                        self.assertEqual(
                            (destination.parent / target / "complete").read_bytes(),
                            b"validated data",
                        )
                        competitor()
                        return real_symlink(target, path, **kwargs)

                    if not race:
                        competitor()
                    with failing_native_rename(errno.EINVAL) as rename, patch.object(
                        intermediate.os, "symlink", side_effect=racing_symlink
                    ) as symlink:
                        with self.assertRaises(FileExistsError):
                            intermediate._publish(stage, destination)
                    if race:
                        rename.assert_called_once()
                        symlink.assert_called_once()
                        self.assertFalse(stage.exists())
                    else:
                        rename.assert_not_called()
                        symlink.assert_not_called()
                        self.assertTrue(stage.exists())
                    if kind in ("symlink", "dangling"):
                        self.assertEqual(
                            os.readlink(destination),
                            "absent" if kind == "dangling" else other.name,
                        )
                    elif kind == "empty-directory":
                        self.assertEqual(list(destination.iterdir()), [])
                    else:
                        path = destination if kind == "file" else destination / "keep"
                        self.assertEqual(path.read_bytes(), b"other writer")
                    self.assertEqual(
                        list(self.root.glob(".published-regions-*")), [other]
                    )
                    self.assertEqual((other / "keep").read_bytes(), b"other writer")


if __name__ == "__main__":
    unittest.main()
