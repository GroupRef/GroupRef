import copy
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import numpy as np
from evaluation.detection import late
from evaluation import read
from evaluation import save

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    observations = dict(
        video="synthetic-video",
        frame_count=32,
        person_count=1,
        persons=[
            dict(
                person_id=1,
                frames={str(f): [0, 0, 13, 12] for f in range(32)},
                frame_sources={str(f): [] for f in range(32)},
                observation_ids={str(f): f for f in range(32)},
                region_keys={str(f): str(f) for f in range(32)},
            )
        ],
        candidate_region_index={f"1/{f}": dict(row=f) for f in range(32)},
    )
    dense = dict(
        frames=[
            dict(
                frame=f,
                shape=[12, 13],
                pixel_change=35 if f == 16 else 0,
                faces=[
                    dict(box=[2, 2, 5, 4], vector=[1.0, 0.0] if f < 16 else [0.0, 1.0])
                ],
            )
            for f in [*range(0, 32, 2), 31]
        ]
    )
    native = copy.deepcopy(dense)
    for row in native["frames"]:
        row["people"] = [
            dict(pid=1, box=[0, 0, 13, 12], hist=[1.0, 0.0], mask_face_support=[1.0])
        ]
    return (observations, dense, native)


def image_frames(video, indices):
    return {int(f): np.zeros((12, 13, 3), dtype=np.uint8) for f in indices}


def person_mask():
    mask = np.zeros((12, 13), dtype=bool)
    mask[1:11, 1:6] = True
    mask[8:11, 6:12] = True
    return mask


def synthetic_infer(frame, prompt, image=None):
    assert prompt == "person" and image.shape == (12, 13, 3)
    return (np.stack([np.zeros((12, 13), bool), person_mask()]), np.array([0.99, 0.01]))


class ProposalsTests(unittest.TestCase):

    def test_cut_threshold_and_independent_stability(self):
        (o, dense, _) = fixture()
        cuts = late.proposals(o, dense)
        self.assertEqual(len(cuts), 1)
        self.assertEqual((cuts[0]["person"], cuts[0]["boundary"]), (1, 16))
        self.assertEqual(cuts[0]["cross"], 0.0)
        self.assertEqual(
            [r["frame"] for r in cuts[0]["face_after"]], [16, 18, 20, 22, 24]
        )
        dense["frames"][8]["pixel_change"] = 34.999
        self.assertEqual(late.proposals(o, dense), [])

    def test_missing_multiple_or_unstable_faces_cannot_split(self):
        for case in (
            "missing",
            "multiple",
            "unstable_before",
            "unstable_after",
            "same_identity",
            "cross_threshold",
        ):
            with self.subTest(case=case):
                (o, dense, _) = fixture()
                if case == "missing":
                    dense["frames"][5]["faces"] = []
                elif case == "multiple":
                    dense["frames"][9]["faces"] *= 2
                elif case.startswith("unstable"):
                    indices = range(4, 8) if case.endswith("before") else range(8, 13)
                    for i in indices:
                        dense["frames"][i]["faces"][0]["vector"] = np.eye(8)[
                            i % 8
                        ].tolist()
                    for i, row in enumerate(dense["frames"]):
                        if i not in indices:
                            row["faces"][0]["vector"] = np.eye(8)[7].tolist()
                else:
                    vector = (
                        [1.0, 0.0] if case == "same_identity" else [0.2, np.sqrt(0.96)]
                    )
                    for row in dense["frames"][8:]:
                        row["faces"][0]["vector"] = vector
                self.assertEqual(late.proposals(o, dense), [])

    def test_unique_main_spanning_owner_and_temporal_support(self):
        (o, dense, _) = fixture()
        second = copy.deepcopy(o["persons"][0])
        second["person_id"] = 2
        o["persons"].append(second)
        self.assertEqual(late.proposals(o, dense), [])
        second["role"] = "background"
        self.assertEqual(len(late.proposals(o, dense)), 1)
        for frames in ([4, 6, 8, 10], [14, 16, 18, 20], [4, 6, 8, 10, 16, 18]):
            o["persons"][0]["frames"] = {str(f): [0, 0, 13, 12] for f in frames}
            self.assertEqual(late.proposals(o, dense), [])

    def test_requires_full_four_before_five_after_window(self):
        (o, dense, _) = fixture()
        for rows in (dense["frames"][5:], dense["frames"][:12]):
            self.assertEqual(late.proposals(o, dict(frames=rows)), [])


class OutputTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="late-test-", dir=ROOT / "tests")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.o, self.dense, self.native) = fixture()
        bundle = self.root / "original.npz"
        masks = np.ones((32, 12, 13), bool)
        np.savez_compressed(
            bundle, packed=np.packbits(masks, axis=-1), shape=masks.shape
        )
        self.o["candidate_region_bundle"] = str(bundle)

    def refine(self, out, **kwargs):
        args = dict(
            observations=self.o,
            native=self.native,
            body={"rows": []},
            surface={"evidence": []},
            anatomy={"evidence": []},
            mixed={"actions": [], "regions": []},
            dense=self.dense,
            areas=late.area_evidence,
            infer=synthetic_infer,
            output=out,
        )
        args.update(kwargs)
        return late.refine(**args)

    def test_actual_masks_bounding_boxes_rows_and_both_directions(self):
        cut = late.proposals(self.o, self.dense)[0]
        with patch.object(late, "read_frames", side_effect=image_frames):
            for before, span in ((False, (16, 31)), (True, (0, 15))):
                result = late.recover(
                    self.o, self.dense, cut, synthetic_infer, self.root, before
                )
                self.assertEqual((result["start"], result["end"]), span)
                self.assertEqual(len(result["rows"]), 16)
                for i, row in enumerate(result["rows"]):
                    self.assertEqual(
                        row,
                        dict(
                            frame=span[0] + i,
                            row=i,
                            box=[1, 1, 12, 11],
                            face_coverage=1.0,
                        ),
                    )
                with np.load(result["bundle"]) as z:
                    np.testing.assert_array_equal(z["shape"], [16, 12, 13])
                    masks = np.unpackbits(z["packed"], axis=-1)[..., :13]
                    np.testing.assert_array_equal(
                        masks, np.repeat(person_mask()[None], 16, axis=0)
                    )
                self.assertEqual(
                    read(Path(result["bundle"]).with_name("evidence.json")), result
                )

    def test_exactly_eight_masks_pass_seven_fail_and_old_output_is_kept(self):
        cut = late.proposals(self.o, self.dense)[0]
        for count in (7, 8):

            def infer(frame, prompt, image=None):
                if frame < 16 + count:
                    return synthetic_infer(frame, prompt, image)
                return (np.zeros((0, 12, 13), bool), np.array([]))

            output = self.root / str(count)
            with patch.object(late, "read_frames", side_effect=image_frames):
                if count == 7:
                    with self.assertRaisesRegex(RuntimeError, "Insufficient actual"):
                        late.recover(self.o, self.dense, cut, infer, output)
                    dest = output / "cut_regions" / "16"
                    self.assertTrue((dest / "FAILED.json").exists())
                    self.assertFalse((dest / "regions.npz").exists())
                else:
                    result = late.recover(self.o, self.dense, cut, infer, output)
                    self.assertEqual(len(result["rows"]), 8)
                    before = Path(result["bundle"]).read_bytes()
                    with self.assertRaises(FileExistsError):
                        late.recover(self.o, self.dense, cut, infer, output)
                    self.assertEqual(Path(result["bundle"]).read_bytes(), before)

    def test_recovery_respects_neighbor_cuts_strictly_above_35(self):
        cut = late.proposals(self.o, self.dense)[0]
        self.dense["frames"][4]["pixel_change"] = 36
        self.dense["frames"][12]["pixel_change"] = 36
        with patch.object(late, "read_frames", side_effect=image_frames):
            post = late.recover(self.o, self.dense, cut, synthetic_infer, self.root)
            pre = late.recover(
                self.o, self.dense, cut, synthetic_infer, self.root, before=True
            )
        self.assertEqual((pre["start"], pre["end"]), (8, 15))
        self.assertEqual((post["start"], post["end"]), (16, 23))
        self.assertEqual(len(pre["rows"]), 8)
        self.assertEqual(len(post["rows"]), 8)

    def test_bad_mask_shape_and_offscreen_face(self):
        cut = late.proposals(self.o, self.dense)[0]
        with patch.object(late, "read_frames", side_effect=image_frames):
            with self.assertRaisesRegex(ValueError, "mask shape"):
                late.recover(
                    self.o,
                    self.dense,
                    cut,
                    lambda *a, **k: (np.ones((1, 2, 2)), []),
                    self.root,
                )
        for row in self.dense["frames"]:
            row["faces"][0]["box"] = [20, 20, 22, 22]
        infer = Mock(side_effect=AssertionError("offscreen face must not infer"))
        with patch.object(late, "read_frames", side_effect=image_frames):
            with self.assertRaisesRegex(RuntimeError, "Insufficient actual"):
                late.recover(self.o, self.dense, cut, infer, self.root / "offscreen")
        infer.assert_not_called()

    def test_real_refine_order_new_entity_cleanup_preinstall_and_consolidation(self):
        original = copy.deepcopy(self.o)
        native = copy.deepcopy(self.native)
        events = []
        (base, cropped, color, area, head, clean) = (
            late.apply_candidates,
            late.merge_cropped_faces,
            late.merge_color_supported_faces,
            late.filter_small_regions,
            late.merge_head_aliases,
            late.clean_fragments,
        )

        def record(name, function):

            def call(*args, **kwargs):
                events.append(name)
                return function(*args, **kwargs)

            return call

        def cropped_stage(*args):
            result = cropped(*args)
            result["cropped_only"] = True
            return result

        def color_stage(*args, **kwargs):
            self.assertEqual(len(args), 4)
            self.assertFalse(kwargs)
            self.assertIs(args[3], self.native)
            self.assertNotIn("cropped_only", args[0])
            return color(*args)

        def dense(n):
            events.append("dense")
            self.assertIn("candidate_actions", n)
            return self.dense

        def areas(n):
            events.append("areas")
            self.assertIn("candidate_actions", n)
            return late.area_evidence(n)

        def cleanup(n, d):
            self.assertEqual(len(n["persons"]), 2)
            self.assertEqual(n["persons"][0]["frames"]["0"], [0, 0, 13, 12])
            self.assertNotIn("16", n["persons"][0]["frames"])
            self.assertEqual(n["persons"][1]["frames"]["16"], [1, 1, 12, 11])
            self.assertTrue((out / "cut_before_regions/16/evidence.json").exists())
            return clean(n, d)

        out = self.root / "refine"
        with patch.object(
            late, "apply_candidates", side_effect=record("candidates", base)
        ), patch.object(
            late, "merge_cropped_faces", side_effect=record("cropped", cropped_stage)
        ), patch.object(
            late, "merge_color_supported_faces", side_effect=record("color", color_stage)
        ), patch.object(
            late, "filter_small_regions", side_effect=record("area", area)
        ), patch.object(
            late, "merge_head_aliases", side_effect=record("head", head)
        ), patch.object(
            late, "clean_fragments", side_effect=record("cleanup", cleanup)
        ), patch.object(
            late, "read_frames", side_effect=image_frames
        ):
            n = self.refine(out, dense=dense, areas=areas)
        self.assertEqual(
            events,
            ["candidates", "dense", "areas", "cropped", "color", "area", "head", "cleanup"],
        )
        self.assertEqual(self.o, original)
        self.assertEqual(self.native, native)
        self.assertEqual(n["person_count"], 2)
        self.assertEqual(n["persons"][0]["frames"]["0"], [1, 1, 12, 11])
        self.assertNotIn("observation_ids", n["persons"][1])
        self.assertNotIn("region_keys", n["persons"][1])
        self.assertNotIn("16", n["persons"][0]["observation_ids"])
        self.assertNotIn("1/16", n["candidate_region_index"])
        self.assertEqual(n["count_release"], "base_refined")
        self.assertFalse(n["candidate_only_not_formal_metrics"])
        self.assertEqual(read(out / "observations.json"), n)
        with np.load(n["candidate_region_bundle"]) as z:
            self.assertEqual(list(z["shape"]), [64, 12, 13])
            for entry in n["candidate_region_index"].values():
                self.assertNotIn("extra_bundle", entry)
                mask = np.unpackbits(z["packed"][entry["row"]], axis=-1)[:, :13]
                np.testing.assert_array_equal(mask, person_mask())
        self.assertEqual(
            [a["type"] for a in n["base_actions"]],
            ["scene_cut_identity_change_actual_mask_recovery", "complete_pre_cut_body"],
        )

    def test_pure_stage_interfaces_match_direct_rule_chain_without_cut(self):
        for row in self.dense["frames"]:
            row["pixel_change"] = 0
        (body, surface, anatomy, mixed) = (
            {"rows": []},
            {"evidence": []},
            {"evidence": []},
            {"actions": []},
        )
        expected = late.apply_candidates(
            self.o, self.native, surface, body, anatomy, mixed
        )
        areas = late.area_evidence(expected)
        expected = late.merge_color_supported_faces(
            expected, self.dense, body, self.native
        )
        expected = late.filter_small_regions(expected, self.dense, areas)
        expected = late.merge_head_aliases(expected, anatomy, self.native)
        expected = late.clean_fragments(expected, self.dense)
        actual = self.refine(
            self.root / "no-cut",
            areas=areas,
            mixed=mixed,
            infer=Mock(side_effect=AssertionError("No cut should infer")),
        )
        for field in (
            "persons",
            "person_count",
            "candidate_actions",
            "base_actions",
            "candidate_region_index",
        ):
            self.assertEqual(actual[field], expected[field])
        with np.load(actual["candidate_region_bundle"]) as final, np.load(
            self.o["candidate_region_bundle"]
        ) as original:
            np.testing.assert_array_equal(final["packed"], original["packed"])

    def test_refine_rejects_reconciled_input_and_existing_output(self):
        self.o["candidate_actions"] = []
        out = self.root / "reconciled"
        with self.assertRaisesRegex(ValueError, "original input"):
            self.refine(out)
        failed = (out / "FAILED.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.refine(out)
        self.assertEqual((out / "FAILED.json").read_bytes(), failed)

    def test_r6_mixed_mask_is_measured_before_late_rules_and_consolidated(self):
        for row in self.dense["frames"]:
            row["pixel_change"] = 0
        self.o["persons"][0]["frames"].pop("0")
        self.o["candidate_region_index"].pop("1/0")
        self.o["persons"].append(dict(person_id=2, frames={"0": [0, 0, 13, 12]}))
        self.o["candidate_region_index"]["2/0"] = dict(row=0)
        mixed_bundle = self.root / "mixed.npz"
        mask = person_mask()
        np.savez_compressed(
            mixed_bundle, packed=np.packbits(mask[None], axis=-1), shape=[1, 12, 13]
        )
        mixed = dict(
            actions=[dict(person=2, evidence=[])],
            bundle=str(mixed_bundle),
            regions=[
                dict(source_person=2, person=1, frame=0, row=0, box=[1, 1, 12, 11])
            ],
        )
        measured = []

        def areas(n):
            self.assertEqual([p["person_id"] for p in n["persons"]], [1])
            self.assertEqual(
                n["candidate_region_index"]["1/0"]["extra_bundle"], str(mixed_bundle)
            )
            result = late.area_evidence(n)
            measured.extend(result["rows"][0]["stats"])
            return result

        result = self.refine(self.root / "mixed-refine", mixed=mixed, areas=areas)
        self.assertEqual(
            next((r["pixels"] for r in measured if r["frame"] == 0)), int(mask.sum())
        )
        self.assertEqual(result["person_count"], 1)
        entry = result["candidate_region_index"]["1/0"]
        self.assertNotIn("extra_bundle", entry)
        with np.load(result["candidate_region_bundle"]) as z:
            self.assertEqual(list(z["shape"]), [33, 12, 13])
            np.testing.assert_array_equal(
                np.unpackbits(z["packed"][entry["row"]], axis=-1)[:, :13], mask
            )

    def native_inputs(self):
        (source, evidence) = (self.root / "source", self.root / "native")
        save(source / "observations.json", self.o)
        for name, data in [
            ("NATIVE", self.native),
            ("MASK_SUPPORT", self.native),
            ("BODY", {"rows": []}),
            ("SURFACES", {"evidence": []}),
            ("ANATOMY", {"evidence": []}),
            ("MIXED", {"actions": [], "regions": []}),
        ]:
            save(evidence / (name + ".json"), data)
        save(evidence / "final/observations.json", {"not": "an input"})
        save(evidence / "DENSE.json", {"not": "fresh evidence"})
        save(evidence / "AREAS.json", {"not": "fresh evidence"})
        return (source, evidence)

    def test_run_uses_explicit_inputs_fresh_evidence_and_passed_runtime(self):
        (source, evidence) = self.native_inputs()
        runtime = SimpleNamespace(
            video_models=Mock(return_value={"det": "det", "ada": "ada"})
        )
        out = self.root / "run"
        seen = []
        real_read = late.read

        def reading(path):
            seen.append(Path(path))
            return real_read(path)

        with patch.object(
            late, "_semantic_frames", return_value=synthetic_infer
        ) as semantic, patch.object(
            late.late_video_evidence, "dense_faces", return_value=self.dense
        ) as dense, patch.object(
            late, "read_frames", side_effect=image_frames
        ), patch.object(
            late, "read", side_effect=reading
        ):
            final = late.run(source, evidence, runtime, out)
        self.assertEqual(final, out / "final")
        semantic.assert_called_once_with(
            self.o["video"], runtime, out / "semantic_frames"
        )
        runtime.video_models.assert_called_once_with()
        self.assertEqual(dense.call_args.args[1:], ("det", "ada"))
        self.assertIn("candidate_actions", dense.call_args.args[0])
        self.assertEqual(
            set(seen),
            {source / "observations.json"}
            | {
                evidence / (name + ".json")
                for name in (
                    "NATIVE",
                    "MASK_SUPPORT",
                    "BODY",
                    "SURFACES",
                    "ANATOMY",
                    "MIXED",
                )
            },
        )
        receipt = read(out / "COMPLETE.json")
        self.assertEqual(receipt["count"], 2)
        self.assertEqual(receipt["geometry_missing"], 0)
        self.assertFalse(receipt["reference_used"])
        self.assertFalse(receipt["labels_used"])
        old = (out / "COMPLETE.json").read_bytes()
        with self.assertRaises(FileExistsError):
            late.run(source, evidence, runtime, out)
        self.assertEqual((out / "COMPLETE.json").read_bytes(), old)
        self.assertFalse((out / "FAILED.json").exists())

    def test_run_missing_evidence_or_final_source_records_failure(self):
        (source, evidence) = self.native_inputs()
        (evidence / "MASK_SUPPORT.json").unlink()
        out = self.root / "missing"
        with self.assertRaises(FileNotFoundError):
            late.run(source, evidence, None, out)
        self.assertEqual(read(out / "FAILED.json")["state"], "failed")
        self.assertFalse((out / "COMPLETE.json").exists())
        with self.assertRaisesRegex(ValueError, "original input"):
            late.run(evidence / "final", evidence, None, self.root / "wrong-source")

    def test_run_inference_failure_is_retained_at_every_stage(self):
        (source, evidence) = self.native_inputs()
        runtime = SimpleNamespace(video_models=lambda: {"det": None, "ada": None})
        out = self.root / "failed-infer"
        infer = Mock(side_effect=RuntimeError("synthetic inference failure"))
        with patch.object(late, "_semantic_frames", return_value=infer), patch.object(
            late.late_video_evidence, "dense_faces", return_value=self.dense
        ), patch.object(late, "read_frames", side_effect=image_frames):
            with self.assertRaisesRegex(RuntimeError, "synthetic inference failure"):
                late.run(source, evidence, runtime, out)
        for directory in (out, out / "final", out / "final/cut_regions/16"):
            self.assertEqual(
                read(directory / "FAILED.json")["error"], "synthetic inference failure"
            )
        self.assertFalse((out / "COMPLETE.json").exists())
        self.assertFalse((out / "final/observations.json").exists())


class LazyImportTests(unittest.TestCase):

    def test_cpu_core_imports_without_cv2_torch_or_scipy(self):
        code = "\nimport sys\nclass BlockHeavy:\n    def find_spec(self, fullname, path=None, target=None):\n        if fullname.split('.')[0] in ('cv2', 'torch', 'scipy'):\n            raise AssertionError('Heavy import: ' + fullname)\nsys.meta_path.insert(0, BlockHeavy())\nfrom evaluation.detection import late as late_pipeline\nfrom evaluation.ops import area_evidence\nassert late_pipeline.proposals({'persons': []}, {'frames': []}) == []\n"
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
