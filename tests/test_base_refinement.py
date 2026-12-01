import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import numpy as np
from evaluation.detection import refinement as base
from evaluation.detection import refinement as ev
from evaluation import read
from evaluation import save
from evaluation.detection.refinement import refine_ownership
from evaluation.entities.regions import validate_source

ROOT = Path(__file__).resolve().parents[1]
HAS_CV2 = importlib.util.find_spec("cv2") is not None


def person(pid, frames, role="main", box=(0, 0, 73, 96), **kwargs):
    fs = [str(f) for f in frames]
    return dict(
        person_id=pid,
        role=role,
        frames={f: list(box) for f in fs},
        frame_sources={f: [] for f in fs},
        observation_ids={f: int(f) for f in fs},
        region_keys={f: "region-" + f for f in fs},
        **kwargs,
    )


def dense(n=32, cut=None, change=60, negative=False):
    return dict(
        frames=[
            dict(
                frame=f,
                shape=[96, 73],
                pixel_change=change if f == cut else 0,
                faces=[
                    dict(
                        box=[15, 8, 35, 28],
                        px=20.0,
                        det=0.95,
                        vector=[-1.0 if negative and f >= cut else 1.0, 0.0],
                    )
                ],
            )
            for f in sorted(set(range(0, n, 2)) | {n - 1})
        ]
    )


def crop_for(*people, px=17.0, det=0.85):
    return dict(
        rows=[
            dict(
                pid=p["person_id"],
                frame=f,
                box=p["frames"][str(f)],
                faces=[dict(box=[15, 8, 35, 28], px=px, det=det)],
            )
            for p in people
            for f in ev._sample(sorted(map(int, p["frames"])), 5)
        ]
    )


class Fixture(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="base-refinement-", dir=ROOT / "tests"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "video.bin"
        self.video.write_bytes(b"CPU evidence fixture; injected decoder")
        self.mask = np.zeros((96, 73), dtype=bool)
        self.mask[4:92, 8:65] = True
        self.bundle = self.root / "masks.npz"
        self.extra = self.root / "extra.npz"
        self.packed = np.packbits(np.repeat(self.mask[None], 32, axis=0), axis=-1)
        np.savez_compressed(self.bundle, packed=self.packed, shape=[96, 73])
        np.savez_compressed(self.extra, packed=self.packed, shape=[32, 96, 73])
        self.o = self.observation([person(1, range(32))])

    def observation(self, people, n=32):
        return dict(
            video=str(self.video),
            frame_count=n,
            person_count=sum((p["role"] == "main" for p in people)),
            algorithm_version="base",
            count_release="base_refined",
            persons=people,
            candidate_region_bundle=str(self.bundle),
            candidate_region_index={
                str(p["person_id"]) + "/" + f: dict(row=int(f) % 32)
                for p in people
                for f in p["frames"]
            },
            **{"base_actions": []},
        )

    def source(self, o=None, name="source"):
        path = self.root / name / "observations.json"
        save(path, self.o if o is None else o)
        return path.parent

    def assert_index(self, actual, before):
        old = {
            f: e
            for (key, e) in before["candidate_region_index"].items()
            for f in [key.split("/")[1]]
        }
        for p in actual["persons"]:
            for f in p["frames"]:
                self.assertEqual(
                    actual["candidate_region_index"][str(p["person_id"]) + "/" + f],
                    old[f],
                )
                for field in (
                    "frames",
                    "frame_sources",
                    "observation_ids",
                    "region_keys",
                ):
                    self.assertEqual(set(p[field]), set(p["frames"]))
        expected = {
            str(p["person_id"]) + "/" + f
            for p in actual["persons"]
            for f in p["frames"]
        }
        self.assertEqual(set(actual["candidate_region_index"]), expected)


class RuleTests(Fixture):

    def test_r2_thresholds_and_no_input_mutation(self):
        self.o["persons"][0]["role"] = "background_low_visual_support"
        self.o["persons"][0]["frames"] = {str(f): [0, 0, 73, 96] for f in range(7)}
        self.o["frame_count"] = 10
        self.o["base_actions"] = [
            dict(
                type="mask_area_background_evidence",
                person=1,
                area_frames=[dict(fill=0.3)],
                relative_pixels=0.1,
            )
        ]
        original = copy.deepcopy(self.o)
        result = base.sample_frames(self.o)
        self.assertEqual(self.o, original)
        self.assertEqual(result["persons"][0]["role"], "main")
        self.assertEqual(
            result["baseline_actions"][0]["type"], "persistent_non_sparse_body"
        )
        for field in ("fill", "coverage", "pixels", "role", "missing_action"):
            o = copy.deepcopy(original)
            if field == "fill":
                o["base_actions"][0]["area_frames"][0]["fill"] = 0.29999
            elif field == "coverage":
                o["frame_count"] = 11
            elif field == "pixels":
                o["base_actions"][0]["relative_pixels"] = 0.09999
            elif field == "role":
                o["persons"][0]["role"] = "background"
            else:
                o["base_actions"] = []
            self.assertEqual(base.sample_frames(o)["baseline_actions"], [], field)

    def test_cut_scan_split_thresholds_and_index_archive(self):
        self.o["candidate_region_index"]["1/18"]["extra_bundle"] = str(self.extra)
        d = dense(cut=16, negative=True)
        cuts = ev.cut_scan(self.o, d)
        self.assertEqual(
            cuts, [dict(pid=1, boundary=16, change=60, pre=5, post=6, cross=-1.0)]
        )
        before = copy.deepcopy(self.o)
        actual = base.split_safe(self.o, cuts)
        self.assertEqual(self.o, before)
        self.assertEqual(actual["person_count"], 2)
        self.assertEqual(actual["base_2_archive"], before["persons"])
        self.assert_index(actual, before)
        self.assertEqual(
            actual["candidate_region_index"]["2/18"]["extra_bundle"], str(self.extra)
        )
        for field, value in [
            ("cross", 0),
            ("change", 59.99),
            ("pre", 3),
            ("post", 3),
            ("boundary", 29),
        ]:
            trial = dict(cuts[0], **{field: value})
            self.assertEqual(base.split_safe(self.o, [trial])["person_count"], 1)
        for change in (24.99,):
            self.assertEqual(
                ev.cut_scan(self.o, dense(cut=16, change=change, negative=True)), []
            )
        for row in d["frames"]:
            if row["frame"] >= 16:
                row["faces"][0]["vector"] = [0.15, np.sqrt(1 - 0.15**2)]
        self.assertEqual(len(ev.cut_scan(self.o, d)), 1)
        self.assertEqual(
            base.split_safe(self.o, ev.cut_scan(self.o, d))["person_count"], 1
        )
        d["frames"][5]["faces"].append(copy.deepcopy(d["frames"][5]["faces"][0]))
        d["frames"][6]["faces"] = []
        cuts = ev.cut_scan(self.o, d)
        self.assertEqual(cuts[0]["pre"], 3)

    def test_r3_is_broad_candidates_r5_only_restores_low_visual(self):
        people = [
            person(i + 1, range(10), role)
            for (i, role) in enumerate(
                [
                    "background",
                    "partial_unattributed",
                    "background_low_visual_support",
                    "main",
                ]
            )
        ]
        (o, crop) = (self.observation(people), crop_for(*people, px=14.0, det=0.7))
        candidates = base.crop_restore(o, crop, candidate=True)
        restored = base.crop_restore(o, crop)
        self.assertEqual(candidates["person_count"], 4)
        self.assertEqual(
            [p["role"] for p in restored["persons"]],
            ["background", "partial_unattributed", "main", "main"],
        )
        for bad in ("small", "score", "two_faces", "few"):
            c = copy.deepcopy(crop)
            for r in c["rows"]:
                if bad == "small":
                    r["faces"][0]["px"] = 13.999
                elif bad == "score":
                    r["faces"][0]["det"] = 0.6999
                elif bad == "two_faces":
                    r["faces"] *= 2
            if bad == "few":
                c["rows"] = c["rows"][:2]
            self.assertEqual(
                base.crop_restore(o, c, candidate=True)["baseline_actions"], []
            )

    def test_postcut_merge_real_faces_and_all_index_fields(self):
        o = self.observation([person(1, range(16)), person(2, range(16, 32))])
        o["base_actions"] = [
            dict(type="scene_cut_identity_change_actual_mask_recovery", new=2)
        ]
        o["candidate_region_index"]["2/20"]["extra_bundle"] = str(self.extra)
        before = copy.deepcopy(o)
        result = base.postcut_merge(o, dense())
        self.assertEqual(o, before)
        self.assertEqual(result["person_count"], 1)
        self.assertEqual(result["baseline_actions"][0]["type"], "post_cut_reappearance")
        self.assertEqual(result["baseline_actions"][0]["target"], 1)
        self.assert_index(result, before)
        self.assertEqual(result["base_2_archive"][0]["person_id"], 2)
        bad = dense(cut=16, negative=True)
        self.assertEqual(base.postcut_merge(o, bad)["person_count"], 2)
        o["persons"].append(person(3, range(16)))
        self.assertEqual(base.postcut_merge(o, dense())["person_count"], 3)

    def test_postcut_requires_six_faces_and_nonoverlap(self):
        o = self.observation([person(1, range(16)), person(2, range(16, 32))])
        o["base_actions"] = [
            dict(type="scene_cut_identity_change_actual_mask_recovery", new=2)
        ]
        d = dense()
        for row in d["frames"][5:8]:
            row["faces"] = []
        self.assertEqual(base.postcut_merge(o, d)["person_count"], 2)
        o["persons"][1]["frames"]["0"] = [0, 0, 73, 96]
        self.assertEqual(base.postcut_merge(o, dense())["person_count"], 2)

    def test_r7_motion_role_coverage_and_shot_thresholds(self):
        self.o["persons"][0]["role"] = "background"
        crop = crop_for(self.o["persons"][0])
        result = base.refine_geometry(
            self.o, crop, [dict(pid=1, motion=0.15)], dict(cuts=[], rows=[])
        )
        self.assertEqual(result["person_count"], 1)
        self.assertEqual(
            result["baseline_actions"][0]["type"], "articulated_body_and_stable_face"
        )
        for bad in ("motion", "role", "coverage", "face"):
            (o, c) = (copy.deepcopy(self.o), copy.deepcopy(crop))
            motion = 0.14999 if bad == "motion" else 0.15
            if bad == "role":
                o["persons"][0]["role"] = "partial_unattributed"
            if bad == "coverage":
                o["frame_count"] = 108
            if bad == "face":
                c["rows"][0]["faces"][0]["px"] = 16.99
                c["rows"][1]["faces"][0]["det"] = 0.84999
                c["rows"][2]["faces"] *= 2
            self.assertEqual(
                base.refine_geometry(
                    o, c, [dict(pid=1, motion=motion)], dict(cuts=[], rows=[])
                )["person_count"],
                0,
            )
        self.o["persons"][0]["role"] = "main"
        cut = dict(pid=1, cut=16, frames=[8, 12, 20, 24])
        shot = dict(
            cuts=[cut],
            rows=[
                dict(pid=1, frame=f, vector=[1.0, 0.0] if f < 16 else [0.0, 1.0])
                for f in cut["frames"]
            ],
        )
        result = base.refine_geometry(self.o, dict(rows=[]), [], shot)
        self.assertEqual(result["person_count"], 2)
        self.assert_index(result, self.o)
        for bad in ("cross", "intra", "missing"):
            s = copy.deepcopy(shot)
            if bad == "cross":
                for r in s["rows"][2:]:
                    r["vector"] = [0.35, np.sqrt(1 - 0.35**2)]
            elif bad == "intra":
                s["rows"][0]["vector"] = [0.89999, np.sqrt(1 - 0.89999**2)]
            else:
                s["rows"].pop()
            self.assertEqual(
                base.refine_geometry(self.o, dict(rows=[]), [], s)["person_count"], 1
            )
        missing = copy.deepcopy(self.o)
        missing["persons"][0]["person_id"] = 9
        with self.assertRaisesRegex(ValueError, "restored stage"):
            base.refine_geometry(missing, dict(rows=[]), [], shot)

    def test_interleave_scan_merge_not_temporally_overlapping(self):
        a = [f for f in range(32) if f % 4 < 2]
        b = [f for f in range(32) if f % 4 >= 2]
        o = self.observation([person(1, a), person(2, b)])
        pairs = ev.interleave_scan(o, dense())
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["face"], 1.0)
        self.assertEqual(pairs[0]["edges"], 15)
        result = base.interleave_merge(o, pairs)
        self.assertEqual(result["person_count"], 1)
        self.assert_index(result, o)
        self.assertEqual(result["baseline_actions"][0]["source"], 1)
        self.assertEqual(
            base.interleave_merge(o, [dict(pairs[0], face=0.34999)])["person_count"], 2
        )
        self.assertEqual(
            base.interleave_merge(o, [dict(pairs[0], face=None)])["person_count"], 2
        )
        o["persons"][1]["frames"]["0"] = [0, 0, 73, 96]
        self.assertEqual(ev.interleave_scan(o, dense()), [])


class MaskTests(Fixture):

    def test_extra_bundle_2d_3d_shapes_and_invalid_rows(self):
        self.o["candidate_region_index"]["1/1"]["extra_bundle"] = str(self.extra)
        masks = ev.PackedMasks(self.o)
        np.testing.assert_array_equal(masks.mask(1, 0), self.mask)
        np.testing.assert_array_equal(masks.mask(1, 1), self.mask)
        self.assertIsNone(masks.mask(99, 0))
        for row in (-1, True, 32):
            self.o["candidate_region_index"]["1/0"]["row"] = row
            with self.assertRaises(ValueError):
                ev.PackedMasks(self.o).packed("1/0")
        np.savez_compressed(
            self.extra, packed=np.zeros((1, 95, 10), "uint8"), shape=[1, 95, 73]
        )
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            ev.PackedMasks(self.o).mask(1, 1)

    def alias_fixture(self):
        a = person(1, range(8), box=(10, 6, 60, 90), region_kind="legacy_ledger")
        b = person(2, range(32), region_kind="fresh_sam31_track")
        o = self.observation([a, b])
        o["candidate_region_index"] = {
            k: dict(e, extra_bundle=str(self.extra))
            for (k, e) in o["candidate_region_index"].items()
            if k.startswith("2/")
        }
        return o

    def test_duplicate_alias_ownership_real_packed(self):
        o = self.alias_fixture()
        before = self.extra.read_bytes()
        duplicates = ev.duplicate_scan(o)
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["box_containment"], 1.0)
        self.assertEqual(duplicates[0]["rows"], [])
        aliases = ev.alias_scan(o, dense(), duplicates)
        self.assertEqual(aliases[0]["shared"], [0, 2, 4, 6])
        self.assertEqual(aliases[0]["mask_box_support"], 1.0)
        ownership = ev.alias_masks(o, aliases)
        self.assertEqual(ownership[0]["median_coverage"], 1.0)
        self.assertEqual(ownership[0]["median_purity"], 1.0)
        result = refine_ownership(o, ownership, [], 73)
        self.assertEqual([p["person_id"] for p in result["persons"]], [2])
        self.assertEqual(
            result["base_2_archive"][0]["archive_reason"],
            "legacy_bbox_explained_by_complete_mask_track",
        )
        self.assertEqual(self.extra.read_bytes(), before)
        o["candidate_region_index"]["1/0"] = dict(row=0)
        self.assertEqual(refine_ownership(o, ownership, [], 73)["person_count"], 2)
        for field, value in [
            ("shared", []),
            ("median_coverage", 0.4999),
            ("median_purity", 0.6999),
        ]:
            self.assertEqual(
                refine_ownership(
                    self.alias_fixture(), [dict(ownership[0], **{field: value})], [], 73
                )["person_count"],
                2,
            )

    def test_duplicate_pixel_intersection_and_competing_alias_purity(self):
        o = self.alias_fixture()
        for f in range(8):
            o["candidate_region_index"]["1/" + str(f)] = dict(row=f)
        duplicate = ev.duplicate_scan(o)[0]
        self.assertEqual(duplicate["rows"][0]["intersection"], int(self.mask.sum()))
        self.assertEqual(duplicate["rows"][0]["iou"], 1.0)
        alias = ev.alias_scan(o, dense(), [duplicate])
        o["persons"].append(person(3, range(8)))
        for f in range(8):
            o["candidate_region_index"]["3/" + str(f)] = dict(row=f)
        ownership = ev.alias_masks(o, alias)
        self.assertEqual(ownership[0]["median_purity"], 0.5)
        self.assertEqual(ownership[0]["median_coverage"], 1.0)

    def test_r10_depth_exact_threshold_and_slender_edge_guard(self):
        depth = [dict(pid=1, evidence=[dict(ratio=0.34999), dict(ratio=0.1)])]
        result = refine_ownership(self.o, [], depth, 73)
        self.assertEqual(result["persons"][0]["role"], "background_depth_blur")
        self.assertEqual(result["person_count"], 0)
        depth[0]["evidence"][0]["ratio"] = 0.35
        self.assertEqual(refine_ownership(self.o, [], depth, 73)["person_count"], 1)
        depth[0]["evidence"][0]["ratio"] = 0.1
        self.o["persons"][0]["frames"] = {str(f): [10, 0, 40, 96] for f in range(32)}
        self.assertEqual(refine_ownership(self.o, [], depth, 73)["person_count"], 1)
        self.o["persons"][0]["frames"] = {str(f): [0, 0, 30, 96] for f in range(32)}
        self.assertEqual(refine_ownership(self.o, [], depth, 73)["person_count"], 0)


class Provider:

    def __init__(self, d=None, crop=None):
        self.d = d if d is not None else dense()
        self.c = crop if crop is not None else dict(rows=[])
        self.calls = []

    def dense(self, o):
        self.calls.append(("dense", copy.deepcopy(o)))
        return copy.deepcopy(self.d)

    def crop(self, o, checkpoint):
        self.calls.append(("crop", copy.deepcopy(o)))
        return copy.deepcopy(self.c)

    def motion(self, o, crop, actions, checkpoint):
        self.calls.append(("motion", copy.deepcopy(o), copy.deepcopy(actions)))
        return []

    def shot(self, o, dense, checkpoint):
        self.calls.append(("shot", copy.deepcopy(o)))
        return dict(cuts=[], rows=[])

    def depth(self, o, dense, crop, checkpoint):
        self.calls.append(("depth", copy.deepcopy(o)))
        return []


class OrchestrationTests(Fixture):

    def test_real_pipeline_snapshots_sampled_candidates_split_shot_and_export(self):
        o = self.observation(
            [
                person(1, range(16)),
                person(2, range(16, 32)),
                person(3, range(32), "background"),
                person(4, range(32), "background_low_visual_support"),
            ]
        )
        o["base_actions"] = [
            dict(type="scene_cut_identity_change_actual_mask_recovery", new=2),
            dict(
                type="mask_area_background_evidence",
                person=4,
                area_frames=[dict(fill=0.3)],
                relative_pixels=0.1,
            ),
        ]
        o["persons"][3]["frames"] = {str(f): [40, 4, 65, 90] for f in range(32)}
        o["candidate_region_index"]["2/20"]["extra_bundle"] = str(self.extra)
        provider = Provider(crop=crop_for(o["persons"][2]))
        (source, out) = (self.source(o), self.root / "run")
        save(
            source / "DENSE_FACES.json",
            {"poison": "old merged evidence must never be read"},
        )
        final = base.refine(source, provider, out)
        self.assertEqual(final, out / "final")
        self.assertEqual(
            [c[0] for c in provider.calls], ["dense", "crop", "motion", "shot", "depth"]
        )
        sampled = provider.calls[0][1]
        self.assertEqual(sampled["persons"][3]["role"], "main")
        self.assertEqual([p["person_id"] for p in sampled["persons"]], [1, 2, 3, 4])
        self.assertEqual(provider.calls[2][1]["persons"][2]["role"], "background")
        self.assertEqual(provider.calls[2][2][0]["pid"], 3)
        self.assertEqual(
            read(out / "restore_candidates/observations.json")["persons"][2]["role"], "main"
        )
        self.assertEqual(
            read(out / "split_shots/observations.json")["persons"][2]["role"], "background"
        )
        shot_input = provider.calls[3][1]
        self.assertEqual([p["person_id"] for p in shot_input["persons"]], [1, 2, 3, 4])
        self.assertEqual(
            [p["person_id"] for p in read(out / "merged/observations.json")["persons"]],
            [1, 3, 4],
        )
        result = read(final / "observations.json")
        self.assertEqual(result["algorithm_version"], "base_refined")
        self.assertEqual(result["candidate_revision"], "base_refined_ownership")
        self.assertEqual(result["person_count"], 2)
        self.assertEqual(
            Path(result["candidate_region_bundle"]).read_bytes(),
            self.bundle.read_bytes(),
        )
        extra = result["candidate_region_index"]["1/20"]["extra_bundle"]
        self.assertEqual(Path(extra).read_bytes(), self.extra.read_bytes())
        self.assertEqual(Path(extra).parent, final)
        validate_source(result, final / "observations.json")
        self.assertEqual(
            [s["stage"] for s in read(out / "SCHEDULE.json")],
            ["input_observations", "sampled", "restore_candidates", "split_shots", "restored", "merged", "refined", "interleaved", "ownership_refined"],
        )
        for name in (
            "DENSE_FACES",
            "CROP_FACES",
            "CUT_SCAN",
            "restore_candidate_actions",
            "MASK_MOTION",
            "SHOT_BODY",
            "INTERLEAVE_SCAN",
            "MASK_DUPLICATE_SCAN",
            "ALIAS_SCAN",
            "ALIAS_MASK_EVIDENCE",
            "DEPTH_NORMALIZED_BLUR_SCAN",
        ):
            self.assertTrue((out / (name + ".json")).is_file(), name)
        self.assertEqual(read(out / "COMPLETE.json")["evidence_mode"], "injected")
        self.assertEqual(read(source / "observations.json"), o)

    def test_failures_keep_stage_partial_evidence_and_do_not_overwrite(self):
        provider = Provider()

        def failing(o, dense, checkpoint):
            checkpoint(dict(cuts=[dict(pid=1)], rows=[dict(frame=8)]))
            raise RuntimeError("encoder failed")

        provider.shot = failing
        (source, out) = (self.source(), self.root / "failure")
        with self.assertRaisesRegex(RuntimeError, "encoder failed"):
            base.refine(source, provider, out)
        self.assertEqual(read(out / "FAILED.json")["stage"], "SHOT_BODY")
        self.assertEqual(read(out / "SHOT_BODY.json")["rows"], [dict(frame=8)])
        self.assertTrue((out / "merged/observations.json").exists())
        self.assertTrue((out / "DENSE_FACES.json").exists())
        self.assertFalse((out / "COMPLETE.json").exists())
        before = (out / "FAILED.json").read_bytes()
        with self.assertRaises(FileExistsError):
            base.run(source, None, None, out)
        self.assertEqual((out / "FAILED.json").read_bytes(), before)
        final = base.refine(source, Provider(), self.root / "success")
        before = (final / "observations.json").read_bytes()
        with self.assertRaises(FileExistsError):
            base.refine(source, Provider(), final.parent)
        self.assertEqual((final / "observations.json").read_bytes(), before)

    def test_bad_source_dense_and_paths_fail_without_complete(self):
        for algorithm, revision in (
            ("base", "base_merged"),
            ("base", "base_ownership_refined"),
            ("base_refined", "base_refined"),
        ):
            o = copy.deepcopy(self.o)
            o["algorithm_version"] = algorithm
            o["count_release"] = revision
            out = self.root / revision
            with self.assertRaisesRegex(ValueError, "base_refined"):
                base.refine(self.source(o, revision + "-source"), Provider(), out)
            self.assertEqual(read(out / "FAILED.json")["stage"], "input")
        o = copy.deepcopy(self.o)
        o["candidate_region_index"]["1/0"]["row"] = 100
        with self.assertRaisesRegex(ValueError, "row out of range"):
            base.refine(
                self.source(o, "bad-row"), Provider(), self.root / "bad-row-run"
            )
        provider = Provider()
        provider.d["frames"].pop()
        out = self.root / "bad-dense"
        with self.assertRaisesRegex(ValueError, "sampled frames"):
            base.refine(self.source(), provider, out)
        self.assertEqual(read(out / "FAILED.json")["stage"], "DENSE_FACES")
        self.assertTrue((out / "DENSE_FACES.json").exists())
        self.assertFalse((out / "COMPLETE.json").exists())

    def test_irrelevant_metadata_and_directory_names_cannot_change_decisions(self):

        def projection(o):
            return {k: o[k] for k in ("persons", "person_count", "baseline_actions")}

        first = base.refine(
            self.source(), Provider(dense(cut=16, negative=True)), self.root / "first"
        )
        o = dict(
            copy.deepcopy(self.o),
            id="untrusted-name",
            human=[99, 99],
            target=99,
            ref={"count": 99},
        )
        second = base.refine(
            self.source(o, "different-case"),
            Provider(dense(cut=16, negative=True)),
            self.root / "second",
        )
        self.assertEqual(
            projection(read(first / "observations.json")),
            projection(read(second / "observations.json")),
        )

    def test_run_wires_existing_dense_and_runtime_without_gpu(self):
        (source, out) = (self.source(), self.root / "run-models")
        runtime = SimpleNamespace(
            video_models=Mock(return_value=dict(det=object(), ada=object()))
        )
        encoder = Mock()
        from evaluation import video as late_video_evidence

        with patch.object(
            late_video_evidence, "dense_faces", return_value=dense()
        ) as fresh, patch.object(
            ev, "crop_faces", return_value=dict(rows=[])
        ), patch.object(
            ev, "mask_motion", return_value=[]
        ), patch.object(
            ev, "shot_body", return_value=dict(cuts=[], rows=[])
        ) as shot, patch.object(
            ev, "depth_scan", return_value=[]
        ):
            final = base.run(source, runtime, encoder, out)
        self.assertEqual(final, out / "final")
        self.assertEqual(fresh.call_args.args[0]["algorithm_version"], "base_refined")
        self.assertEqual(
            fresh.call_args.args[1:],
            (
                runtime.video_models.return_value["det"],
                runtime.video_models.return_value["ada"],
            ),
        )
        self.assertIs(shot.call_args.args[2], encoder)
        self.assertEqual(read(out / "COMPLETE.json")["evidence_mode"], "models")


@unittest.skipUnless(HAS_CV2, "OpenCV unavailable; no dependency installation required")
class VideoEvidenceTests(Fixture):

    def frames(self, video, indices):
        return {f: np.full((96, 73, 3), 30 + f, dtype=np.uint8) for f in indices}

    def test_motion_uses_candidate_actions_but_sampled_masks_and_original_role(self):
        self.o["persons"][0]["role"] = "background"
        crop = crop_for(self.o["persons"][0])
        masks = np.repeat(self.mask[None], 32, axis=0)
        masks[15] = ~self.mask
        masks[23] = ~self.mask
        np.savez_compressed(
            self.extra, packed=np.packbits(masks, axis=-1), shape=masks.shape
        )
        for f in (15, 23):
            self.o["candidate_region_index"]["1/" + str(f)]["extra_bundle"] = str(
                self.extra
            )
        candidates = base.crop_restore(self.o, crop, candidate=True)
        result = ev.mask_motion(self.o, crop, candidates["baseline_actions"])
        self.assertAlmostEqual(result[0]["motion"], 0.6)
        self.assertEqual(result[0]["coverage"], 1.0)
        self.assertEqual(ev.mask_motion(self.o, crop, []), [])
        self.assertEqual(ev.mask_motion(candidates, crop, candidates["baseline_actions"]), [])
        refined = base.refine_geometry(self.o, crop, result, dict(cuts=[], rows=[]))
        self.assertEqual(refined["persons"][0]["role"], "main")
        self.assertEqual(self.o["persons"][0]["role"], "background")

    def test_crop_scaling_top_half_and_real_detector_call_contract(self):
        self.o["persons"][0]["role"] = "background"
        detector = Mock()
        detector.detect.return_value = [
            dict(box=[50, 25, 150, 125], px=100, det=0.8),
            dict(box=[0, 240, 30, 280], px=30, det=0.99),
        ]
        with patch.object(ev, "read_frames", side_effect=self.frames):
            result = ev.crop_faces(self.o, detector)
        self.assertEqual(detector.detect.call_count, 5)
        self.assertEqual(detector.detect.call_args.args[0].shape, (480, 365, 3))
        for row in result["rows"]:
            self.assertEqual(
                row["faces"], [dict(box=[10.0, 5.0, 30.0, 25.0], px=20.0, det=0.8)]
            )
        self.assertEqual(
            base.crop_restore(self.o, result, candidate=True)["person_count"], 1
        )

    def test_real_shot_masks_histogram_encoder_and_input_pixels_unchanged(self):
        self.o["candidate_region_index"]["1/20"]["extra_bundle"] = str(self.extra)
        images = self.frames(None, [8, 12, 20, 24])
        original = {f: im.copy() for (f, im) in images.items()}
        encoder = Mock()
        encoder.embed.return_value = np.array(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        before = (self.bundle.read_bytes(), self.extra.read_bytes())
        with patch.object(ev, "read_frames", return_value=images):
            result = ev.shot_body(self.o, dense(cut=16, change=35), encoder)
        self.assertEqual(result["cuts"], [dict(pid=1, cut=16, frames=[8, 12, 20, 24])])
        self.assertEqual(len(result["rows"]), 4)
        crops = encoder.embed.call_args.args[0]
        for f, crop, row in zip([8, 12, 20, 24], crops, result["rows"]):
            np.testing.assert_array_equal(crop[self.mask], original[f][self.mask])
            self.assertTrue((crop[~self.mask] == 127).all())
            np.testing.assert_array_equal(images[f], original[f])
            self.assertAlmostEqual(np.linalg.norm(row["hist"]), 1.0, places=6)
        self.assertEqual((self.bundle.read_bytes(), self.extra.read_bytes()), before)
        result = base.refine_geometry(self.o, dict(rows=[]), [], result)
        self.assertEqual(result["person_count"], 2)
        self.assert_index(result, self.o)

    def test_shot_missing_mask_no_fake_vector_and_partial_encoder_failure(self):
        self.o["candidate_region_index"].pop("1/20")
        encoder = Mock(
            embed=Mock(return_value=np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        )
        with patch.object(ev, "read_frames", side_effect=self.frames):
            result = ev.shot_body(self.o, dense(cut=16), encoder)
        self.assertEqual(len(result["rows"]), 3)
        self.assertEqual(
            base.refine_geometry(self.o, dict(rows=[]), [], result)["person_count"], 1
        )
        saved = []
        encoder.embed.side_effect = RuntimeError("body failed")
        with patch.object(ev, "read_frames", side_effect=self.frames):
            with self.assertRaisesRegex(RuntimeError, "body failed"):
                ev.shot_body(
                    self.o,
                    dense(cut=16),
                    encoder,
                    checkpoint=lambda x: saved.append(copy.deepcopy(x)),
                )
        self.assertEqual(len(saved[-1]["rows"]), 3)
        self.assertIn("hist", saved[-1]["rows"][0])
        self.assertNotIn("vector", saved[-1]["rows"][0])

    def test_depth_normalized_blur_from_real_image_data_and_face_veto(self):
        people = [person(1, range(4), box=(0, 0, 50, 25))]
        people.extend((person(pid, range(4), box=(20, 0, 73, 96)) for pid in (2, 3, 4)))
        o = self.observation(people, n=4)
        image = np.zeros((96, 73, 3), dtype=np.uint8)
        (y, x) = np.indices((96, 73))
        image[12:] = np.repeat(
            ((x[12:] + y[12:]) % 2 * 255).astype("uint8")[:, :, None], 3, axis=2
        )
        d = dict(
            frames=[
                dict(frame=f, shape=[96, 73], pixel_change=0, faces=[])
                for f in (0, 2, 3)
            ]
        )
        with patch.object(
            ev, "read_frames", side_effect=lambda video, fs: {f: image for f in fs}
        ):
            depth = ev.depth_scan(o, d, dict(rows=[]))
            vetoed = ev.depth_scan(o, d, crop_for(people[0], px=14, det=0.7))
        self.assertEqual(len(depth), 1)
        self.assertEqual(depth[0]["pid"], 1)
        self.assertEqual(len(depth[0]["evidence"]), 3)
        self.assertTrue(
            all(
                (
                    r["ratio"] == 0 and r["main_sharpness"] > 0
                    for r in depth[0]["evidence"]
                )
            )
        )
        self.assertEqual(vetoed, [])
        result = refine_ownership(o, [], depth, 73)
        self.assertEqual(result["person_count"], 3)

    def test_actual_sequential_video_decoder_is_reused(self):
        import cv2

        video = self.root / "real.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (74, 96)
        )
        if not writer.isOpened():
            self.skipTest("MJPG writer unavailable")
        for f in range(5):
            writer.write(np.full((96, 74, 3), f * 30, dtype=np.uint8))
        writer.release()
        images = ev.read_frames(str(video), [1, 4])
        self.assertEqual(set(images), {1, 4})
        self.assertEqual(images[4].shape, (96, 74, 3))
        self.assertLess(abs(float(images[4].mean()) - 120), 3)

    def test_real_shot_scheduler_rejects_r6_only_spanning_owner(self):
        from evaluation import video as late_video_evidence

        o = self.observation([person(1, range(16)), person(2, range(16, 32))])
        o["base_actions"] = [
            dict(type="scene_cut_identity_change_actual_mask_recovery", new=2)
        ]
        runtime = SimpleNamespace(video_models=lambda: dict(det=Mock(), ada=Mock()))
        encoder = Mock()
        (source, out) = (self.source(o), self.root / "snapshot-model-run")
        d = dense(cut=16, change=35)
        with patch.object(late_video_evidence, "dense_faces", return_value=d):
            final = base.run(source, runtime, encoder, out)
        self.assertEqual(read(final / "observations.json")["person_count"], 1)
        self.assertEqual(read(out / "SHOT_BODY.json")["cuts"], [])
        encoder.embed.assert_not_called()
        encoder.embed.return_value = np.array(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        merged = read(out / "merged/observations.json")
        with patch.object(ev, "read_frames", side_effect=self.frames):
            wrong_snapshot = ev.shot_body(merged, d, encoder)
        self.assertEqual(len(wrong_snapshot["cuts"]), 1)
        self.assertEqual(
            base.refine_geometry(merged, dict(rows=[]), [], wrong_snapshot)["person_count"], 2
        )

    def test_run_real_cpu_evidence_and_automatic_handoff(self):
        from evaluation import video as late_video_evidence
        from evaluation.entities import pipeline as automatic

        (source, out) = (self.source(), self.root / "cpu-model-run")
        runtime = SimpleNamespace(video_models=lambda: dict(det=Mock(), ada=Mock()))
        encoder = Mock()
        with patch.object(late_video_evidence, "dense_faces", return_value=dense()):
            final = base.run(source, runtime, encoder, out)
        encoder.embed.assert_not_called()
        provider = Mock()
        provider.dense.return_value = dense()

        def semantic(o, targets, prompts, output):
            output.mkdir(parents=True, exist_ok=True)
            rows = []
            for f in sorted({f for fs in targets.values() for f in fs}):
                for prompt in prompts:
                    np.savez_compressed(
                        output / f"{f}_{prompt}.npz",
                        packed=np.zeros((0, 96, 10), "uint8"),
                        shape=[0, 96, 73],
                    )
                rows.append(dict(frame=f, parts={p: [] for p in prompts}))
            return dict(targets=targets, frames=rows)

        provider.semantic.side_effect = semantic
        receipt = automatic.run(
            final / "observations.json", None, self.root / "automatic", backend=provider
        )
        self.assertEqual(receipt["state"], "complete")
        self.assertEqual(receipt["count"], 1)
        self.assertTrue(
            (self.root / "automatic/final_regions/observations.json").exists()
        )


class LazyImportTests(unittest.TestCase):

    def test_import_does_not_load_gpu_or_video_libraries(self):
        code = "\nimport sys\nclass Block:\n    def find_spec(self, fullname, path=None, target=None):\n        if fullname.split('.')[0] in ('torch', 'cv2', 'scipy', 'onnxruntime', 'transformers'):\n            raise AssertionError('Heavy import: ' + fullname)\nsys.meta_path.insert(0, Block())\nfrom evaluation.detection import refinement\nassert refinement.cut_scan({'persons': []}, {'frames': []}) == []\n"
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
