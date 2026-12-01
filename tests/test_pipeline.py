import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from evaluation.pipeline import run
from evaluation.pipeline import read
from evaluation.pipeline import save
from evaluation.pipeline import digest
from evaluation.pipeline import Models

CHECKLIST = dict(
    Action=[dict(person="@Image 1", actions=["Waves."])], IF=["It is daytime."]
)
SEVEN = dict(
    protocol="groupref-v1",
    count=1,
    k=1,
    person_for_ref=[1],
    Face=dict(conditional=0.8, per_reference=[0.8]),
    Garment=dict(conditional=0.6, per_reference=[0.6]),
    IDCov=1.0,
    Count=dict(relative_error=0.0),
    TempID=dict(person_equal_conditional=0.9),
    IQ=70.0,
    Aes=6.0,
)


class Backend:

    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure

    def mark(self, name, output):
        self.calls.append(name)
        Path(output).mkdir(parents=True, exist_ok=True)
        save(Path(output) / "evidence.json", dict(stage=name))
        if self.failure == name:
            raise RuntimeError("injected failure")

    def raw(self, video, output):
        self.mark("raw", output)
        return str(output)

    def base(self, source, output):
        self.mark("base", output)
        return str(output)

    def count(self, source, output):
        self.mark("count", output)
        regions = output / "final_regions"
        save(
            regions / "observations.json",
            dict(
                algorithm_version="final-regions",
                shot_boundary_seeds=[],
                persons=[dict(person_id=1, frames={"0": [0, 0, 2, 2]})],
            ),
        )
        return dict(state="complete", final_regions=str(regions))

    def seven(self, sample, regions, output, cache):
        self.mark("seven", output)
        return copy.deepcopy(SEVEN)

    def checklist(self, sample, output):
        self.mark("checklist", output)
        return copy.deepcopy(CHECKLIST)

    def prepare(self, sample, observations, metrics, checklist, font, output):
        self.mark("prepare", output)
        save(output / "checklist.json", checklist)
        return dict(image_count=16)

    def judge(self, prepared, output):
        self.mark("judge", output)
        return dict(
            Action=dict(score=4.0, coverage=1.0), Other=dict(score=3.0, coverage=1.0)
        )


class Pipeline(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("video.mp4", "ref.jpg", "font.ttf", "models.json"):
            (self.root / name).write_bytes(b"isolated injected fixture")
        self.manifest = self.root / "inputs.json"
        self.models = self.root / "models.json"
        self.font = self.root / "font.ttf"
        self.out = self.root / "output"
        self.sample = dict(
            model="example",
            sample_id="clip",
            video="video.mp4",
            references=["ref.jpg"],
            prompt="@Image 1 waves.",
        )
        self.manifest.write_text(
            json.dumps(dict(schema="evaluation-input-v1", samples=[self.sample]))
        )

    def run_pipeline(self, backend, **kwargs):
        return run(
            self.manifest,
            self.models,
            self.out,
            font=self.font,
            backend=backend,
            **kwargs
        )

    def test_nine_chain_and_aggregation(self):
        backend = Backend()
        result = self.run_pipeline(backend, allow_api=True)
        self.assertEqual(
            backend.calls,
            ["raw", "base", "count", "seven", "checklist", "prepare", "judge"],
        )
        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["nine_metrics_complete"])
        self.assertFalse(result["fresh_evidence"])
        self.assertFalse(result["full_raw_video_pipeline"])
        self.assertEqual(result["records"][0]["Action"], 15)
        self.assertEqual(result["records"][0]["Other"], 5)
        self.assertAlmostEqual(result["aggregate"][0]["Total"], 77.4)
        self.assertEqual(read(self.out / "COMPLETE.json"), result)

    def test_no_implicit_api_or_output(self):
        backend = Backend()
        with self.assertRaisesRegex(ValueError, "allow-api"):
            self.run_pipeline(backend)
        self.assertFalse(self.out.exists())
        self.assertEqual(backend.calls, [])

    def test_wrong_count_cannot_reach_vlm(self):
        backend = Backend()
        original = backend.seven

        def wrong(*args):
            value = original(*args)
            value["count"] = 9
            return value

        backend.seven = wrong
        with self.assertRaisesRegex(ValueError, "final entities"):
            self.run_pipeline(backend, allow_api=True)
        self.assertNotIn("checklist", backend.calls)
        self.assertFalse((self.out / "COMPLETE.json").exists())

    def test_prepare_without_checklist_never_calls_api(self):
        backend = Backend()
        result = self.run_pipeline(backend, prepare_only=True)
        self.assertEqual(backend.calls, ["raw", "base", "count", "seven"])
        self.assertFalse(result["nine_metrics_complete"])
        self.assertEqual(result["cases"][0]["state"], "awaiting_checklist")
        self.assertFalse((self.out / "COMPLETE.json").exists())
        resumed = Backend()
        result = self.run_pipeline(resumed, allow_api=True, resume=True)
        self.assertEqual(resumed.calls, ["checklist", "prepare", "judge"])
        self.assertTrue(result["nine_metrics_complete"])

    def test_supplied_checklist_prepares_without_api(self):
        save(self.root / "checklist.json", CHECKLIST)
        self.sample["checklist"] = "checklist.json"
        save(self.manifest, dict(schema="evaluation-input-v1", samples=[self.sample]))
        backend = Backend()
        result = self.run_pipeline(backend, prepare_only=True)
        self.assertEqual(backend.calls[-1], "prepare")
        self.assertNotIn("checklist", backend.calls)
        self.assertNotIn("judge", backend.calls)
        self.assertEqual(result["cases"][0]["state"], "prepared")

    def test_complete_resume_reuses_artifacts(self):
        self.run_pipeline(Backend(), allow_api=True)
        backend = Backend()
        self.run_pipeline(backend, allow_api=True, resume=True)
        self.assertEqual(backend.calls, [])

    def test_resume_rejects_copied_output_instead_of_following_old_paths(self):
        import shutil

        self.run_pipeline(Backend(), prepare_only=True)
        copied = self.root / "copied"
        shutil.copytree(self.out, copied)
        self.out = copied
        with self.assertRaisesRegex(ValueError, "output location"):
            self.run_pipeline(Backend(), resume=True, allow_api=True)
        self.assertFalse((copied / "COMPLETE.json").exists())

    def test_checklist_is_reused_after_revoking_api_permission(self):
        self.run_pipeline(Backend(), allow_api=True, prepare_only=True)
        backend = Backend()
        result = self.run_pipeline(backend, prepare_only=True, resume=True)
        self.assertEqual(backend.calls, [])
        self.assertEqual(result["cases"][0]["state"], "prepared")

    def test_complete_cannot_be_downgraded_to_prepared(self):
        self.run_pipeline(Backend(), allow_api=True)
        status = read(self.out / "STATUS.json")
        with self.assertRaisesRegex(ValueError, "already complete"):
            self.run_pipeline(Backend(), resume=True, prepare_only=True)
        self.assertEqual(read(self.out / "STATUS.json"), status)
        self.assertTrue((self.out / "COMPLETE.json").is_file())

    def test_concurrent_resume_cannot_modify_active_run(self):
        import fcntl

        self.run_pipeline(Backend(), prepare_only=True)
        previous = read(self.out / "STATUS.json")
        with (self.out / "RUN.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "already running"):
                self.run_pipeline(Backend(), resume=True, allow_api=True)
        self.assertEqual(read(self.out / "STATUS.json"), previous)
        self.assertFalse((self.out / "FAILED.json").exists())
        self.run_pipeline(Backend(), resume=True, allow_api=True)
        self.assertTrue((self.out / "COMPLETE.json").is_file())

    def test_modified_inputs_and_artifacts_reject_resume(self):
        self.run_pipeline(Backend(), prepare_only=True)
        (self.root / "video.mp4").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inputs"):
            self.run_pipeline(Backend(), allow_api=True, resume=True)
        (self.root / "video.mp4").write_bytes(b"isolated injected fixture")
        save(self.out / "example/clip/raw/evidence.json", dict(stage="tampered"))
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            self.run_pipeline(Backend(), allow_api=True, resume=True)

    def test_existing_directory_not_overwritten(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_pipeline(Backend(), prepare_only=True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_failed_gpu_stage_retries_in_new_directory(self):
        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.run_pipeline(Backend("base"), prepare_only=True)
        self.assertEqual(read(self.out / "FAILED.json")["stage"], "base_refinement")
        backend = Backend()
        self.run_pipeline(backend, prepare_only=True, resume=True)
        self.assertNotIn("raw", backend.calls)
        self.assertTrue(
            (self.out / "example/clip/base_refinement/evidence.json").is_file()
        )
        self.assertTrue(
            (self.out / "example/clip/base_refinement_2/evidence.json").is_file()
        )
        self.assertFalse((self.out / "FAILED.json").exists())
        self.assertEqual(len(list((self.out / "history").glob("FAILED.*.json"))), 1)

    def test_failed_checklist_never_retries(self):
        with self.assertRaises(RuntimeError):
            self.run_pipeline(Backend("checklist"), allow_api=True)
        backend = Backend()
        with self.assertRaisesRegex(RuntimeError, "already reserved"):
            self.run_pipeline(backend, allow_api=True, resume=True)
        self.assertNotIn("checklist", backend.calls)
        self.assertFalse((self.out / "COMPLETE.json").exists())

    def test_null_measurements_are_not_zero_filled(self):
        backend = Backend()
        original = backend.judge

        def unknown(prepared, output):
            value = original(prepared, output)
            value["Action"]["score"] = None
            value["Action"]["coverage"] = 0.0
            return value

        backend.judge = unknown
        result = self.run_pipeline(backend, allow_api=True)
        self.assertIsNone(result["aggregate"][0]["Action"])
        self.assertIsNone(result["aggregate"][0]["Total"])
        self.assertEqual(result["aggregate"][0]["Action_n"], 0)

    def test_cli_run_forwards_options(self):
        import sys
        from contextlib import redirect_stdout
        import io
        from evaluation.cli import main

        argv = [
            "groupref-eval",
            "run",
            str(self.manifest),
            "--models",
            str(self.models),
            "--font",
            str(self.font),
            "--output",
            str(self.out),
            "--prepare-only",
            "--resume",
            "--device",
            "cuda:2",
        ]
        with patch.object(sys, "argv", argv), patch(
            "evaluation.pipeline.run", return_value={}
        ) as mocked:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
        mocked.assert_called_once_with(
            self.manifest,
            self.models,
            self.out,
            font=self.font,
            device="cuda:2",
            allow_api=False,
            prepare_only=True,
            resume=True,
        )


class JointJudge(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        from PIL import Image

        image = self.prepared / "frame.jpg"
        Image.new("RGB", (32, 32), "white").save(image)
        frames = [
            dict(
                frame=f,
                seconds=f / 10,
                path=str(image),
                sent_sha256=digest(image),
                boxes=[dict(reference=1)],
            )
            for f in range(16)
        ]
        save(self.prepared / "evidence.json", dict(k=1, frames=frames))
        save(self.prepared / "checklist.json", CHECKLIST)

    def test_actual_joint_schema_aggregation_and_single_call(self):
        from vlm.judging import score_joint
        from vlm.judging import engine

        calls = []

        def chat(model, messages, **kwargs):
            calls.append(messages)
            value = dict(
                ratings=[
                    dict(
                        id=name,
                        score=score,
                        observed="Visible in frame.",
                        missing="Nothing missing.",
                        evidence_frames=[0],
                    )
                    for (name, score) in [("A1.1", 4), ("I1", 3)]
                ]
            )
            text = json.dumps(value)
            save(kwargs["record_dir"] / "http_1_request.json", dict(model=model))
            save(
                kwargs["record_dir"] / "http_1_response.json",
                dict(choices=[dict(message=dict(content=text))]),
            )
            return (text, 0, "injected")

        with patch.object(engine.client, "chat", side_effect=chat):
            models = object.__new__(Models)
            result = models.judge(self.prepared, self.root / "judgment")
            replay = models.judge(self.prepared, self.root / "judgment")
        self.assertEqual(result, replay)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            sum((p["type"] == "image_url" for p in calls[0][1]["content"])), 16
        )
        self.assertEqual(result["Action"]["score"], 4)
        self.assertEqual(result["Other"]["score"], 3)

    def test_failed_http_cannot_be_retried(self):
        from vlm.judging import engine

        with patch.object(
            engine.client, "chat", side_effect=RuntimeError("offline")
        ) as chat:
            models = object.__new__(Models)
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "technical failure"):
                    models.judge(self.prepared, self.root / "judgment")
        self.assertEqual(chat.call_count, 1)

    def test_atomic_reservation_survives_stale_existence_check(self):
        from vlm.judging import engine

        original = Path.exists
        reserved = self.root / "judgment/Combined/request/reserved.json"

        def stale(path):
            return False if path == reserved else original(path)

        with patch.object(Path, "exists", stale), patch.object(
            engine.client, "chat", side_effect=RuntimeError("offline")
        ) as chat:
            models = object.__new__(Models)
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "technical failure"):
                    models.judge(self.prepared, self.root / "judgment")
        self.assertEqual(chat.call_count, 1)

    def test_actual_video_preparation_has_sixteen_hashed_marked_frames(self):
        import importlib.util

        if importlib.util.find_spec("cv2") is None:
            self.skipTest("OpenCV is required for actual video preparation")
        import cv2
        import numpy as np
        from PIL import ImageFont

        font = ImageFont.truetype("DejaVuSans.ttf", 18).path
        video = self.root / "short.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (96, 64)
        )
        self.assertTrue(writer.isOpened())
        for value in (30, 180):
            writer.write(np.full((64, 96, 3), value, dtype=np.uint8))
        writer.release()
        sample = dict(
            sample_id="short",
            model="test",
            video=str(video),
            references=["unused-reference.jpg"],
            prompt="@Image 1 waves.",
        )
        observations = dict(
            algorithm_version="final-regions",
            frame_count=2,
            persons=[
                dict(person_id=1, frames={"0": [8, 8, 64, 60], "1": [8, 8, 64, 60]})
            ],
        )
        models = object.__new__(Models)
        result = models.prepare(
            sample, observations, SEVEN, CHECKLIST, font, self.root / "actual_prepared"
        )
        self.assertEqual(result["image_count"], 16)
        self.assertEqual(result["reference_image_count"], 0)
        self.assertEqual([f["frame"] for f in result["frames"]], list(range(16)))
        for row in result["frames"]:
            self.assertEqual(row["sent_sha256"], digest(row["path"]))
            self.assertEqual(row["boxes"][0]["reference"], 1)
