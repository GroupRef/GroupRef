import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from evaluation.regions import materialize


class AvailabilityExtraction(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"synthetic video fingerprint; decoding is injected")
        fingerprint = hashlib.sha256(self.video.read_bytes()).hexdigest()
        obs = dict(
            algorithm_version="final-regions",
            frame_count=2,
            person_count=1,
            shot_boundary_seeds=[],
            video_sha256=fingerprint,
            persons=[
                dict(
                    person_id=4,
                    role="main",
                    frames={"0": [0, 0, 4, 4], "1": [0, 0, 4, 4]},
                    box_contract="observed_detection",
                    native_region=False,
                )
            ],
        )
        proof = dict(
            reason="visible_region_null",
            person_id=4,
            frame=1,
            observation_id=21,
            box=[0, 0, 4, 4],
            source_ledger_sha256="a" * 64,
            source_video_sha256=fingerprint,
        )
        mask = np.ones((4, 4), dtype=bool)
        self.regions = self.root / "regions"
        materialize(
            obs,
            (4, 4),
            lambda pid, frame: (mask, (0, 0, 4, 4)) if frame == 0 else None,
            self.regions,
            unavailable_regions={"4/1": proof},
        )
        self.sample = dict(video=str(self.video), references=["unused.jpg"])

    def test_success_receipt_discloses_proven_unavailable_evidence(self):
        from evaluation.measurements.video_features import extract

        result = dict(protocol="groupref-v1", count=1, k=1)
        with patch(
            "evaluation.measurements.garment.extract_references",
            return_value=np.zeros((1, 512)),
        ), patch(
            "evaluation.measurements.video_features.extract_video"
        ) as video_features, patch(
            "evaluation.measurements.quality.extract_quality",
            return_value={"raw": {"MUSIQ": 70.0, "AesCrop": 5.0}},
        ), patch(
            "evaluation.metrics.score_features", return_value=result
        ):
            output = self.root / "scored"
            self.assertEqual(
                extract(
                    self.sample,
                    self.regions,
                    None,
                    output,
                    self.root / "cache",
                    runtime=object(),
                ),
                result,
            )
            self.assertEqual(video_features.call_count, 1)
        availability = json.loads((output / "region_availability.json").read_text())
        self.assertEqual(availability["observed_frames"], 2)
        self.assertEqual(availability["measured_regions"], 1)
        self.assertEqual(availability["proven_unavailable_regions"], 1)
        self.assertEqual(availability["unavailable"]["4/1"]["observation_id"], 21)
        self.assertTrue((output / "COMPLETE.json").is_file())

    def test_different_video_rejected_before_feature_inference(self):
        from evaluation.measurements.video_features import extract

        self.video.write_bytes(b"a different video")
        with patch("evaluation.measurements.garment.extract_references") as references:
            with self.assertRaisesRegex(ValueError, "different video"):
                extract(
                    self.sample,
                    self.regions,
                    None,
                    self.root / "scored",
                    self.root / "cache",
                    runtime=object(),
                )
            references.assert_not_called()
        self.assertFalse((self.root / "scored").exists())
