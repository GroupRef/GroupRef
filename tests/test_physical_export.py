import copy
import unittest
from evaluation.detection.observations import physical_export_export as export


class PhysicalExportTests(unittest.TestCase):

    def fixture(self):
        result = dict(
            video_sha256="video",
            count=1,
            N_main=1,
            entities=[dict(id=4, counted=True)],
            body_observation_to_entity={"a": 4, "b": 4, "alias": 4},
            batch_receipt={"source_frame_count": 8},
        )
        rows = []
        for name, role, conf, frame in [
            ("a", "primary", 0.6, 1),
            ("b", "secondary", 0.9, 1),
            ("alias", "primary", 1, 7),
        ]:
            rows.append(
                dict(
                    id=name,
                    role=role,
                    confidence=conf,
                    frame=frame,
                    source_id=name,
                    source_pid=4,
                    box=[1, 2, 3, 4],
                    current_assignment={"entity": 4},
                )
            )
        ledger = dict(
            video="input.mp4",
            video_sha256="video",
            canonical_observation_ids=["a", "b"],
            observations=rows,
        )
        return (result, ledger)

    def test_only_actual_canonical_frames_primary_precedes_confidence(self):
        (result, ledger) = self.fixture()
        before = copy.deepcopy(ledger)
        output = export(result, ledger)
        self.assertEqual(output["persons"][0]["observation_ids"], {"1": "a"})
        self.assertEqual(output["frame_count"], 8)
        self.assertEqual(output["interpolated_frames"], 0)
        self.assertEqual(ledger, before)

    def test_missing_counted_entity_is_an_error(self):
        (result, ledger) = self.fixture()
        ledger["canonical_observation_ids"] = []
        with self.assertRaisesRegex(ValueError, "no canonical"):
            export(result, ledger)

    def test_stale_assignment_is_an_error(self):
        (result, ledger) = self.fixture()
        ledger["observations"][0]["current_assignment"]["entity"] = 5
        with self.assertRaisesRegex(ValueError, "Stale"):
            export(result, ledger)
