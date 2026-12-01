import json
import unittest
from pathlib import Path
from vlm.checklist import convert
from vlm.checklist import validate
from vlm.runner.protocol import targets
from vlm.runner.protocol import validate_output
from evaluation.pipeline import metric_record


class GraphProtocol(unittest.TestCase):

    def test_context_does_not_add_scoring_items(self):
        graph = {
            "Action": [
                {
                    "person": "@Image 1",
                    "actions": [{"id": "A1_1", "text": "Claps.", "evidence": "x"}],
                },
                {
                    "person": "@Image 2",
                    "actions": [{"id": "A2_1", "text": "Waves.", "evidence": "y"}],
                },
            ],
            "IF": [{"text": "@Image 1 is beside @Image 2.", "evidence": "z"}],
            "Relations": [
                {"type": "overlap", "groups": [["A1_1"], ["A2_1"]], "evidence": "xyz"}
            ],
            "Review": [],
        }
        g = convert(graph)
        v = g["checklist"]
        v.update(
            {k: g[k] for k in ("temporal_context", "unresolved", "id_map", "protocol")}
        )
        validate(v, 2)
        self.assertEqual(len(v["IF"]), 1)
        self.assertEqual(g["id_map"]["A1_1"], "A1.1")
        self.assertEqual(len(g["temporal_context"]), 1)
        self.assertEqual(
            targets(
                {
                    "person": "@Image 1",
                    "text": "Claps.",
                    "context_references": ["@Image 2"],
                }
            ),
            {1, 2},
        )

    def test_reference_ranges_include_interior_people(self):
        for text in (
            "@Image 1-@Image 5",
            "@Image 1-5",
            "@Image 1–@Image 5",
            "@Image 1 to @Image 5",
        ):
            with self.subTest(text=text):
                self.assertEqual(targets({"text": text}), {1, 2, 3, 4, 5})

    def test_reference_range_cannot_accept_unbound_interior_people(self):
        item = {"id": "I1", "text": "@Image 1-@Image 5 stand beside the table."}
        evidence = {
            "frames": [{"frame": 0, "boxes": [{"reference": 1}, {"reference": 5}]}]
        }
        result = {
            "ratings": [
                {
                    "id": "I1",
                    "score": 5,
                    "observed": "The endpoints are visible.",
                    "missing": "Interior identities are unresolved.",
                    "evidence_frames": [0],
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "required target bindings"):
            validate_output(result, [item], "IF", evidence)
        result["ratings"][0]["score"] = None
        validate_output(result, [item], "IF", evidence)

    def test_explicit_reference_list_keeps_unmentioned_people_excluded(self):
        self.assertEqual(
            targets(
                {
                    "person": "@Image 1",
                    "text": "Passes to @Image 5.",
                    "context_references": ["@Image 3"],
                }
            ),
            {1, 3, 5},
        )

    def test_reversed_reference_range_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "reference range"):
            targets({"text": "@Image 5-@Image 1 stand together."})

    def test_total_contributions_use_frozen_formula(self):
        seven = {
            "protocol": "groupref-v1",
            "Face": {"conditional": 0.5},
            "Garment": {"conditional": 0.6},
            "IDCov": 0.8,
            "Count": {"relative_error": 0.1},
            "TempID": {"person_equal_conditional": 0.7},
            "IQ": 70,
            "Aes": 5,
        }
        j = {
            "Action": {"score": 4, "coverage": 0.8},
            "Other": {"score": 5, "coverage": 0.5},
        }
        r = metric_record({"model": "m", "sample_id": "s"}, seven, j)
        self.assertAlmostEqual(r["Action"], 12)
        self.assertAlmostEqual(r["Other"], 5)
