import unittest
import json
import tempfile
import sys
from pathlib import Path
from evaluation.cli import read_manifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
from checklist import validate


class InputProtocol(unittest.TestCase):

    def test_order_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "inputs.json"
            row = dict(
                model="demo",
                sample_id="example",
                video="video.mp4",
                references=["b.png", "a.png"],
                prompt="@Image 2 waves.",
            )
            p.write_text(json.dumps(dict(schema="evaluation-input-v1", samples=[row])))
            result = read_manifest(p, require_files=False)[0]
            self.assertEqual(result["k"], 2)
            self.assertTrue(result["references"][0].endswith("b.png"))
            p.write_text(
                json.dumps(dict(schema="evaluation-input-v1", samples=[row, row]))
            )
            with self.assertRaises(ValueError):
                read_manifest(p, require_files=False)

    def test_prompt_index(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "inputs.json"
            p.write_text(
                json.dumps(
                    dict(
                        schema="evaluation-input-v1",
                        samples=[
                            dict(
                                model="m",
                                sample_id="a",
                                video="v",
                                references=["r"],
                                prompt="@Image 2 runs.",
                            )
                        ],
                    )
                )
            )
            with self.assertRaises(ValueError):
                read_manifest(p, require_files=False)

    def test_checklist(self):
        validate(
            {"Action": [{"person": "@Image 1", "actions": ["Waves."]}], "IF": []}, 1
        )
        with self.assertRaises(ValueError):
            validate({"Action": [{"person": "@Image 2", "actions": []}], "IF": []}, 1)
