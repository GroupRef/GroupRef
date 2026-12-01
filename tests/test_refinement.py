import unittest
import copy
from evaluation.detection.refinement import refine_ownership


class Refinement(unittest.TestCase):

    def test_proven_alias_preserves_input_and_evidence(self):
        obs = dict(
            persons=[
                dict(
                    person_id=0, region_kind="legacy_ledger", frames={"0": [0, 0, 2, 3]}
                ),
                dict(
                    person_id=1,
                    region_kind="fresh_sam31_track",
                    frames={"0": [0, 0, 2, 3]},
                ),
            ],
            candidate_region_index={},
            person_count=2,
        )
        saved = copy.deepcopy(obs)
        ev = dict(
            source=0, target=1, shared=True, median_coverage=0.6, median_purity=0.8
        )
        out = refine_ownership(obs, [ev], [], 100)
        self.assertEqual(obs, saved)
        self.assertEqual(out["person_count"], 1)
        self.assertEqual(out["baseline_actions"][0]["evidence"], ev)
        obs["candidate_region_index"]["0/0"] = {"row": 0}
        self.assertEqual(refine_ownership(obs, [ev], [], 100)["person_count"], 2)
