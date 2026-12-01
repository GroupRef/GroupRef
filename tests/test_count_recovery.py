import unittest
from evaluation.entities.pipeline import reentry
from evaluation.entities.pipeline import short_nested
from evaluation.entities.pipeline import pair_scan
from evaluation.entities.pipeline import face_pairs


class Countfinal(unittest.TestCase):

    def example(self):
        return dict(
            person_count=2,
            persons=[
                dict(person_id=1, frames={"0": [0, 0, 20, 40]}),
                dict(person_id=2, frames={"2": [0, 0, 20, 40]}),
            ],
            candidate_region_index={"1/0": {"row": 0}, "2/2": {"row": 1}},
        )

    def test_reentry_and_repeated_candidate(self):
        original = self.example()
        e = dict(a=1, b=2, kind="reentry", face=0.7, gap=2)
        out = reentry(original, [e, e], {"frames": [dict(pixel_change=0)]})
        self.assertEqual(out["person_count"], 1)
        self.assertEqual(
            out["persons"][0]["frames"], {"0": [0, 0, 20, 40], "2": [0, 0, 20, 40]}
        )
        self.assertEqual(original["person_count"], 2)
        self.assertIn("2/0", out["candidate_region_index"])

    def test_shot_cut_forbids_merge(self):
        e = dict(a=1, b=2, kind="reentry", face=0.95, gap=2)
        self.assertEqual(
            reentry(self.example(), [e], {"frames": [dict(pixel_change=41)]})[
                "person_count"
            ],
            2,
        )

    def test_cooccurrence_forbids_merge(self):
        o = self.example()
        o["persons"][1]["frames"]["0"] = [30, 0, 50, 40]
        e = dict(a=1, b=2, kind="reentry", face=0.95, gap=2)
        self.assertEqual(reentry(o, [e], {"frames": []})["person_count"], 2)

    def test_missing_faces_do_not_delete(self):
        o = self.example()
        o["persons"][1]["frames"] = {str(i): [0, 0, 20, 40] for i in range(100)}
        self.assertEqual(short_nested(o, pair_scan(o), None)["person_count"], 2)
