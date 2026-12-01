import unittest
from evaluation.detection.canonical import materialize_union as materialize


class Conservation(unittest.TestCase):

    def base(self):
        entities = [
            dict(id=0, counted=True, observations=[0], secondary_observations=[]),
            dict(id=1, counted=True, observations=[1], secondary_observations=[]),
            dict(id=2, counted=False, observations=[], secondary_observations=[]),
        ]
        return dict(
            entities=entities,
            count=2,
            N_main=2,
            N_all=3,
            body_observation_to_entity={"0": 0, "1": 1},
            secondary_observation_to_entity={},
            face_node_to_entities={"f0": [0], "f1": [1]},
            scope=[dict(entity=e["id"], counted=e["counted"]) for e in entities],
        )

    def test_same_frame_union_is_forbidden(self):
        with self.assertRaises(AssertionError):
            materialize(
                self.base(),
                [dict(a=0, b=1, accepted=True)],
                {"0": {"frame": 2}, "1": {"frame": 2}},
            )

    def test_union_conserves_observations_and_empty_entities(self):
        base = self.base()
        result = materialize(
            base,
            [dict(a=0, b=1, accepted=True)],
            {"0": {"frame": 2}, "1": {"frame": 7}},
        )
        self.assertEqual(result["N_main"], 1)
        self.assertEqual([e["id"] for e in result["entities"]], [0, 2])
        self.assertEqual(result["entities"][0]["observations"], [0, 1])
        self.assertEqual(result["face_node_to_entities"], {"f0": [0], "f1": [0]})
        self.assertEqual(len(base["entities"]), 3)
