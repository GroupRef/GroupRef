import unittest
import numpy as np
from evaluation.metrics import assign
from evaluation.metrics import temporal
from evaluation.metrics import aggregate


class Metrics(unittest.TestCase):

    def test_assignment_missing_and_exclusive(self):
        face = np.array([[0.9, np.nan], [0.8, np.nan]])
        cloth = np.array([[np.nan, 0.2], [np.nan, 0.9]])
        (mapping, _) = assign(face, cloth)
        self.assertEqual(mapping, [0, 1])
        self.assertEqual(
            assign(np.full((1, 2), np.nan), np.full((1, 2), np.nan))[0], [-1, -1]
        )

    def test_temporal_and_missing(self):
        rows = np.array([[0, t, 0, 30, 0.9, 1, 0] for t in [0, 50, 100]], dtype=float)
        self.assertAlmostEqual(temporal(rows, 101, 0.2)["value"], 1)
        self.assertIsNone(temporal(rows[:2], 101, 0.2)["value"])

    def test_denominators(self):
        r = aggregate(
            [
                dict(model="a", Face=0.4, CountErr=0),
                dict(model="a", Face=None, CountErr=1),
            ]
        )[0]
        self.assertEqual(r["Face_n"], 1)
        self.assertAlmostEqual(r["Count"], 2 / 3)
        self.assertIsNone(r["Total"])

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            aggregate([dict(model="a", Face=float("nan"))])
