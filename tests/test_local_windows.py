import unittest
from evaluation.detection.local_ownership_ops.sam_probes import windows


class LocalWindowTests(unittest.TestCase):

    def test_complete_pairs_only_bounded_contiguous_windows(self):
        counts = {0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 3, 7: 2, 8: 1}
        plan = {"tasks": [{"frame": f} for (f, n) in counts.items() for _ in range(n)]}
        (groups, unresolved) = windows(plan)
        self.assertEqual(groups, [[0, 1, 2, 3], [4], [7]])
        self.assertEqual(
            {r["frame"]: r["candidates"] for r in unresolved}, {5: 3, 8: 1}
        )
        self.assertEqual(len(plan["tasks"]), 16)
