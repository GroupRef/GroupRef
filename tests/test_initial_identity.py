import unittest
import numpy as np
from evaluation.detection.face_tracking import pool_tracks


class InitialEvidenceTests(unittest.TestCase):

    def test_unmeasurable_tracks_are_retained_without_invented_vectors(self):

        class Encoder:

            def embed(self, *args):
                raise AssertionError("Insufficient faces must not be encoded")

        people = [
            dict(person_id=7, pose_ids=[3], frames={"0": [0, 0, 10, 20]}),
            dict(person_id=9, pose_ids=[5], frames={"0": [20, 0, 30, 20]}),
        ]
        (queries, frames, slots, log) = pool_tracks(
            dict(persons=people), {7: [], 9: []}, Encoder()
        )
        self.assertEqual(queries.shape, (0, 512))
        self.assertEqual(frames.shape, (0, 517))
        self.assertEqual([s["tids"] for s in slots], [[7], [9]])
        self.assertTrue(all((s["q_index"] is None for s in slots)))
        self.assertEqual(log, {"7": [], "9": []})

    def test_sparse_person_ids_do_not_change_query_indices(self):

        class Encoder:

            def embed(self, images, points):
                vector = np.zeros((len(images), 512), np.float32)
                vector[:, 0] = 1
                return vector

        people = [
            dict(
                person_id=17,
                pose_ids=[3],
                frames={str(i): [0, 0, 10, 20] for i in range(3)},
            )
        ]
        faces = {
            17: [
                dict(frame=i, px=30.0, det=0.9, x_center=5.0, aligned=None, kps=None)
                for i in range(3)
            ]
        }
        (queries, frames, slots, _) = pool_tracks(
            dict(persons=people), faces, Encoder()
        )
        self.assertEqual(slots[0]["q_index"], 0)
        self.assertEqual(slots[0]["tids"], [17])
        np.testing.assert_array_equal(frames[:, 0], [0, 0, 0])
        self.assertEqual(queries.shape, (1, 512))
