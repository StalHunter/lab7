import unittest

from geometry import bbox_area, bbox_contains, bbox_intersection_area, clip_bbox


class GeometryTests(unittest.TestCase):
    def test_clip_bbox_sorts_and_clips_coordinates(self):
        self.assertEqual(
            clip_bbox([12, 8, -2, -3], (0, 0, 10, 10)),
            (0.0, 0.0, 10.0, 8.0),
        )

    def test_clip_bbox_rejects_non_finite_and_degenerate_boxes(self):
        self.assertIsNone(clip_bbox([0, 0, float("nan"), 1], (0, 0, 10, 10)))
        self.assertIsNone(clip_bbox([0, 0, 0.01, 1], (0, 0, 10, 10)))

    def test_intersection_and_area(self):
        self.assertEqual(bbox_area((1, 2, 5, 6)), 16)
        self.assertEqual(
            bbox_intersection_area((0, 0, 4, 4), (2, 1, 5, 3)),
            4,
        )
        self.assertEqual(
            bbox_intersection_area((0, 0, 1, 1), (2, 2, 3, 3)),
            0,
        )

    def test_contains_bbox_respects_tolerance(self):
        outer = (0, 0, 10, 10)
        inner = (-0.25, 1, 9.5, 10)

        self.assertFalse(bbox_contains(outer, inner))
        self.assertTrue(bbox_contains(outer, inner, tolerance=0.5))


if __name__ == "__main__":
    unittest.main()
