import unittest
from dataclasses import replace

import cv2
import numpy as np

from head_detector import HeadCandidate, locate_head, motion_seeds, recover_heads
from line_detector import CornerDetector


def shuttle_mask():
    mask = np.zeros((48, 68), np.uint8)
    cv2.circle(mask, (12, 24), 8, 255, -1)
    cv2.fillConvexPoly(mask, np.array([[18, 20], [60, 8], [60, 40], [18, 28]]), 255)
    return mask


class HeadShapeTests(unittest.TestCase):
    def test_narrow_round_end_localized(self):
        result = locate_head(shuttle_mask())
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(np.array(result[0]) - [12, 24]), 5)

    def test_rotations_and_mirroring(self):
        mask = shuttle_mask()
        for name, transformed, expected in (
                ("mirror", cv2.flip(mask, 1), [55, 24]),
                ("clockwise", cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE), [23, 12]),
                ("counterclockwise", cv2.rotate(mask, cv2.ROTATE_90_COUNTERCLOCKWISE), [24, 55])):
            with self.subTest(name=name):
                result = locate_head(transformed)
                self.assertIsNotNone(result)
                self.assertLess(np.linalg.norm(np.array(result[0]) - expected), 5)

    def test_symmetric_shapes_and_tiny_targets_are_uncertain(self):
        circle = np.zeros((48, 68), np.uint8)
        cv2.circle(circle, (34, 24), 12, 255, -1)
        rectangle = np.zeros_like(circle)
        cv2.rectangle(rectangle, (5, 15), (60, 30), 255, -1)
        tiny = cv2.resize(shuttle_mask(), (17, 12), interpolation=cv2.INTER_NEAREST)
        for mask in (circle, rectangle, tiny):
            self.assertIsNone(locate_head(mask))

    def test_pointed_tip_is_not_automatically_a_head(self):
        mask = np.zeros((60, 100), np.uint8)
        cv2.fillConvexPoly(mask, np.array([[5, 30], [90, 5], [90, 55]]), 255)
        self.assertIsNone(locate_head(mask))

    def test_recover_dimmer_head_from_raw_image_not_bright_mask(self):
        background = np.full((160, 220), 40, np.uint8)
        gray = background.copy()
        mask = shuttle_mask()
        crop = gray[50:98, 60:128]
        crop[mask > 0] = 140
        crop[:, 30:][mask[:, 30:] > 0] = 240
        seeds = [(100, 95, 65, 20, 20, 105, 75)]
        heads = recover_heads(gray, background, seeds, 15)
        self.assertEqual(len(heads), 1)
        self.assertLess(np.linalg.norm(np.array(heads[0].point) - [72, 74]), 5)
        self.assertLess(gray[int(heads[0].point[1]), int(heads[0].point[0])], 170)

    def test_clipped_or_merged_large_foreground_is_rejected(self):
        background = np.full((160, 220), 40, np.uint8)
        gray = np.full_like(background, 180)
        self.assertEqual(recover_heads(gray, background, [(100, 95, 65, 20, 20, 105, 75)], 15), [])

    def test_thin_motion_sliver_can_seed_a_complete_shuttle(self):
        background = np.full((160, 220), 40, np.uint8)
        first, second = background.copy(), background.copy()
        mask = shuttle_mask()
        first[50:98, 60:128][mask > 0] = 240
        second[50:98, 63:131][mask > 0] = 240
        difference = cv2.threshold(cv2.absdiff(first, second), 15, 255, cv2.THRESH_BINARY)[1]
        bright = cv2.threshold(second, 100, 255, cv2.THRESH_BINARY)[1]
        seeds = motion_seeds(cv2.bitwise_and(difference, bright), 3, 500)
        self.assertTrue(seeds)
        self.assertEqual(len(recover_heads(second, background, seeds, 15)), 1)


class HeadTrackTests(unittest.TestCase):
    def setUp(self):
        self.detector = CornerDetector()
        self.detector.lines = np.array([[[100, 0], [100, 200]], [[0, 180], [200, 180]]], float)

    @staticmethod
    def candidate(x, direction=(-1.0, 0.0)):
        # Body box center remains to the right of the head.
        return HeadCandidate(600, (int(x) - 8, 60, 60, 40), (float(x), 80.0), direction, 16, 0.4)

    def test_head_crossing_not_box_center(self):
        for index, x in enumerate((60, 70, 80, 90)):
            self.detector._track([self.candidate(x)], index * 0.03)
        self.assertEqual(self.detector.event_count, 0)  # Box centers already crossed x=100.
        self.detector._track([self.candidate(110)], 0.12)
        self.assertEqual(self.detector.event_count, 1)
        self.assertEqual(self.detector.events[0]["kind"], "head-candidate image-plane crossing")

    def test_uncertainty_clears_anchor_and_requires_reconfirmation(self):
        for index, x in enumerate((70, 80, 90)):
            self.detector._track([self.candidate(x)], index * 0.03)
        self.detector._track([], 0.09)
        self.assertIsNone(self.detector.head_point)
        self.assertEqual(self.detector.side_points, [None, None])
        for index, x in enumerate((110, 120, 130)):
            self.detector._track([self.candidate(x)], 0.12 + index * 0.03)
        self.assertEqual(self.detector.event_count, 0)

    def test_orientation_flip_and_scale_jump_reset_identity(self):
        for changed in (self.candidate(110, direction=(1.0, 0.0)),
                        replace(self.candidate(110), width=50)):
            self.setUp()
            for index, x in enumerate((70, 80, 90)):
                self.detector._track([self.candidate(x)], index * 0.03)
            self.detector._track([changed], 0.09)
            self.assertEqual(self.detector.event_count, 0)
            self.assertEqual(self.detector.track_hits, 1)

    def test_round_bright_target_never_falls_back_to_box_center(self):
        detector = self.detector
        blank = np.full((240, 320), 40, np.uint8)
        for _ in range(detector.background_warmup):
            detector.process(blank)
        for x in (70, 80, 90, 100, 110, 120):
            frame = blank.copy()
            cv2.circle(frame, (x, 80), 7, 240, -1)
            detector.process(frame)
        self.assertEqual(detector.event_count, 0)
        self.assertEqual(detector.status()["head_state"], "uncertain")

    def test_multiple_initial_heads_do_not_choose_arbitrarily(self):
        self.detector._track([self.candidate(90), self.candidate(110)], 0)
        self.assertIsNone(self.detector.head_point)
        self.assertEqual(self.detector.event_count, 0)

    def test_background_warmup_never_reports_a_head(self):
        detector = CornerDetector(max_area=3000)
        frame = np.full((240, 320), 40, np.uint8)
        frame[50:98, 60:128][shuttle_mask() > 0] = 240
        for _ in range(detector.background_warmup - 1):
            detector.process(frame)
        self.assertEqual(detector.status()["head_state"], "warming")
        self.assertIsNone(detector.head_point)
        self.assertEqual(detector.event_count, 0)

    def test_multiple_nearby_matches_are_uncertain(self):
        for index, x in enumerate((70, 80, 90)):
            self.detector._track([self.candidate(x)], index * 0.03)
        self.detector._track([self.candidate(101), self.candidate(103)], 0.09)
        self.assertIsNone(self.detector.head_point)
        self.assertEqual(self.detector.event_count, 0)


if __name__ == "__main__":
    unittest.main()
