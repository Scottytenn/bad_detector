import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from line_detector import CornerDetector, detect_corner, signed_distance
from line_server import create_line_app
from head_detector import HeadCandidate
from test_head_detector import shuttle_mask


def corner_frame():
    image = np.full((480, 640), 45, np.uint8)
    cv2.line(image, (320, 410), (25, 250), 230, 12)
    cv2.line(image, (320, 410), (610, 240), 230, 12)
    cv2.line(image, (150, 40), (450, 90), 255, 16)  # Ceiling light, outside the floor ROI.
    return image


class GeometryTests(unittest.TestCase):
    def test_corner_detection_and_no_parallel_duplicate(self):
        lines, mask = detect_corner(corner_frame())
        self.assertIsNotNone(lines)
        self.assertEqual(mask[:216].max(), 0)
        for line in lines:
            self.assertLess(np.linalg.norm(line[0] - [320, 410]), 20)
        self.assertLess(lines[0, 1, 0], 100)
        self.assertGreater(lines[1, 1, 0], 550)

    def test_single_white_stripe_is_not_two_lines(self):
        image = np.full((480, 640), 45, np.uint8)
        cv2.line(image, (40, 400), (580, 240), 240, 16)
        self.assertIsNone(detect_corner(image)[0])

    def test_corner_detection_at_1280_by_720(self):
        image = cv2.resize(corner_frame(), (1280, 720))
        lines, mask = detect_corner(image)
        self.assertIsNotNone(lines)
        self.assertEqual(mask.shape, (720, 1280))
        for line in lines:
            self.assertLess(np.linalg.norm(line[0] - [640, 615]), 30)

    def test_empty_floor_does_not_lock(self):
        self.assertIsNone(detect_corner(np.zeros((480, 640), np.uint8))[0])

    def test_auto_requires_three_consistent_samples_then_locks(self):
        detector = CornerDetector()
        image = corner_frame()
        for _ in range(20):
            detector.process(image)
        self.assertIsNone(detector.lines)
        for _ in range(10):
            detector.process(image)
        self.assertEqual(detector.line_source, "auto")
        locked = detector.lines.copy()
        detector.process(np.zeros_like(image))
        np.testing.assert_array_equal(detector.lines, locked)

    def test_signed_distance_vertical_and_horizontal(self):
        self.assertEqual(signed_distance((12, 5), [[10, 0], [10, 20]]), -2)
        self.assertEqual(signed_distance((12, 5), [[0, 3], [20, 3]]), 2)


class CrossingTests(unittest.TestCase):
    def setUp(self):
        self.detector = CornerDetector()
        self.detector.lines = np.array([[[100, 20], [100, 200]], [[200, 20], [300, 20]]], float)

    def observe(self, point, now, hits=4):
        self.detector.track_hits = hits
        self.detector._crossings(np.array(point), now)

    def test_crossing_both_directions(self):
        self.observe((85, 80), 0)
        self.observe((115, 80), 1)
        self.observe((85, 80), 2)
        self.assertEqual(self.detector.event_count, 2)
        self.assertEqual(self.detector.events[0]["line"], "A")
        self.assertEqual(self.detector.events[0]["kind"], "head-candidate image-plane crossing")
        np.testing.assert_allclose(self.detector.events[0]["point"], [100, 80])

    def test_deadband_prevents_jitter_events(self):
        for index, x in enumerate((99, 101, 99, 102, 100)):
            self.observe((x, 80), index)
        self.assertEqual(self.detector.event_count, 0)

    def test_neutral_observation_does_not_hide_a_crossing(self):
        self.observe((90, 80), 0)
        self.observe((100, 80), 0.1)
        self.observe((110, 80), 0.2)
        self.assertEqual(self.detector.event_count, 1)

    def test_no_crossing_of_infinite_extension(self):
        self.observe((90, 250), 0)
        self.observe((110, 250), 1)
        self.assertEqual(self.detector.event_count, 0)

    def test_new_unconfirmed_candidate_does_not_trigger(self):
        self.observe((90, 80), 0, hits=1)
        self.observe((110, 80), 1, hits=2)
        self.assertEqual(self.detector.event_count, 0)

    def test_track_reset_prevents_crossing_across_occlusion(self):
        self.observe((90, 80), 0)
        self.detector._reset_track()
        self.observe((110, 80), 1)
        self.assertEqual(self.detector.event_count, 0)

    def test_second_line_and_cooldown(self):
        self.observe((250, 10), 0)
        self.observe((250, 30), 1)
        self.observe((250, 10), 1.1)
        self.assertEqual(self.detector.event_count, 1)
        self.assertEqual(self.detector.events[0]["line"], "B")

    def test_actual_frames_generate_event(self):
        detector = CornerDetector(max_area=3000)
        detector.set_lines([[0.5, 0.1], [0.5, 0.9], [0.1, 0.9], [0.9, 0.9]])
        blank = np.full((240, 320), 40, np.uint8)
        for _ in range(detector.background_warmup):
            detector.process(blank)
        mask = shuttle_mask()
        for x in (110, 122, 134, 146, 158, 170):
            frame = blank.copy()
            frame[76:124, x:x + 68][mask > 0] = 240
            detector.process(frame)
        self.assertEqual(detector.event_count, 1)
        self.assertEqual(detector.events[0]["line"], "A")

    def test_missing_detection_restarts_identity(self):
        candidate = lambda x: HeadCandidate(600, (x - 8, 60, 60, 40), (x, 80), (-1, 0), 16, 0.4)
        self.detector._track([candidate(80)], 0)
        self.detector._track([candidate(90)], 0.03)
        self.detector._track([], 0.06)
        self.detector._track([candidate(110)], 0.09)
        self.assertEqual(self.detector.event_count, 0)
        self.assertEqual(self.detector.track_hits, 1)


class CalibrationTests(unittest.TestCase):
    def test_saved_calibration_survives_restart_and_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lines.json"
            detector = CornerDetector(calibration_path=path)
            points = [[0.5, 0.8], [0.05, 0.5], [0.5, 0.8], [0.95, 0.5]]
            detector.set_lines(points)
            loaded = CornerDetector(calibration_path=path)
            loaded.process(np.zeros((480, 640), np.uint8))
            self.assertEqual(loaded.line_source, "saved")
            np.testing.assert_allclose(loaded.lines[0, 0], [319.5, 383.2])
            loaded.process(np.zeros((720, 1280), np.uint8))
            np.testing.assert_allclose(loaded.lines[0, 0], [639.5, 575.2])
            loaded.reset_lines()
            self.assertFalse(path.exists())
            self.assertIsNone(loaded.lines)

    def test_invalid_points_and_parallel_lines_rejected(self):
        for points in (None, [], [[0, 0]] * 4,
                       [[0, 0], [1, 0], [0, 1], [1, 1]],
                       [[0, 0], [1, 1], [0, float("nan")], [1, 0]],
                       [[0, 0], [1, 1], [-1, 0], [1, 0]]):
            with self.subTest(points=points), self.assertRaises((ValueError, TypeError)):
                CornerDetector.validate_points(points)

    def test_invalid_settings_are_atomic(self):
        detector = CornerDetector()
        before = detector.get_settings()
        with self.assertRaises(ValueError):
            detector.update_settings({"line_threshold": 100, "track_gate": float("nan")})
        self.assertEqual(detector.get_settings(), before)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.camera = SimpleNamespace(detector=CornerDetector(),
                                      jpeg_frames=lambda view, quality: iter([b"test-" + view.encode()]))
        self.client = create_line_app(self.camera).test_client()

    def test_page_status_and_debug_view(self):
        self.assertIn(b"Corner Line Monitor", self.client.get("/").data)
        self.assertEqual(self.client.get("/line-status").json["source"], "searching")
        self.assertEqual(self.client.get("/line-status").json["head_state"], "warming")
        self.assertIsNone(self.client.get("/line-status").json["head_point"])
        self.assertEqual(self.client.get("/video_feed/lines").data, b"test-lines")
        self.assertEqual(self.client.get("/video_feed/annotated").data, b"test-annotated")

    def test_manual_calibration_and_reset_api(self):
        points = [[0.5, 0.8], [0.05, 0.5], [0.5, 0.8], [0.95, 0.5]]
        response = self.client.post("/calibration", json={"points": points})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["source"], "manual")
        self.assertEqual(self.client.post("/calibration", json={"action": "auto"}).json["source"], "searching")

    def test_malformed_requests_return_400(self):
        for endpoint, payload in (("/calibration", []), ("/calibration", {}),
                                  ("/settings", []), ("/settings", {"track_gate": "bad"})):
            with self.subTest(endpoint=endpoint, payload=payload):
                self.assertEqual(self.client.post(endpoint, json=payload).status_code, 400)

    def test_extended_settings(self):
        response = self.client.post("/settings", json={"line_threshold": 200, "crossing_margin": 5})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["line_threshold"], 200)
        self.assertEqual(response.json["crossing_margin"], 5)


if __name__ == "__main__":
    unittest.main()
