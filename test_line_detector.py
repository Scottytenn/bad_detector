import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from line_detector import CornerDetector, detect_corner, signed_distance
from line_server import create_line_app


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


class OutsideMotionTests(unittest.TestCase):
    def setUp(self):
        self.detector = CornerDetector()
        self.detector.shape = (201, 301)
        lines = np.array([[[100, 20], [100, 200]], [[200, 20], [300, 20]]], float)
        self.detector.set_lines((lines / [300, 200]).reshape(4, 2).tolist(), inside_point=[0.5, 0.4])

    def observe(self, point, now, hits=4):
        self.detector.track_hits = hits
        self.detector._outside_motion(np.array(point), now)

    def test_first_observation_outside_does_not_need_a_crossing(self):
        self.observe((85, 80), 0)
        self.assertEqual(self.detector.event_count, 1)
        self.assertEqual(self.detector.events[0]["line"], "A")
        self.assertEqual(self.detector.events[0]["kind"], "outside motion")
        np.testing.assert_allclose(self.detector.events[0]["point"], [85, 80])

    def test_inside_is_quiet_and_outside_episode_is_not_repeated(self):
        self.observe((115, 80), 0)
        self.assertEqual(self.detector.event_count, 0)
        self.observe((85, 80), 1)
        self.observe((75, 80), 2)
        self.assertEqual(self.detector.event_count, 1)
        self.observe((115, 80), 3)
        self.assertFalse(self.detector.status()["alarm_active"])
        self.observe((85, 80), 4)
        self.assertEqual(self.detector.event_count, 2)

    def test_deadband_prevents_jitter_events(self):
        for index, x in enumerate((99, 101, 99, 102, 100)):
            self.observe((x, 80), index)
        self.assertEqual(self.detector.event_count, 0)

    def test_outside_half_plane_is_not_limited_to_segment_length(self):
        self.observe((90, 250), 0)
        self.assertEqual(self.detector.event_count, 1)

    def test_new_unconfirmed_candidate_does_not_trigger(self):
        self.observe((90, 80), 0, hits=1)
        self.observe((85, 80), 1, hits=2)
        self.assertEqual(self.detector.event_count, 0)
        self.observe((80, 80), 2, hits=3)
        self.assertEqual(self.detector.event_count, 1)

    def test_reacquisition_outside_can_alert_again(self):
        self.observe((90, 80), 0)
        self.detector._reset_track()
        self.observe((85, 80), 1)
        self.assertEqual(self.detector.event_count, 2)

    def test_second_line_and_cooldown(self):
        self.observe((250, 10), 0)
        self.observe((250, 30), 1)
        self.observe((250, 10), 1.1)
        self.assertEqual(self.detector.event_count, 2)
        self.assertEqual(self.detector.events[0]["line"], "B")

    def test_missing_inside_reference_disables_alarm(self):
        self.detector.inside_point = None
        self.observe((90, 80), 0)
        self.assertEqual(self.detector.event_count, 0)

    def test_endpoint_order_does_not_change_inside_outside(self):
        self.detector.lines = self.detector.lines[:, ::-1]
        self.observe((115, 80), 0)
        self.assertEqual(self.detector.event_count, 0)
        self.observe((85, 80), 1)
        self.assertEqual(self.detector.event_count, 1)

    def test_outside_both_boundaries_reports_both_lines(self):
        self.observe((85, 10), 0)
        self.assertEqual(self.detector.event_count, 2)
        self.assertEqual(self.detector.status()["outside_lines"], ["A", "B"])

    def test_actual_frames_generate_event(self):
        detector = CornerDetector()
        detector.set_lines([[0.5, 0.1], [0.5, 0.9], [0.1, 0.9], [0.9, 0.9]], inside_point=[0.8, 0.5])
        blank = np.full((240, 320), 40, np.uint8)
        detector.process(blank)
        for x in (120, 132, 144, 156, 168, 180):
            frame = blank.copy()
            cv2.circle(frame, (x, 100), 4, 250, -1)
            detector.process(frame)
        self.assertEqual(detector.event_count, 1)
        self.assertEqual(detector.events[0]["line"], "A")

    def test_missing_detection_restarts_identity(self):
        candidate = lambda x: (40, x - 3, 77, 6, 6, x, 80)
        self.detector._track([candidate(80)], 0)
        self.detector._track([candidate(90)], 0.03)
        self.detector._track([], 0.06)
        self.detector._track([candidate(110)], 0.09)
        self.assertEqual(self.detector.event_count, 0)
        self.assertEqual(self.detector.track_hits, 1)

    def test_larger_inside_candidate_does_not_hide_outside_motion(self):
        detector = CornerDetector()
        detector.set_lines([[0.5, 0.1], [0.5, 0.9], [0.1, 0.9], [0.9, 0.9]], inside_point=[0.2, 0.5])
        blank = np.full((240, 320), 40, np.uint8)
        detector.process(blank)
        for index in range(5):
            frame = blank.copy()
            cv2.circle(frame, (50 + index * 12, 80), 7, 250, -1)
            cv2.circle(frame, (180 + index * 12, 100), 4, 250, -1)
            detector.process(frame)
        self.assertEqual(detector.event_count, 1)
        self.assertTrue(detector.status()["alarm_active"])

    def test_stationary_outside_object_is_quiet(self):
        detector = CornerDetector()
        detector.set_lines([[0.5, 0.1], [0.5, 0.9], [0.1, 0.9], [0.9, 0.9]], inside_point=[0.2, 0.5])
        frame = np.full((240, 320), 40, np.uint8)
        cv2.circle(frame, (220, 100), 4, 250, -1)
        for _ in range(6):
            detector.process(frame)
        self.assertEqual(detector.event_count, 0)
        self.assertFalse(detector.status()["alarm_active"])


class CalibrationTests(unittest.TestCase):
    def test_saved_calibration_survives_restart_and_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lines.json"
            detector = CornerDetector(calibration_path=path)
            points = [[0.5, 0.8], [0.05, 0.5], [0.5, 0.8], [0.95, 0.5]]
            detector.set_lines(points)
            detector.set_inside_point([0.5, 0.5])
            loaded = CornerDetector(calibration_path=path)
            loaded.process(np.zeros((480, 640), np.uint8))
            self.assertEqual(loaded.line_source, "saved")
            np.testing.assert_allclose(loaded.inside_point, [0.5, 0.5])
            np.testing.assert_allclose(loaded.lines[0, 0], [319.5, 383.2])
            loaded.process(np.zeros((720, 1280), np.uint8))
            np.testing.assert_allclose(loaded.lines[0, 0], [639.5, 575.2])
            loaded.reset_lines()
            self.assertFalse(path.exists())
            self.assertIsNone(loaded.lines)
            self.assertIsNone(loaded.inside_point)

    def test_old_calibration_gets_an_inferred_inside_reference(self):
        detector = CornerDetector()
        detector.set_lines([[0.5, 0.85], [0.05, 0.5], [0.5, 0.85], [0.95, 0.5]])
        self.assertEqual(detector.inside_source, "inferred")
        self.assertLess(detector.inside_point[1], 0.85)

    def test_inside_point_on_boundary_is_rejected(self):
        detector = CornerDetector()
        detector.set_lines([[0.5, 0.85], [0.05, 0.5], [0.5, 0.85], [0.95, 0.5]])
        with self.assertRaises(ValueError):
            detector.set_inside_point([0.5, 0.85])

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
        self.assertEqual(self.client.get("/video_feed/lines").data, b"test-lines")
        self.assertEqual(self.client.get("/video_feed/annotated").data, b"test-annotated")

    def test_manual_calibration_and_reset_api(self):
        points = [[0.5, 0.8], [0.05, 0.5], [0.5, 0.8], [0.95, 0.5]]
        response = self.client.post("/calibration", json={"points": points})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["source"], "manual")
        inside = self.client.post("/calibration", json={"action": "inside", "point": [0.5, 0.5]})
        self.assertEqual(inside.status_code, 200)
        self.assertEqual(inside.json["inside_source"], "manual")
        self.assertEqual(inside.json["inside_point"], [0.5, 0.5])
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
