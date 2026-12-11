import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import capture_photos as photos


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.args = photos.parse_args([])
        self.stopped = threading.Event()
        self.frame = np.full((8, 12), 127, dtype=np.uint8)

    def test_reject_invalid_interval(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(Exception):
                photos.positive_number(value)

    def test_warmup_reads_new_frames_and_releases_camera(self):
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = (True, self.frame)
        with patch.object(photos.cv2, "VideoCapture", return_value=camera), \
                patch.object(photos.time, "monotonic", side_effect=[0, 1, 2]):
            self.assertIs(photos.capture_frame(self.args, self.stopped), self.frame)
        self.assertEqual(camera.read.call_count, 2)
        camera.release.assert_called_once()

    def test_open_failure_releases_camera(self):
        camera = Mock()
        camera.isOpened.return_value = False
        with patch.object(photos.cv2, "VideoCapture", return_value=camera):
            with self.assertRaisesRegex(RuntimeError, "Cannot open"):
                photos.capture_frame(self.args, self.stopped)
        camera.release.assert_called_once()

    def test_read_failure_times_out_and_releases_camera(self):
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = (False, None)
        with patch.object(photos.cv2, "VideoCapture", return_value=camera), \
                patch.object(photos.time, "monotonic", side_effect=[0, 12]):
            with self.assertRaisesRegex(RuntimeError, "valid frame"):
                photos.capture_frame(self.args, self.stopped)
        camera.release.assert_called_once()

    def test_saves_real_grayscale_jpeg_without_overlays_or_resizing(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "photos"
            first = photos.save_photo(self.frame, output, 95)
            second = photos.save_photo(self.frame, output, 95)
            self.assertNotEqual(first, second)
            self.assertEqual(len(list(output.glob("*/*.jpg"))), 2)
            saved = cv2.imread(str(first), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(saved, self.frame)

    def test_failed_write_is_reported(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(photos.cv2, "imwrite", return_value=False):
            with self.assertRaises(OSError):
                photos.save_photo(self.frame, Path(directory), 95)
            self.assertEqual(list(Path(directory).glob("*/*.jpg")), [])

    def test_first_photo_immediate_and_interval_accounts_for_capture_time(self):
        stopped = Mock()
        stopped.is_set.side_effect = [False, True]
        with patch.object(photos, "capture_frame", return_value=self.frame) as capture, \
                patch.object(photos, "save_photo") as save, \
                patch.object(photos.time, "monotonic", side_effect=[10, 12]):
            self.assertEqual(photos.run(self.args, stopped), 0)
        capture.assert_called_once()
        save.assert_called_once()
        stopped.wait.assert_called_once_with(298)

    def test_failure_retries_without_waiting_five_minutes(self):
        stopped = Mock()
        stopped.is_set.side_effect = [False, False, True]
        with patch.object(photos, "capture_frame", side_effect=[RuntimeError("busy"), self.frame]), \
                patch.object(photos, "save_photo") as save, \
                patch.object(photos.time, "monotonic", side_effect=[0, 15, 17]), \
                self.assertLogs(photos.LOG, level="ERROR"):
            self.assertEqual(photos.run(self.args, stopped), 0)
        self.assertEqual(stopped.wait.call_args_list[0].args, (15,))
        self.assertEqual(stopped.wait.call_args_list[1].args, (298,))
        save.assert_called_once()

    def test_once_returns_failure_on_unavailable_camera(self):
        self.args.once = True
        with patch.object(photos, "capture_frame", side_effect=RuntimeError("busy")), \
                self.assertLogs(photos.LOG, level="ERROR"):
            self.assertEqual(photos.run(self.args, self.stopped), 1)

    def test_once_takes_only_one_photo(self):
        self.args.once = True
        with patch.object(photos, "capture_frame", return_value=self.frame) as capture, \
                patch.object(photos, "save_photo") as save:
            self.assertEqual(photos.run(self.args, self.stopped), 0)
        capture.assert_called_once()
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
