import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from line_detector import CornerDetector
from line_server import create_line_app
from snapshot_store import SnapshotStore


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "snapshots"
        self.frame = np.full((240, 320, 3), 40, np.uint8)
        cv2.circle(self.frame, (160, 100), 5, (0, 0, 255), -1)

    def test_jpeg_list_and_reload(self):
        store = SnapshotStore(self.directory)
        url = store.save(self.frame, "A")
        saved = SnapshotStore(self.directory).list()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["url"], url)
        self.assertEqual(saved[0]["line"], "A")
        self.assertEqual(cv2.imread(str(self.directory / saved[0]["filename"])).shape, self.frame.shape)

    def test_legacy_crossing_images_and_new_outside_images_can_coexist(self):
        store = SnapshotStore(self.directory)
        store.save(self.frame, "A")
        store.save(self.frame, "B", kind="outside motion")
        items = store.list()
        self.assertEqual({item["kind"] for item in items}, {"image-plane crossing", "outside motion"})
        self.assertTrue(items[0]["filename"].startswith("outside_"))

    def test_retention_preserves_unrelated_photos(self):
        store = SnapshotStore(self.directory, limit=2)
        store.save(self.frame, "A")
        unrelated = self.directory / "my-photo.jpg"
        cv2.imwrite(str(unrelated), self.frame)
        store.save(self.frame, "B")
        store.save(self.frame, "A")
        self.assertEqual(len(store.list()), 2)
        self.assertTrue(unrelated.exists())
        self.assertEqual(len(list(self.directory.glob("*.jpg"))), 3)

    def test_write_failure_leaves_no_partial_snapshot(self):
        store = SnapshotStore(self.directory)
        with patch("snapshot_store.cv2.imwrite", return_value=False):
            with self.assertRaises(OSError):
                store.save(self.frame, "A")
        self.assertEqual(list(self.directory.iterdir()), [])

    def detector_with_crossing(self):
        detector = CornerDetector(snapshot_dir=self.directory)
        detector.set_lines([[0.5, 0.1], [0.5, 0.9], [0.1, 0.9], [0.9, 0.9]], inside_point=[0.2, 0.5])
        blank = np.full((240, 320), 40, np.uint8)
        detector.process(blank)
        for x in (120, 132, 144, 156, 168, 180, 192):
            frame = blank.copy()
            cv2.circle(frame, (x, 100), 4, 250, -1)
            detector.process(frame)
        return detector, frame

    def test_one_snapshot_per_event_not_per_alarm_frame(self):
        detector, frame = self.detector_with_crossing()
        self.assertEqual(detector.event_count, 1)
        self.assertEqual(len(detector.snapshots.list()), 1)
        self.assertIn("snapshot_url", detector.events[0])
        self.assertEqual(detector.snapshots.list()[0]["kind"], "outside motion")
        detector.process(frame)
        detector.process(frame)
        self.assertEqual(len(detector.snapshots.list()), 1)

    def test_no_event_means_no_saved_frame(self):
        detector = CornerDetector(snapshot_dir=self.directory)
        for _ in range(4):
            detector.process(self.frame)
        self.assertEqual(detector.snapshots.list(), [])

    def test_save_failure_does_not_stop_detection(self):
        with patch("snapshot_store.cv2.imwrite", return_value=False), \
                self.assertLogs("line_detector", level="ERROR"):
            detector, frame = self.detector_with_crossing()
        self.assertEqual(detector.event_count, 1)
        self.assertIsNotNone(detector.snapshot_error)
        self.assertEqual(detector.process(frame)["annotated"].shape, self.frame.shape)

    def test_snapshot_api_image_download_and_path_safety(self):
        detector, _ = self.detector_with_crossing()
        camera = SimpleNamespace(detector=detector, jpeg_frames=lambda view, quality: iter([]))
        client = create_line_app(camera).test_client()
        listing = client.get("/snapshots")
        self.assertEqual(listing.status_code, 200)
        item = listing.json["snapshots"][0]
        with client.get(item["url"]) as image:
            self.assertEqual(image.status_code, 200)
            self.assertEqual(image.mimetype, "image/jpeg")
            self.assertTrue(image.data.startswith(b"\xff\xd8"))
        with client.get(item["download_url"]) as download:
            self.assertIn("attachment", download.headers["Content-Disposition"])
        for url in ("/snapshots/line_calibration.json", "/snapshots/..%2Fline_server.py",
                    "/snapshots/not-a-snapshot.jpg"):
            self.assertEqual(client.get(url).status_code, 404)
        restored = CornerDetector(snapshot_dir=self.directory)
        restored_client = create_line_app(SimpleNamespace(detector=restored)).test_client()
        self.assertEqual(len(restored_client.get("/snapshots").json["snapshots"]), 1)


if __name__ == "__main__":
    unittest.main()
