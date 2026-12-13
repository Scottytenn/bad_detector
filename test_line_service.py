import configparser
from pathlib import Path
import shlex
import unittest

from line_server import parse_args


ROOT = Path(__file__).resolve().parent


class LineServiceTests(unittest.TestCase):
    def setUp(self):
        self.unit = configparser.ConfigParser(interpolation=None)
        self.unit.read(ROOT / "bad-lines.service")

    def test_launch_command_matches_line_server_arguments(self):
        command = shlex.split(self.unit["Service"]["ExecStart"])
        self.assertEqual(command[:2], ["/usr/bin/python3", "/home/scotty/bad_detector/line_server.py"])
        args = parse_args(command[2:])
        self.assertEqual((args.width, args.height, args.fps), (1280, 720, 120))
        self.assertEqual((args.host, args.port), ("0.0.0.0", 5000))
        self.assertEqual(args.device, "/dev/video0")
        self.assertEqual(str(args.calibration).replace("\\", "/"),
                         "/home/scotty/bad_detector/line_calibration.json")

    def test_default_resolution_matches_boot_service(self):
        defaults = parse_args([])
        service = parse_args(shlex.split(self.unit["Service"]["ExecStart"])[2:])
        self.assertEqual((defaults.width, defaults.height), (1280, 720))
        self.assertEqual((defaults.width, defaults.height, defaults.fps),
                         (service.width, service.height, service.fps))

    def test_camera_services_are_mutually_exclusive_and_ordered(self):
        expected = {"bad-photos.service", "bad-detector.service"}
        self.assertEqual(set(self.unit["Unit"]["Conflicts"].split()), expected)
        self.assertEqual(set(self.unit["Unit"]["After"].split()), expected)

    def test_boot_and_device_retry_do_not_require_network(self):
        self.assertEqual(self.unit["Install"]["WantedBy"], "multi-user.target")
        self.assertEqual(self.unit["Service"]["Restart"], "always")
        self.assertEqual(self.unit["Service"]["RestartSec"], "5")
        self.assertEqual(self.unit["Unit"]["StartLimitIntervalSec"], "0")
        self.assertNotIn("ConditionPathExists", self.unit["Unit"])
        self.assertNotIn("network-online.target", self.unit["Unit"].get("After", ""))

    def test_user_and_camera_group(self):
        self.assertEqual(self.unit["Service"]["User"], "scotty")
        self.assertIn("video", self.unit["Service"]["SupplementaryGroups"].split())
        self.assertEqual(self.unit["Service"]["WorkingDirectory"], "/home/scotty/bad_detector")

    def test_installer_preflights_before_switching_and_preserves_data(self):
        script = (ROOT / "install_line_service.sh").read_text()
        self.assertLess(script.index('line_server.py" --help'), script.index("disable --now"))
        self.assertIn("for old_service in bad-photos.service bad-detector.service", script)
        self.assertIn("snapshot_store.py", script)
        self.assertIn('enable "$SERVICE_NAME"', script)
        self.assertIn('restart "$SERVICE_NAME"', script)
        self.assertNotIn("rm ", script)
        self.assertNotIn("pkill", script)

    def test_linux_files_use_lf(self):
        attributes = (ROOT / ".gitattributes").read_text()
        self.assertIn("*.sh text eol=lf", attributes)
        self.assertIn("*.service text eol=lf", attributes)
        for name in ("bad-lines.service", "install_line_service.sh"):
            self.assertNotIn(b"\r", (ROOT / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
