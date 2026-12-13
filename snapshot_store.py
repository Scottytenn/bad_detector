from datetime import datetime, timezone
from pathlib import Path
import re
import threading
from uuid import uuid4

import cv2


NAME = re.compile(r"(?:crossing|outside)_(\d{8}T\d{6}_\d{6}Z)_([AB])_([0-9a-f]{8})\.jpg")


class SnapshotStore:
    def __init__(self, directory, limit=50):
        self.directory = Path(directory).resolve()
        self.limit = limit
        self.lock = threading.RLock()

    @staticmethod
    def valid_name(name):
        return NAME.fullmatch(name) is not None

    def _files(self):
        return sorted((path for path in self.directory.glob("*.jpg")
                       if self.valid_name(path.name) and path.is_file()), reverse=True)

    def save(self, frame, line, kind="image-plane crossing"):
        if line not in ("A", "B"):
            raise ValueError("Unknown line")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        prefix = "outside" if kind == "outside motion" else "crossing"
        name = f"{prefix}_{stamp}_{line}_{uuid4().hex[:8]}.jpg"
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / name
            temporary = self.directory / ("." + name)
            try:
                if not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise OSError("Could not encode or write event snapshot")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            # Only prune files created by this feature, never unrelated photos or calibration.
            for old in self._files()[self.limit:]:
                old.unlink()
        return "/snapshots/" + name

    def list(self):
        with self.lock:
            result = []
            for path in self._files()[:self.limit]:
                stamp, line, _ = NAME.fullmatch(path.name).groups()
                try:
                    when = datetime.strptime(stamp, "%Y%m%dT%H%M%S_%fZ").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                result.append({"filename": path.name, "line": line,
                               "kind": "outside motion" if path.name.startswith("outside_") else "image-plane crossing",
                               "time": when.isoformat(), "url": "/snapshots/" + path.name,
                               "download_url": "/snapshots/" + path.name + "?download=1"})
            return result
