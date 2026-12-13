import json
import logging
import math
from pathlib import Path
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from stream_server import ShuttleDetector
from snapshot_store import SnapshotStore


LOG = logging.getLogger(__name__)


def signed_distance(point, line):
    start, end = np.asarray(line, dtype=float)
    direction = end - start
    offset = np.asarray(point, dtype=float) - start
    return float((direction[0] * offset[1] - direction[1] * offset[0]) / np.linalg.norm(direction))


def intersection(first, second):
    start, end = np.asarray(first, dtype=float)
    other, other_end = np.asarray(second, dtype=float)
    matrix = np.column_stack((end - start, -(other_end - other)))
    if abs(np.linalg.det(matrix)) < 1e-6:
        return None
    t, u = np.linalg.solve(matrix, other - start)
    return start + t * (end - start), float(t), float(u)


def infer_inside_point(lines):
    result = intersection(*lines)
    if result is None:
        return None
    corner = result[0]
    if (corner < 0).any() or (corner > 1).any():
        return None
    ends = [line[np.argmax(np.linalg.norm(line - corner, axis=1))] for line in lines]
    point = corner + 0.3 * (ends[0] + ends[1] - 2 * corner)
    if (point < 0).any() or (point > 1).any():
        return None
    if any(abs(signed_distance(point, line)) < 0.001 for line in lines):
        return None
    return point


def stripe_centerline(line, white):
    direction = line[1] - line[0]
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    reach = max(10, int(white.shape[1] * 0.07))
    offsets = np.arange(-reach, reach + 1)
    centers = []
    # Hough finds stripe edges. Sample transverse white runs to fit the stripe center instead.
    for fraction in np.linspace(0.1, 0.9, 30):
        origin = line[0] + fraction * (line[1] - line[0])
        positions = np.rint(origin + offsets[:, None] * normal).astype(int)
        valid = (positions[:, 0] >= 0) & (positions[:, 0] < white.shape[1]) & \
            (positions[:, 1] >= 0) & (positions[:, 1] < white.shape[0])
        values = np.zeros(len(offsets), dtype=np.uint8)
        values[valid] = white[positions[valid, 1], positions[valid, 0]] > 0
        changes = np.diff(np.r_[0, values, 0].astype(int))
        runs = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
        if not runs:
            continue
        start, end = min(runs, key=lambda run: max(run[0] - reach, reach - run[1] + 1, 0))
        if start == 0 or end == len(offsets) or end - start < 2:
            continue
        center = (offsets[start] + offsets[end - 1]) * 0.5
        centers.append(origin + center * normal)
    if len(centers) < 8:
        return line
    points = np.asarray(centers, np.float32)
    vx, vy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    direction, origin = np.array([vx, vy]), np.array([x, y])
    projected = (line - origin) @ direction
    return np.array([origin + projected.min() * direction, origin + projected.max() * direction])


def detect_corner(gray, threshold=170, floor_start=45):
    """Return two finite stripe centerlines, or None; not a court-boundary classifier."""
    height, width = gray.shape
    top = int(height * floor_start / 100)
    _, white = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), threshold, 255, cv2.THRESH_BINARY)
    white[:top] = 0
    edges = cv2.Canny(white, 50, 150)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 360, max(20, width // 15),
                          minLineLength=max(30, width // 7), maxLineGap=max(10, width // 25))
    if raw is None:
        return None, white
    segments = list(np.asarray(raw, dtype=float).reshape(-1, 2, 2))
    segments.sort(key=lambda line: np.linalg.norm(line[1] - line[0]), reverse=True)
    groups = []
    for line in segments[:60]:
        direction = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
        for group in groups:
            base = group[0]
            base_direction = (base[1] - base[0]) / np.linalg.norm(base[1] - base[0])
            if abs(direction @ base_direction) > math.cos(math.radians(8)) and \
                    abs(signed_distance(line.mean(axis=0), base)) < max(8, width * 0.035):
                group.append(line)
                break
        else:
            groups.append([line])

    fitted = []
    for group in groups:
        points = np.concatenate(group).astype(np.float32)
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
        direction, origin = np.array([vx, vy]), np.array([x, y])
        projected = (points - origin) @ direction
        line = np.array([origin + projected.min() * direction, origin + projected.max() * direction])
        fitted.append(stripe_centerline(line, white))

    best, best_score = None, 0
    diagonal = math.hypot(width, height)
    for index, first in enumerate(fitted[:15]):
        for second in fitted[index + 1:15]:
            first_length = np.linalg.norm(first[1] - first[0])
            second_length = np.linalg.norm(second[1] - second[0])
            cosine = abs((first[1] - first[0]) @ (second[1] - second[0]) / (first_length * second_length))
            if cosine > math.cos(math.radians(18)):
                continue
            result = intersection(first, second)
            if result is None:
                continue
            corner = result[0]
            if not (0 <= corner[0] < width and top <= corner[1] < height):
                continue
            if any(np.linalg.norm(line - corner, axis=1).min() > diagonal * 0.15
                   for line in (first, second)):
                continue
            ends = [line[np.argmax(np.linalg.norm(line - corner, axis=1))] for line in (first, second)]
            if any(end[1] > corner[1] - height * 0.025 for end in ends):
                continue
            score = first_length + second_length + corner[1] * 0.5
            if score > best_score:
                best_score = score
                ends.sort(key=lambda point: point[0])
                best = np.array([[corner, end] for end in ends], dtype=float)
    return best, white


class CornerDetector(ShuttleDetector):
    def __init__(self, brightness_threshold=100, motion_threshold=15, min_area=3,
                 max_area=500, trail_length=20, calibration_path=None, snapshot_dir=None):
        super().__init__(brightness_threshold, motion_threshold, min_area, max_area, trail_length)
        self.line_threshold = 170
        self.floor_start = 45
        self.crossing_margin = 3
        self.track_gate = 60
        self.calibration_path = Path(calibration_path) if calibration_path else None
        self.normalized_lines = None
        self.inside_point = None
        self.inside_source = "missing"
        self.lines = None
        self.shape = None
        self.line_source = "searching"
        self.auto_previous = None
        self.auto_hits = 0
        self.processed_count = 0
        self.line_mask = None
        self.events = deque(maxlen=50)
        self.event_count = 0
        self.snapshots = SnapshotStore(snapshot_dir) if snapshot_dir is not None else None
        self.snapshot_error = None
        self.last_event_times = [-math.inf, -math.inf]
        self.last_time = time.monotonic()
        self._reset_track()
        if self.calibration_path and self.calibration_path.exists():
            try:
                data = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                self.normalized_lines = self.validate_points(data["points"]).reshape(2, 2, 2)
                if data.get("inside_point") is not None:
                    self.inside_point = self.validate_inside(data["inside_point"], self.normalized_lines)
                    self.inside_source = "saved"
                else:
                    self.inside_point = infer_inside_point(self.normalized_lines)
                    self.inside_source = "inferred" if self.inside_point is not None else "missing"
                self.line_source = "saved"
            except (OSError, ValueError, TypeError, KeyError):
                self.normalized_lines = self.inside_point = None
                self.inside_source = "missing"
                LOG.warning("Ignoring invalid calibration file %s", self.calibration_path)

    @staticmethod
    def validate_points(points):
        points = np.asarray(points, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
            raise ValueError("Expected four normalized [x, y] points between zero and one")
        lines = points.reshape(2, 2, 2)
        vectors = lines[:, 1] - lines[:, 0]
        lengths = np.linalg.norm(vectors, axis=1)
        if (lengths < 0.05).any():
            raise ValueError("Line endpoints are too close")
        if abs(vectors[0] @ vectors[1] / np.prod(lengths)) > math.cos(math.radians(10)):
            raise ValueError("The two lines must have different directions")
        return points

    def _persist(self):
        if self.calibration_path:
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.calibration_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"points": self.normalized_lines.reshape(4, 2).tolist(),
                                            "inside_point": None if self.inside_point is None else self.inside_point.tolist()}), encoding="utf-8")
            temporary.replace(self.calibration_path)

    @staticmethod
    def validate_inside(point, lines):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all() or (point < 0).any() or (point > 1).any():
            raise ValueError("Expected an inside [x, y] point between zero and one")
        if any(abs(signed_distance(point, line)) < 0.001 for line in lines):
            raise ValueError("Choose an inside point away from both lines")
        return point

    def set_inside_point(self, point):
        with self.settings_lock:
            if self.normalized_lines is None:
                raise ValueError("Calibrate the two lines first")
            self.inside_point = self.validate_inside(point, self.normalized_lines)
            self.inside_source = "manual"
            self.last_event_times = [-math.inf, -math.inf]
            self._reset_track()
            self._persist()

    def set_lines(self, points, inside_point=None):
        normalized = self.validate_points(points).reshape(2, 2, 2)
        inside = self.validate_inside(inside_point, normalized) if inside_point is not None else infer_inside_point(normalized)
        with self.settings_lock:
            self.normalized_lines = normalized
            self.inside_point = inside
            self.inside_source = "manual" if inside_point is not None else "inferred" if inside is not None else "missing"
            self.line_source = "manual"
            if self.shape:
                self.lines = normalized * np.array([self.shape[1] - 1, self.shape[0] - 1])
            self.last_event_times = [-math.inf, -math.inf]
            self._reset_track()
            self._persist()

    def reset_lines(self):
        with self.settings_lock:
            if self.calibration_path:
                self.calibration_path.unlink(missing_ok=True)
            self.normalized_lines = self.lines = self.auto_previous = None
            self.inside_point = None
            self.inside_source = "missing"
            self.line_source = "searching"
            self.auto_hits = self.processed_count = 0
            self.last_event_times = [-math.inf, -math.inf]
            self._reset_track()

    def _reset_track(self):
        self.kalman = None
        self.track_point = None
        self.track_time = None
        self.track_hits = 0
        self.outside_lines = []
        self.outside_latched = set()
        self.trail.clear()

    def get_settings(self):
        with self.settings_lock:
            settings = super().get_settings()
            settings.update(line_threshold=self.line_threshold, floor_start=self.floor_start,
                            crossing_margin=self.crossing_margin, track_gate=self.track_gate)
            return settings

    def update_settings(self, updates):
        if not isinstance(updates, dict):
            raise ValueError("Settings must be a JSON object")
        with self.settings_lock:
            allowed = {"brightness_threshold": (0, 255), "motion_threshold": (0, 255),
                       "min_area": (1, 10000), "max_area": (1, 100000),
                       "line_threshold": (0, 255), "floor_start": (0, 90),
                       "crossing_margin": (1, 30), "track_gate": (5, 300)}
            values = {}
            for key, value in updates.items():
                if key in allowed:
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError("Settings must be finite numbers")
                    low, high = allowed[key]
                    values[key] = max(low, min(high, number))
            for key, value in values.items():
                setattr(self, key, float(value) if key in ("min_area", "max_area") else int(value))
            self.min_area = min(self.min_area, self.max_area)
            return self.get_settings()

    def status(self):
        with self.settings_lock:
            return {"source": self.line_source, "lines": None if self.normalized_lines is None else
                    self.normalized_lines.reshape(4, 2).tolist(), "events": list(self.events),
                    "event_count": self.event_count, "tracking": self.track_hits >= 3,
                    "snapshot_error": self.snapshot_error,
                    "inside_point": None if self.inside_point is None else self.inside_point.tolist(),
                    "inside_source": self.inside_source,
                    "alarm_active": self.track_hits >= 3 and bool(self.outside_lines),
                    "outside_lines": ["AB"[index] for index in self.outside_lines],
                    "frame_size": None if self.shape is None else [self.shape[1], self.shape[0]]}

    def _outside_indices(self, point):
        if self.lines is None or self.inside_point is None or self.shape is None:
            return []
        inside = self.inside_point * np.array([self.shape[1] - 1, self.shape[0] - 1])
        outside = []
        for index, line in enumerate(self.lines):
            distance = signed_distance(point, line)
            if distance * signed_distance(inside, line) < 0 and abs(distance) >= self.crossing_margin:
                outside.append(index)
        return outside

    def _outside_motion(self, point, now):
        self.outside_lines = self._outside_indices(point)
        self.outside_latched.intersection_update(self.outside_lines)
        if self.track_hits < 3:
            return
        for index in self.outside_lines:
            if index in self.outside_latched or now - self.last_event_times[index] <= 0.5:
                continue
            self.event_count += 1
            event = {"id": self.event_count, "line": "AB"[index],
                     "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                     "point": np.asarray(point, dtype=float).tolist(), "kind": "outside motion"}
            self.events.append(event)
            self.last_event_times[index] = now
            self.outside_latched.add(index)
            LOG.info("Outside moving candidate at line %s: %s", event["line"], event["point"])

    def _track(self, candidates, now):
        if self.track_time is not None and now - self.track_time > 0.25:
            self._reset_track()
        selected = None
        if self.kalman is not None:
            dt = max(0.001, now - self.track_time)
            self.kalman.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                                                      [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
            prediction = self.kalman.predict()[:2, 0]
            ranked = sorted(candidates, key=lambda item: np.linalg.norm(np.array(item[5:7]) - prediction))
            if ranked and np.linalg.norm(np.array(ranked[0][5:7]) - prediction) <= self.track_gate and \
                    np.linalg.norm(np.array(ranked[0][5:7]) - self.track_point) <= self.track_gate * 2:
                selected = ranked[0]
            else:
                # Never infer outside motion from a predicted point or a missing observation.
                self._reset_track()
        if selected is None:
            if not candidates:
                return None
            selected = candidates[0]
            self.kalman = cv2.KalmanFilter(4, 2)
            self.kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
            self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
            self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2
            self.kalman.errorCovPost = np.diag([10, 10, 10000, 10000]).astype(np.float32)
            self.kalman.statePost = np.array([[selected[5]], [selected[6]], [0], [0]], np.float32)
        else:
            self.kalman.correct(np.array([[selected[5]], [selected[6]]], np.float32))
        point = np.array(selected[5:7], dtype=float)
        self.track_hits += 1
        self._outside_motion(point, now)
        self.track_point, self.track_time = point, now
        self.trail.append(tuple(point.astype(int)))
        return selected

    def process(self, frame):
        with self.settings_lock:
            return self._process(frame)

    def _process(self, frame):
        gray = self.to_gray(frame)
        if self.shape != gray.shape:
            self.shape = gray.shape
            self.prev_gray = None
            self.line_mask = np.zeros_like(gray)
            self._reset_track()
            self.auto_previous, self.auto_hits = None, 0
            if self.normalized_lines is not None:
                self.lines = self.normalized_lines * np.array([gray.shape[1] - 1, gray.shape[0] - 1])
        self.processed_count += 1
        if self.lines is None and self.processed_count % 10 == 0:
            found, self.line_mask = detect_corner(gray, self.line_threshold, self.floor_start)
            if found is not None:
                similar = self.auto_previous is not None and np.max(np.linalg.norm(found - self.auto_previous, axis=2)) < gray.shape[1] * 0.04
                self.auto_hits = self.auto_hits + 1 if similar else 1
                self.auto_previous = found
                if self.auto_hits >= 3:
                    self.lines = np.clip(found, [0, 0], [gray.shape[1] - 1, gray.shape[0] - 1])
                    self.normalized_lines = self.lines / np.array([gray.shape[1] - 1, gray.shape[0] - 1])
                    self.inside_point = infer_inside_point(self.normalized_lines)
                    self.inside_source = "inferred" if self.inside_point is not None else "missing"
                    self.line_source = "auto"
                    try:
                        self._persist()
                    except OSError:
                        LOG.exception("Lines locked, but calibration could not be saved")
                    self._reset_track()
            else:
                self.auto_previous, self.auto_hits = None, 0

        _, bright = cv2.threshold(gray, self.brightness_threshold, 255, cv2.THRESH_BINARY)
        motion = np.zeros_like(gray) if self.prev_gray is None else \
            cv2.threshold(cv2.absdiff(gray, self.prev_gray), self.motion_threshold, 255, cv2.THRESH_BINARY)[1]
        candidate_mask = cv2.bitwise_and(bright, motion)
        candidates = self.find_candidates(candidate_mask)
        now = time.monotonic()
        old_count = self.event_count
        outside_candidates = [item for item in candidates if self._outside_indices(item[5:7])]
        selected = self._track(outside_candidates, now)
        annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if self.lines is not None:
            for index, line in enumerate(self.lines):
                color = (0, 0, 255) if self.track_hits >= 3 and index in self.outside_lines else (50, 220, 50)
                a, b = [tuple(np.rint(point).astype(int)) for point in line]
                cv2.line(annotated, a, b, color, 2, cv2.LINE_AA)
                label_point = tuple(np.rint(np.mean(line, axis=0)).astype(int))
                cv2.putText(annotated, "AB"[index], label_point, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if self.inside_point is not None:
            inside = np.rint(self.inside_point * [gray.shape[1] - 1, gray.shape[0] - 1]).astype(int)
            cv2.circle(annotated, tuple(inside), 5, (50, 220, 50), -1)
            cv2.putText(annotated, "IN", (max(0, min(gray.shape[1] - 24, inside[0] + 8)),
                                        max(16, inside[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 220, 50), 1)
        for candidate in candidates[:8]:
            _, x, y, width, height, _, _ = candidate
            color = (0, 220, 255) if candidate is selected else (180, 180, 180)
            cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 1)
        self.draw_trail(annotated)
        if self.track_hits >= 3 and self.outside_lines:
            label = "OUTSIDE MOTION " + "/".join("AB"[index] for index in self.outside_lines) + " (image only)"
            cv2.putText(annotated, label, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        self.frame_count += 1
        if now - self.last_time >= 1 or now < self.last_time:
            self.measured_fps = self.frame_count / max(0.001, now - self.last_time) if now >= self.last_time else 0
            self.frame_count, self.last_time = 0, now
        cv2.putText(annotated, f"FPS {self.measured_fps:.1f}  lines: {self.line_source}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 220, 50), 1)
        if self.snapshots is not None:
            for event in self.events:
                if event["id"] <= old_count:
                    continue
                captured = annotated.copy()
                point = tuple(np.rint(event["point"]).astype(int))
                cv2.drawMarker(captured, point, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(captured, f"Line {event['line']} | {event['time']}", (10, captured.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
                try:
                    event["snapshot_url"] = self.snapshots.save(captured, event["line"], kind=event["kind"])
                    self.snapshot_error = None
                except (OSError, cv2.error):
                    self.snapshot_error = "Could not save snapshot; check SD card space and permissions"
                    LOG.exception("Outside event %s snapshot failed", event["id"])
        self.prev_gray = gray.copy()
        return {"annotated": annotated, "candidate": cv2.cvtColor(candidate_mask, cv2.COLOR_GRAY2BGR),
                "motion": cv2.cvtColor(motion, cv2.COLOR_GRAY2BGR),
                "lines": cv2.cvtColor(self.line_mask, cv2.COLOR_GRAY2BGR)}
