from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HeadCandidate:
    area: float
    bbox: tuple
    point: tuple
    direction: tuple
    width: float
    quality: float


def motion_seeds(mask, min_area, max_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seeds = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            x, y, width, height = cv2.boundingRect(contour)
            seeds.append((area, x, y, width, height, x + width // 2, y + height // 2))
    # Motion slivers can be very narrow; only the recovered whole silhouette gets shape checks.
    return sorted(seeds, key=lambda item: item[0], reverse=True)


def locate_head(mask):
    """Conservative narrow-end shape heuristic; None means no usable head estimate."""
    rows, columns = np.nonzero(mask)
    if len(rows) < 80:
        return None
    points = np.column_stack((columns, rows)).astype(np.float32)
    mean, vectors, _ = cv2.PCACompute2(points, mean=None)
    axis = vectors[0]
    normal = np.array([-axis[1], axis[0]])
    along = (points - mean) @ axis
    across = (points - mean) @ normal
    length = float(np.ptp(along))
    width = float(np.ptp(across)) + 1
    if length < 24 or width < 10 or not 1.5 <= length / width <= 5:
        return None
    position = (along - along.min()) / length
    widths = []
    for index in range(20):
        values = across[(position >= index / 20) & (position <= (index + 1) / 20)]
        if len(values) < 2:
            return None
        widths.append(float(np.ptp(values)) + 1)
    left = float(np.median(widths[2:6]))
    right = float(np.median(widths[14:18]))
    ratio = min(left, right) / max(left, right)
    if ratio > 0.65:
        return None
    small_at_start = left < right
    head_pixels = position <= 0.27 if small_at_start else position >= 0.73
    head_points = points[head_pixels]
    head_along = along[head_pixels]
    head_across = across[head_pixels]
    head_width = float(np.ptp(head_across)) + 1
    head_length = float(np.ptp(head_along)) + 1
    if len(head_points) < 25 or head_width < 5 or not 0.6 <= head_length / head_width <= 1.65:
        return None
    head_mask = np.zeros_like(mask)
    head_mask[head_points[:, 1].astype(int), head_points[:, 0].astype(int)] = 255
    contours, _ = cv2.findContours(head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * np.pi * cv2.contourArea(contour) / max(perimeter * perimeter, 1)
    if circularity < 0.7:
        return None
    point = head_points.mean(axis=0)
    direction = -axis if small_at_start else axis
    quality = min(1.0, (1 - ratio) * circularity)
    return tuple(map(float, point)), tuple(map(float, direction)), head_width, quality


def recover_heads(gray, background, seeds, difference_threshold):
    """Use motion only to seed ROIs, then recover whole silhouettes from the raw frame."""
    height, width = gray.shape
    results = []
    foreground = cv2.threshold(cv2.absdiff(gray, background), difference_threshold,
                               255, cv2.THRESH_BINARY)[1]
    for _, x, y, w, h, _, _ in seeds[:8]:
        padding = min(160, max(16, int(max(w, h) * 2)))
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(width, x + w + padding), min(height, y + h + padding)
        roi = foreground[y0:y1, x0:x1]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        connected = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
        overlaps = np.bincount(labels[y - y0:y - y0 + h, x - x0:x - x0 + w].ravel(), minlength=count)
        overlaps[0] = 0
        if not overlaps.any():
            continue
        label = int(np.argmax(overlaps))
        sx, sy, sw, sh, area = map(int, stats[label])
        if sx == 0 or sy == 0 or sx + sw >= roi.shape[1] or sy + sh >= roi.shape[0]:
            continue
        if any(abs(x0 + sx - item.bbox[0]) < 4 and abs(y0 + sy - item.bbox[1]) < 4 for item in results):
            continue
        component = np.uint8(labels[sy:sy + sh, sx:sx + sw] == label) * 255
        # A contour fill joins feather texture, but never invents a missing head beyond the silhouette.
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        silhouette = np.zeros_like(component)
        cv2.drawContours(silhouette, contours, -1, 255, cv2.FILLED)
        estimate = locate_head(silhouette)
        if estimate is None:
            continue
        point, direction, head_width, quality = estimate
        offset = np.array([x0 + sx, y0 + sy])
        absolute = np.array(point) + offset
        results.append(HeadCandidate(area, (x0 + sx, y0 + sy, sw, sh), tuple(absolute),
                                     direction, head_width, quality))
    return results
