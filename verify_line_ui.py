"""Optional browser smoke test. Requires Playwright and an installed Microsoft Edge."""

import argparse
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from line_detector import CornerDetector
from line_server import create_line_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "bad-line-ui")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    lock = threading.Lock()
    latest = {}
    detector = CornerDetector(max_area=3000)

    def produce():
        frame = np.full((720, 1280), 45, np.uint8)
        cv2.line(frame, (640, 615), (50, 375), 230, 20)
        cv2.line(frame, (640, 615), (1220, 360), 230, 20)
        shuttle = np.zeros((48, 68), np.uint8)
        cv2.circle(shuttle, (12, 24), 8, 255, -1)
        cv2.fillConvexPoly(shuttle, np.array([[18, 20], [60, 8], [60, 40], [18, 28]]), 255)
        tick = 0
        while not stopped.is_set():
            current = frame.copy()
            if tick >= 35:
                x = 180 + tick % 100 * 3
                current[270:318, x:x + 68][shuttle > 0] = 240
            result = detector.process(current)
            tick += 1
            with lock:
                latest.update(result)
            stopped.wait(0.04)

    def jpeg_frames(view, quality):
        while not stopped.is_set():
            with lock:
                frame = latest.get(view)
            if frame is not None:
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
            stopped.wait(0.08)

    camera = SimpleNamespace(detector=detector, jpeg_frames=jpeg_frames)
    server = make_server("127.0.0.1", 0, create_line_app(camera), threaded=True)
    producer = threading.Thread(target=produce, daemon=True)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    producer.start()
    serving.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            try:
                for name, viewport in (("desktop", {"width": 1280, "height": 900}),
                                       ("mobile", {"width": 390, "height": 844})):
                    page = browser.new_page(viewport=viewport, device_scale_factor=1)
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto(url, wait_until="domcontentloaded")
                    page.wait_for_function("document.querySelectorAll('#settings input').length === 8")
                    page.wait_for_function("document.querySelector('#stream').naturalWidth > 0")
                    page.wait_for_function("['auto', 'manual'].includes(document.querySelector('#source').textContent)")
                    page.wait_for_function("document.querySelector('#headState').textContent === 'confirmed'")
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Horizontal overflow"
                    page.locator("#manual").click()
                    viewer = page.locator("#viewer")
                    for x, y in ((0.5, 0.85), (0.04, 0.52), (0.5, 0.85), (0.95, 0.5)):
                        box = viewer.bounding_box()
                        viewer.click(position={"x": x * box["width"], "y": y * box["height"]})
                    page.wait_for_function("document.querySelector('#source').textContent === 'manual'")
                    assert page.locator("#message").inner_text() == ""
                    page.locator("#motion_threshold").evaluate("e => { e.value = 30; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }")
                    page.wait_for_function("document.querySelector('#motion_threshold').previousElementSibling.querySelector('output').textContent === '30'")
                    for _ in range(30):
                        if detector.motion_threshold == 30:
                            break
                        time.sleep(0.02)
                    assert detector.motion_threshold == 30
                    with detector.settings_lock:
                        line = detector.lines[0]
                        middle = line.mean(axis=0)
                        direction = line[1] - line[0]
                        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
                        detector.track_hits = 4
                        detector._crossings(middle - normal * 12, time.monotonic())
                        detector._crossings(middle + normal * 12, time.monotonic())
                    page.wait_for_function("Number(document.querySelector('#count').textContent) > 0")
                    assert 'Line A' in page.locator('#events').inner_text()
                    page.locator("#view").select_option("lines")
                    page.wait_for_timeout(200)
                    assert page.locator("#stream").get_attribute("src") == "/video_feed/lines"
                    page.locator("#view").select_option("annotated")
                    page.wait_for_timeout(600)
                    viewer_image = args.output / f"viewer-{name}.png"
                    viewer.screenshot(path=str(viewer_image))
                    pixels = cv2.imread(str(viewer_image)).astype(np.int16)
                    green = (pixels[:, :, 1] > pixels[:, :, 0] + 40) & (pixels[:, :, 1] > pixels[:, :, 2] + 40)
                    assert np.count_nonzero(green) > 20, "Annotated camera image is blank or missing line overlays"
                    page.screenshot(path=str(args.output / f"lines-{name}.png"), full_page=True)
                    assert not errors, errors
                    page.locator('#auto').click()
                    page.wait_for_function("document.querySelector('#source').textContent === 'auto'")
                    print(f"PASS {name}: live image, four-point calibration, auto detection, slider, events, debug view, layout, JS")
                    page.close()
            finally:
                browser.close()
    finally:
        stopped.set()
        server.shutdown()
        server.server_close()
        producer.join(timeout=3)
        serving.join(timeout=3)
    print(f"Screenshots: {args.output}")


if __name__ == "__main__":
    main()
