import argparse
import logging
from pathlib import Path

from flask import Response, abort, jsonify, request, send_from_directory

from line_detector import CornerDetector
from stream_server import Camera, create_app


def create_line_app(camera, jpeg_quality=60):
    app = create_app(camera, jpeg_quality)
    page = Path(__file__).with_name("line_page.html").read_text(encoding="utf-8")
    app.view_functions["index"] = lambda: Response(page, mimetype="text/html")

    @app.get("/line-status")
    def status():
        return jsonify(camera.detector.status())

    @app.get("/snapshots")
    def snapshots():
        store = camera.detector.snapshots
        try:
            return jsonify({"snapshots": store.list() if store is not None else [],
                            "limit": store.limit if store is not None else 50})
        except OSError:
            app.logger.exception("Could not read snapshots")
            return {"error": "Could not read saved snapshots"}, 500

    @app.get("/snapshots/<filename>")
    def snapshot_image(filename):
        store = camera.detector.snapshots
        if store is None or not store.valid_name(filename):
            abort(404)
        return send_from_directory(store.directory, filename, mimetype="image/jpeg",
                                   as_attachment=request.args.get("download") == "1",
                                   max_age=0)

    @app.post("/calibration")
    def calibration():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return {"error": "Expected a JSON object"}, 400
        try:
            if data.get("action") == "auto":
                camera.detector.reset_lines()
            elif data.get("action") == "inside":
                camera.detector.set_inside_point(data.get("point"))
            else:
                camera.detector.set_lines(data.get("points"), data.get("inside_point"))
        except (TypeError, ValueError) as error:
            return {"error": str(error)}, 400
        except OSError as error:
            app.logger.error("Calibration storage error: %s", error)
            return {"error": "Could not save calibration; check output directory permissions"}, 500
        return jsonify(camera.detector.status())

    def update_settings():
        try:
            return jsonify(camera.detector.update_settings(request.get_json(silent=True)))
        except (TypeError, ValueError, OverflowError) as error:
            return {"error": str(error)}, 400

    app.view_functions["update_settings"] = update_settings

    @app.get("/video_feed/lines")
    def line_mask():
        return Response(camera.jpeg_frames("lines", jpeg_quality),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Experimental outside-motion monitor with two calibrated lines")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=720, type=int)
    parser.add_argument("--fps", default=120, type=int)
    parser.add_argument("--fourcc", default="MJPG", choices=("MJPG", "YUYV"))
    parser.add_argument("--jpeg-quality", default=60, type=int, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).with_name("line_calibration.json"))
    parser.add_argument("--snapshots", type=Path, default=Path(__file__).with_name("snapshots"))
    args = parser.parse_args(argv)
    if min(args.width, args.height) < 120 or args.fps <= 0:
        parser.error("width and height must be at least 120; fps must be positive")
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    camera = Camera(args.device, args.width, args.height, args.fps, args.fourcc, 170, 22, 3, 500, 20)
    camera.detector = CornerDetector(calibration_path=args.calibration, snapshot_dir=args.snapshots)
    app = create_line_app(camera, args.jpeg_quality)
    try:
        camera.start()
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
