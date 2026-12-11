import argparse
import logging
import math
import os
from pathlib import Path
import signal
import threading
import time
from datetime import datetime
from uuid import uuid4

import cv2


LOG = logging.getLogger("capture_photos")


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return number


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Save an original camera photo every few minutes")
    parser.add_argument("--device", default="/dev/video0", help="Camera path or index")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "photos")
    parser.add_argument("--interval", type=positive_number, default=300, help="Seconds between photos")
    parser.add_argument("--width", type=positive_int, default=1280)
    parser.add_argument("--height", type=positive_int, default=800)
    parser.add_argument("--fps", type=positive_number, default=30, help="Requested capture FPS, not photo frequency")
    parser.add_argument("--fourcc", choices=("MJPG", "YUYV"), default="MJPG")
    parser.add_argument("--jpeg-quality", type=int, choices=range(1, 101), default=95, metavar="1-100")
    parser.add_argument("--warmup", type=positive_number, default=2, help="Seconds to read before taking a photo")
    parser.add_argument("--retry", type=positive_number, default=15, help="Seconds before retrying a failed photo")
    parser.add_argument("--once", action="store_true", help="Take one photo and exit (for testing)")
    return parser.parse_args(argv)


def capture_frame(args, stopped):
    device = int(args.device) if args.device.isdigit() else args.device
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    camera = cv2.VideoCapture(device, backend)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open {args.device}; check USB connection and other camera programs")

        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Keep reading during auto-exposure warmup instead of saving a buffered startup frame.
        ready_at = time.monotonic() + args.warmup
        deadline = ready_at + 10
        while not stopped.is_set():
            ok, frame = camera.read()
            now = time.monotonic()
            if ok and frame is not None and frame.size:
                if now >= ready_at:
                    if frame.shape[:2] != (args.height, args.width):
                        LOG.warning("Camera delivered %sx%s, requested %sx%s; saving without resizing",
                                    frame.shape[1], frame.shape[0], args.width, args.height)
                    return frame
            else:
                if now >= deadline:
                    raise RuntimeError("Camera opened but did not deliver a valid frame")
                stopped.wait(0.05)
        return None
    finally:
        camera.release()


def save_photo(frame, output, quality):
    now = datetime.now().astimezone()
    folder = output / now.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    name = now.strftime("%H-%M-%S_%f") + "_" + uuid4().hex[:8] + ".jpg"
    path = folder / name
    temporary = folder / ("." + name)
    try:
        if not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise OSError(f"Could not write photo: {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    LOG.info("Saved %s (%sx%s)", path, frame.shape[1], frame.shape[0])
    return path


def run(args, stopped):
    LOG.info("Camera %s; output %s; interval %ss; first photo after camera warmup",
             args.device, args.output.resolve(), args.interval)
    while not stopped.is_set():
        started = time.monotonic()
        try:
            frame = capture_frame(args, stopped)
            if frame is None:
                break
            save_photo(frame, args.output, args.jpeg_quality)
        except (RuntimeError, OSError, cv2.error):
            LOG.exception("Photo failed; retrying in %ss", args.retry)
            if args.once:
                return 1
            stopped.wait(args.retry)
            continue
        if args.once:
            return 0
        # Use elapsed time, not wall clock, so clock corrections do not change the interval.
        stopped.wait(max(0, args.interval - (time.monotonic() - started)))
    return 0


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: stopped.set())
    return run(args, stopped)


if __name__ == "__main__":
    raise SystemExit(main())
