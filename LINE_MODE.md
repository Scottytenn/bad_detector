# Corner Line Crossing Mode

Experimental OpenCV prototype. It finds two white stripes meeting at a visible
foreground corner and detects a tracked bright moving candidate crossing their
centerlines in the image. It does NOT identify the shuttle with a trained model,
detect first ground contact, or make IN/OUT calls. Shoes, rackets and changing
reflections can produce false detections. A missed or occluded target can produce
a missed crossing. Inspect the overlays before trusting any candidate event.

## Copy From Windows

```powershell
cd D:\Project\bad_detector
scp line_server.py line_detector.py line_page.html stream_server.py scotty@<pi-ip>:~/bad_detector/
```

## Run On Pi

Stop the automatic photo and video services, and any manually running camera
program, before starting. These stop commands affect the current session only:
your photo service remains enabled for the next reboot unless you disable it.

```bash
sudo systemctl stop bad-photos
sudo systemctl stop bad-detector
cd ~/bad_detector
sudo apt install -y python3-opencv python3-flask
/usr/bin/python3 line_server.py --device /dev/video0 --width 640 --height 480 --fps 120 --fourcc MJPG --jpeg-quality 60
```

Open `http://<pi-ip>:5000` from a phone or PC on a reachable local network.
The requested camera FPS is not a promise of actual capture/processing/browser FPS.
This page works offline; it does not fetch fonts, scripts or icons from the internet.

## Find The Two Lines

1. Keep the camera fixed with the court corner and both white stripes visible.
   Keep people out of the view during initial detection.
2. Automatic detection searches the lower 55% of the image by default. It uses a
   brightness mask, Canny edges, Hough segments, collinear grouping, and a
   foreground corner constraint. Transverse white-stripe samples refine the
   detected edges into stripe centerlines. It does not require the lines to appear at 90
   degrees in the image. A consistent pair in three samples is then locked.
3. Green lines A/B mark the detected stripe centerlines, not their outside edges.
   Automatic detection can choose service lines, shadows or other court markings;
   confirm visually. It assumes the two rays extend upward from the visible corner.
4. If necessary adjust Line Brightness and Floor Start (%), then press Auto Detect.
   Auto Detect removes the saved calibration and starts searching again.
5. For manual correction press Manual Calibration, then click/tap four points:
   A start, A end, B start, B end. Choose endpoints along each stripe centerline.
   The two segments can share a corner but do not have to share an endpoint.

Calibration is saved to `line_calibration.json` beside the script and reloaded
on startup. Moving the camera or changing the lens/framing invalidates it: use
Auto Detect or recalibrate manually. Coordinates are normalized, but a different
resolution may change camera crop/FOV and still require a new calibration.
Settings sliders and the recent-event list are in memory only.

## Detect Crossings

- Motion is the absolute difference between consecutive grayscale frames.
- Candidate pixels must be both bright and changing; contour area and aspect ratio
  filters suppress some noise. Initial acquisition chooses the largest candidate.
- OpenCV's Kalman filter predicts the current track position; the closest candidate
  inside Track Gate is associated with that track. This is not guaranteed identity.
- A track needs at least three observations. A missing observation, an implausible
  jump or a time gap greater than 0.25s resets it. Predictions never trigger events.
- An event needs observations on opposite sides outside Crossing Margin. The path
  between those observations must intersect the finite calibrated segment, not
  just the infinite extension of the line. The margin reduces pixel jitter.
- The segment flashes red for two seconds; the video shows CROSSING A/B, and the
  page lists recent candidate events. Both directions are reported; neither is
  labeled IN or OUT. Each line has a 0.5s event cooldown to suppress duplicates.
- A white shuttle against a white line may have too little contrast and be missed.
  This strict prototype prefers a missed event over bridging an unseen movement.

Target Brightness, Motion Difference and Minimum/Maximum Area tune candidates.
Track Gate is in pixels and must be tuned to resolution, speed and frame rate.
Larger values tolerate faster movement but increase mistaken associations.
White-Line Mask shows the last automatic detection mask, not a continuous analysis
after calibration is locked; manual calibration may leave that view blank.

## Stop / Return To Photo Mode

Press Ctrl+C in the running terminal, then:

```bash
sudo systemctl start bad-photos
```

The old stream and photo scripts are unchanged. Line mode is not installed as an
automatic boot service. No new Python packages beyond the existing OpenCV/Flask.

## Local Tests

```powershell
python -B -m unittest -v test_line_detector.py test_capture_photos.py
```

For a Windows USB camera, use `python line_server.py --device 0 --fps 30`.

Optional browser checks use a synthetic camera (no hardware required): install
Playwright in a test environment with Microsoft Edge available, then run
`python -B verify_line_ui.py`. It checks desktop/mobile layout, the stream,
manual/automatic calibration, settings and events, and writes screenshots to
the system temporary directory. Playwright is not needed to run on the Pi.

## References

- [OpenCV Hough lines](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)
- [OpenCV Kalman filter](https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html)
