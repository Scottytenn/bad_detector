# Corner Outside-Motion Mode

Experimental OpenCV prototype. It finds two white stripes meeting at a visible
foreground corner and alarms on a tracked bright moving candidate outside either
line in the image. No previous crossing is needed. It does NOT identify a shuttle with a trained model,
detect first ground contact, or make IN/OUT calls. Shoes, rackets and changing
reflections can produce false detections. A missed or occluded target can produce
a missed alert. Inspect the overlays before trusting any candidate event.

## Copy From Windows

```powershell
cd D:\Project\bad_detector
scp line_server.py line_detector.py snapshot_store.py line_page.html stream_server.py bad-lines.service install_line_service.sh scotty@<pi-ip>:~/bad_detector/
```

## Run On Pi

Stop the line-mode service and any manually running camera program before starting
another copy. For an older installation, run the autostart installer below once
to disable the legacy photo/video services first.

```bash
sudo systemctl stop bad-lines
cd ~/bad_detector
sudo apt install -y python3-opencv python3-flask
/usr/bin/python3 line_server.py --device /dev/video0 --width 1280 --height 720 --fps 120 --fourcc MJPG --jpeg-quality 60
```

Open `http://<pi-ip>:5000` from a phone or PC on a reachable local network.
The requested camera FPS is not a promise of actual capture/processing/browser FPS.
This page works offline; it does not fetch fonts, scripts or icons from the internet.

## Autostart On Boot

Assumes user `scotty` and project `/home/scotty/bad_detector`.
Stop any manually running camera program with Ctrl+C, then:

```bash
cd ~/bad_detector
sudo apt install -y python3-opencv python3-flask
bash install_line_service.sh
```

The installer starts `bad-lines` immediately and enables it for future boots.
It stops and disables `bad-photos` and the old `bad-detector` service, without
deleting photos or calibration. System Python is used; no venv activation needed.
The service and manual startup defaults request 1280x720 MJPG at 120 FPS and
serve the page on port 5000. Actual capture and processing rates may be lower.
It starts without waiting for Wi-Fi; reaching the page still requires a working
network connection. This does not create a hotspot or change network settings.
If camera opening fails at boot, the process is restarted every five seconds.
This retries process exits, not a live process with a stalled capture thread.

```bash
sudo systemctl status bad-lines --no-pager
journalctl -u bad-lines -n 30 --no-pager
sudo systemctl restart bad-lines
```

After installation, reboot and verify both autostart and the actual picture:

```bash
sudo reboot
```

Reconnect, check `systemctl is-enabled bad-lines` and
`systemctl status bad-lines --no-pager`, then open `http://<pi-ip>:5000`.
To run a camera program manually, stop `bad-lines` first.

When updating the service configuration, `git pull` alone does not update the
installed unit in /etc/systemd/system. Run `bash install_line_service.sh` again.
After switching from 640x480 to 1280x720, confirm the actual field of view and
redo Manual Calibration. Existing calibration is not automatically deleted.
Pixel-area and tracking-gate settings may also need retuning for the new size.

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

## Define The Court Side

The green IN dot defines which side of BOTH lines is inside. The two corresponding
half-planes intersect to form the inside region; the opposite side of EITHER line
is outside. Classification uses the full boundary lines, not just the visible
segments. This only defines two boundaries, not all four court edges.

For a visible corner, old four-point calibration files remain supported: an inside
point is inferred from the corner and the two rays. Confirm visually that IN lies
inside the court. If not, press Set Court Side and click once clearly inside the
court, away from both white lines. The reference is then saved as `inside_point`
alongside `points` in the same calibration file and survives restart. Reversing
line endpoint order does not reverse the classification.

If no valid reference can be inferred or loaded, alarms remain disabled until a
reference is supplied. Auto Detect or recalibrating the lines infers a new point;
confirm IN again afterward. These are image-plane sides, not ground-contact tests.

## Detect Outside Motion

- Motion is the absolute difference between consecutive grayscale frames.
- Candidate pixels must be both bright and changing; contour area and aspect ratio
  filters suppress some noise. Initial acquisition chooses the largest candidate.
- Only candidates whose box centers are outside either boundary by at least the
  Boundary Margin enter the alarm tracker. The default margin is three pixels.
  An inside moving object cannot hide an outside candidate just by being larger.
- OpenCV's Kalman filter predicts the outside candidate's position; the closest
  candidate inside Track Gate is associated. This is not guaranteed identity.
- Three consecutive associated outside observations confirm the alarm. A target
  may first appear outside and trigger without ever being observed inside.
  Missing candidates, implausible jumps, or gaps over 0.25s reset confirmation.
  Predictions and stationary targets do not trigger new events.
- A line turns red and OUTSIDE MOTION A/B is displayed while a confirmed moving
  candidate remains outside it. One continuous outside episode creates one event
  per violated line, not a screenshot on every frame. Returning inside or losing
  the track rearms confirmation, with a 0.5s per-line event cooldown.
- A white shuttle against a white line may have too little contrast and be missed.
  This strict prototype prefers a missed event over bridging an unseen movement.

Target Brightness, Motion Difference and Minimum/Maximum Area tune candidates.
Track Gate is in pixels and must be tuned to resolution, speed and frame rate.
Larger values tolerate faster movement but increase mistaken associations.
White-Line Mask shows the last automatic detection mask, not a continuous analysis
after calibration is locked; manual calibration may leave that view blank.

## Event Snapshots

Every new outside-motion event saves the current annotated frame as a JPEG with the
detected lines, candidate/track overlays, event timestamp and a red marker at the
observed outside candidate center. This is the frame that confirmed outside
motion, not a physical ground-contact instant.
The detector still uses candidate box centers; snapshots do not change that logic.

The Event Snapshots section updates automatically. Click a thumbnail to open
the full image in a new tab, or Download to save it to the phone/PC. Images remain
available after service restarts, although the live event count resets.

Default directory: `/home/scotty/bad_detector/snapshots`.
Only the newest 50 feature-generated screenshots are retained; older generated
screenshots are automatically removed when a new one is saved. Existing photos,
calibration, and unrelated files in this directory are not pruned. Saved screenshots
are excluded from Git. Use `--snapshots /path/to/folder` to choose another directory.
The local web server exposes those screenshots to clients that can reach it, so
keep it on a trusted network. No files outside the snapshot directory are served.

Saving is synchronous and may briefly reduce processing FPS on a Pi. If encoding
or writing fails (for example, SD card full), detection continues and the page shows
an error instead of pretending that an image was saved. One event produces one
screenshot, not a new screenshot for every frame during the red-line indicator.
New screenshots use an `outside_` filename prefix. Older `crossing_` screenshots
are retained and labeled Crossing separately. These are image-plane outside-motion
records, not automatic ground-contact OUT decisions.

## Stop Line Mode

If running manually, press Ctrl+C. To stop the boot service for this session:

```bash
sudo systemctl stop bad-lines
```

To also disable future boot startup, use `sudo systemctl disable --now bad-lines`.
Legacy photo/desktop experiments have been removed from this repository.
`stream_server.py` remains a required shared camera/streaming module.
The installer still disables legacy services installed in /etc/systemd/system
on older Pis. Existing photos and saved calibration are not deleted.

## Local Tests

```powershell
python -B -m unittest -v test_snapshots.py test_line_detector.py test_line_service.py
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
- [systemd service configuration](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)
