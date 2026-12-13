# Corner Line Crossing Mode

Experimental OpenCV prototype. It finds two white stripes meeting at a visible
foreground corner and detects a tracked narrow-end head candidate crossing their
centerlines in the image. It does NOT identify the shuttle with a trained model,
detect first ground contact, or make IN/OUT calls. Shoes, rackets and changing
reflections can produce false detections. A missed or occluded target can produce
a missed crossing. Inspect the overlays before trusting any candidate event.

## Copy From Windows

```powershell
cd D:\Project\bad_detector
scp line_server.py line_detector.py head_detector.py line_page.html stream_server.py bad-lines.service install_line_service.sh scotty@<pi-ip>:~/bad_detector/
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

## Head Candidates And Crossings

Start with an empty, stable camera view, without a shuttle or hand already in
the image. The first 30 frames initialize the background without allowing head
events; the page shows `warming` during this period. Only background-like pixels
are slowly updated afterward. Large lighting changes or moving the camera can
invalidate this background; restart the service with the scene clear if necessary.

1. Bright, changing pixels seed motion regions. Their contour areas use the existing
   Minimum/Maximum Area sliders. Thin motion slivers are allowed: the motion mask
   is not assumed to contain the complete shuttle or its head.
2. Up to eight seeds get expanded ROIs in the original grayscale frame. Difference
   from the empty-scene background recovers foreground of either brightness
   polarity, so a dim head can be found next to bright feathers. A small closing
   operation joins nearby gaps. The connected silhouette overlapping the seed is
   extracted; foreground cut off by the ROI/image edge is rejected.
3. OpenCV PCA estimates the whole silhouette's long axis. Widths are sampled along
   it, excluding extreme tips. The two end regions must have a median width ratio
   no greater than 0.65. The narrower end must also have sufficient pixels, a compact
   aspect ratio and a reasonably rounded contour. Small, symmetric, clipped or
   pointed shapes return no head rather than guessing an endpoint.
4. The mean position of the narrow-end foreground pixels is the head candidate.
   This is not the box center, the brightest point, the image's lowest point, or a
   first ground-contact point. HEAD? marks a new candidate; HEAD marks a temporally
   confirmed track. Shape quality is a heuristic score, not a calibrated probability.
5. Kalman prediction associates head positions, with position, orientation and size
   continuity gates. Initial acquisition requires a single head candidate. Multiple
   similarly close matches are uncertain. A track needs three observations before
   crossing events are allowed.
6. No head, a missing match, a large jump, a direction/size discontinuity, or a gap
   over 0.25s resets the head track and both side anchors. There is NO fallback to
   the box center or predicted point. Reacquisition starts a new track, not a path
   across an uncertain gap.
7. Firm head observations on opposite sides outside Crossing Margin must intersect
   the finite calibrated segment. A valid event flashes that line red for two seconds
   while the head remains confirmed, shows HEAD CROSSING A/B, and enters the recent
   event list. Both directions are reported, with a 0.5s per-line cooldown.

This heuristic is deliberately conservative and will miss small/distant, blurred,
occluded, end-on or poorly segmented shuttles. Hands and background clutter can
still create plausible false shapes. It is not guaranteed shuttle identification
and must not be used as an automatic line-call system. Old event-list entries
remain visible as history even when the current head becomes uncertain.

Target Brightness, Motion Difference and Minimum/Maximum Area tune motion seeds.
Track Gate is in pixels and must be tuned to resolution, speed and frame rate.
Larger values tolerate faster movement but increase mistaken associations.
White-Line Mask shows the last automatic detection mask, not a continuous analysis
after calibration is locked; manual calibration may leave that view blank.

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
python -B -m unittest -v test_head_detector.py test_line_detector.py test_line_service.py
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
