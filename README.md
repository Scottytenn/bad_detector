# Bad Detector

Raspberry Pi corner-line monitor using OpenCV. Detects two white stripes and
alarms when a bright moving candidate appears outside either calibrated line.
No previous inside observation or crossing is required. Events save annotated
screenshots for preview and download on the web page.
This is experimental: it does not reliably identify a shuttle, detect ground
contact, or judge IN/OUT. See [Line Mode](LINE_MODE.md) for calibration and tuning.

## Run On Pi

Assumes user `scotty` and project `/home/scotty/bad_detector`.
Update an existing Git checkout with `git pull --ff-only`. Do not delete the
project folder: it may contain photos, calibration or a virtual environment.

```bash
cd ~/bad_detector
sudo apt update
sudo apt install -y python3-opencv python3-flask
bash install_line_service.sh
```

Stop manually running camera programs with Ctrl+C before installation. The
installer starts line mode now and on future boots, and disables legacy
photo/video services. It preserves photos, calibration and network settings.
Open `http://<pi-ip>:5000` on a reachable local network. No venv activation needed.
Manual and boot startup default to 1280x720 MJPG with a requested 120 FPS.
After updating, rerun the installer to apply service changes. Recalibrate the
lines after changing resolution or camera framing; old calibration is preserved.

```bash
sudo systemctl status bad-lines --no-pager
sudo systemctl restart bad-lines
journalctl -u bad-lines -n 30 --no-pager
```

## Files

| File | Purpose |
| --- | --- |
| line_server.py | Application entry point and web API |
| line_detector.py | White-stripe detection, court-side calibration and outside-motion alerts |
| snapshot_store.py | Persistent event screenshots, capped at the latest 50 |
| line_page.html | Live view, calibration and settings |
| stream_server.py | Required shared camera, streaming and detector helpers |
| bad-lines.service | Boot-time service configuration |
| install_line_service.sh | Install the service and disable legacy modes |
| requirements.txt | Python dependencies |
| test_line_detector.py | Detection, tracking, calibration and API tests |
| test_snapshots.py | Screenshot capture, storage, downloads and retention tests |
| test_line_service.py | Boot-service configuration tests |
| verify_line_ui.py | Optional desktop/mobile browser checks with synthetic video |
| LINE_MODE.md | Detailed operating instructions |

Only line mode is maintained here. Legacy photo mode, desktop experiments,
hotspot setup helper and Python caches have been removed. Previously configured
hotspots are OS settings and are not removed by this repository cleanup.
The installer retains legacy service names only to stop old installed copies
from competing for the camera. It does not delete old system service files.

## Tests

In a Python environment with `requirements.txt` installed:

```bash
python -B -m unittest -v test_snapshots.py test_line_detector.py test_line_service.py
```
