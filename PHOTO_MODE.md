# Photo Mode

For scotty on Mercourier, with the project at /home/scotty/bad_detector.
This is an alternative to the live video service, not an addition to it.

- First photo: after startup and about two seconds of camera warmup.
- Following photos: approximately every 300 seconds (five minutes).
- Output: photos/YYYY-MM-DD/HH-MM-SS_microseconds_random.jpg inside the project.
- Original frames, no detection boxes, text, or resizing. Requests 1280x800 MJPG.
- Retries camera/save failures every 15 seconds. No Wi-Fi or phone required.
- Photos accumulate; nothing is automatically deleted. Check SD card space.
- Dates use the Pi's local clock. Check `date` before leaving; offline dates may be wrong.
- This samples court views, not shuttle impacts. Five-minute stills cannot capture a rally.

## Copy From Windows

```powershell
cd D:\Project\bad_detector
scp capture_photos.py bad-photos.service install_photo_service.sh scotty@<pi-ip>:~/bad_detector/
```

## Install On Pi

Stop any manually running stream_server.py with Ctrl+C first.
The installer stops and disables the old bad-detector video service.
It uses system Python, so there is no need to activate venv.

```bash
cd ~/bad_detector
sudo apt update
sudo apt install -y python3-opencv
bash install_photo_service.sh
```

Installation starts taking photos immediately and enables future boot startup.
Before taking the Pi to the court, reboot once and check a new photo was saved:

```bash
sudo reboot
```

Reconnect after reboot:

```bash
journalctl -u bad-photos -n 20 --no-pager
find ~/bad_detector/photos -type f -name '*.jpg' | sort | tail
df -h ~
```

## One-Photo Test

Stop automatic photo mode and video mode before testing manually:

```bash
sudo systemctl stop bad-photos
sudo systemctl stop bad-detector
cd ~/bad_detector
/usr/bin/python3 capture_photos.py --once
sudo systemctl start bad-photos
```

If the camera is not /dev/video0, check `v4l2-ctl --list-devices`, then change
`--device` in bad-photos.service and run the installer again.

## Download Photos

Run in Windows PowerShell:

```powershell
scp -r scotty@<pi-ip>:~/bad_detector/photos D:\Project\bad_detector\
```

## Stop Or Return To Video Mode

Stop photo autostart (does not delete photos):

```bash
sudo systemctl disable --now bad-photos
```

Return to the previously installed video autostart:

```bash
sudo systemctl enable --now bad-detector
```

Do not run either camera script manually while the other one is running.
Use `sudo shutdown -h now` and wait for shutdown before disconnecting power.

## References

- [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- [systemd unit dependencies and conflicts](https://www.freedesktop.org/software/systemd/man/latest/systemd.unit.html)
