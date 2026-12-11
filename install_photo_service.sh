#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/scotty/bad_detector"
SERVICE_NAME="bad-photos.service"

if [ ! -f "$PROJECT_DIR/capture_photos.py" ] || [ ! -f "$PROJECT_DIR/$SERVICE_NAME" ]; then
  echo "Copy capture_photos.py and $SERVICE_NAME to $PROJECT_DIR first."
  exit 1
fi

if ! /usr/bin/python3 -c 'import cv2' >/dev/null 2>&1; then
  echo "Install OpenCV for the system Python first:"
  echo "  sudo apt update"
  echo "  sudo apt install -y python3-opencv"
  exit 1
fi

echo "Switching to photo mode: stopping and disabling the old video autostart."
echo "Also stop any stream_server.py you started manually (Ctrl+C in that terminal)."
if sudo systemctl cat bad-detector.service >/dev/null 2>&1; then
  sudo systemctl disable --now bad-detector.service
fi

sudo cp "$PROJECT_DIR/$SERVICE_NAME" "/etc/systemd/system/$SERVICE_NAME"
sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"
sudo systemctl restart "$SERVICE_NAME"

echo "Photo mode enabled now and on future boots; no network required."
echo "Photos: $PROJECT_DIR/photos/YYYY-MM-DD/"
echo "Check the first saved photo: journalctl -u bad-photos -n 20 --no-pager"
sudo systemctl --no-pager status "$SERVICE_NAME"
