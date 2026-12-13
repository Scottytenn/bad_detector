#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/scotty/bad_detector"
SERVICE_NAME="bad-lines.service"

for file in line_server.py line_detector.py snapshot_store.py line_page.html stream_server.py "$SERVICE_NAME"; do
  if [ ! -r "$PROJECT_DIR/$file" ]; then
    echo "Missing or unreadable: $PROJECT_DIR/$file"
    echo "Copy the line-mode files into $PROJECT_DIR first."
    exit 1
  fi
done

if ! /usr/bin/python3 -B -c 'import cv2; import flask' >/dev/null 2>&1; then
  echo "Install dependencies for the system Python first:"
  echo "  sudo apt update"
  echo "  sudo apt install -y python3-opencv python3-flask"
  exit 1
fi

# Import and argument checks must succeed before stopping the working camera services.
/usr/bin/python3 -B "$PROJECT_DIR/line_server.py" --help >/dev/null

echo "Stop any manually started camera program with Ctrl+C before continuing."
echo "Switching to line mode; existing photos and calibration will be kept."
sudo install -m 0644 "$PROJECT_DIR/$SERVICE_NAME" "/etc/systemd/system/$SERVICE_NAME"
sudo systemctl daemon-reload

for old_service in bad-photos.service bad-detector.service; do
  if sudo systemctl cat "$old_service" >/dev/null 2>&1; then
    sudo systemctl disable --now "$old_service"
  fi
done

sudo systemctl enable "$SERVICE_NAME"
sudo systemctl restart "$SERVICE_NAME"

echo "Line mode enabled now and on future boots."
echo "Open http://<pi-ip>:5000 from your local network."
echo "Logs: journalctl -u bad-lines -n 30 --no-pager"
sudo systemctl --no-pager status "$SERVICE_NAME"
