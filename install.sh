#!/usr/bin/env bash
# DoorWatch installer for Raspberry Pi OS (Bookworm or Trixie, 64-bit)
#
# Usage:
#   ./install.sh                         create ./venv and install everything
#                                        (building dlib takes 30-60 min the first time)
#   ./install.sh --copy-venv /path/venv  copy an existing venv that already has
#                                        face_recognition/dlib (takes ~1 min)
#   ./install.sh --service               also install + start DoorWatch as a service
#
# Options can be combined.

set -e
cd "$(dirname "$0")"
DIR="$(pwd)"
VENV="$DIR/venv"
COPY_FROM=""
SERVICE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --copy-venv) COPY_FROM="$(cd "$2" && pwd)"; shift 2 ;;
        --service)   SERVICE=1; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

ok()   { echo -e "\033[0;32m[OK]\033[0m $1"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $1"; }

echo "=== DoorWatch installer ==="

# 1. Python environment ---------------------------------------------------------
if [ -x "$VENV/bin/python" ]; then
    ok "Using existing venv at $VENV"
elif [ -n "$COPY_FROM" ]; then
    echo "Copying venv from $COPY_FROM ..."
    cp -a "$COPY_FROM" "$VENV"
    # venv scripts contain their own absolute path - point them at the new location
    grep -rlI --null "$COPY_FROM" "$VENV/bin" "$VENV/pyvenv.cfg" 2>/dev/null \
        | xargs -0 -r sed -i "s#$COPY_FROM#$VENV#g"
    ok "Venv copied to $VENV"
else
    echo "Installing system packages (needs sudo) ..."
    sudo apt update
    sudo apt install -y python3-venv python3-dev cmake build-essential \
        libopenblas-dev liblapack-dev v4l-utils
    python3 -m venv --system-site-packages "$VENV"
    ok "Created venv at $VENV"
    warn "Building dlib can take 30-60 minutes. Don't interrupt it."
fi

"$VENV/bin/python" -m pip install -q -r requirements.txt
ok "Python packages installed"

# 2. Check everything imports ---------------------------------------------------
"$VENV/bin/python" - <<'EOF'
import importlib
for mod in ("cv2", "face_recognition", "flask", "flask_socketio", "requests", "gpiozero", "ai_edge_litert"):
    try:
        importlib.import_module(mod)
        print(f"  [OK] {mod}")
    except Exception as e:
        print(f"  [FAIL] {mod}: {e}")
EOF

# 3. Settings file --------------------------------------------------------------
mkdir -p data/known_faces data/captures
if [ ! -f doorwatch.env ]; then
    cp doorwatch.env.example doorwatch.env
    ok "Created doorwatch.env (edit it to change pins, enable the PIR, add phone alerts)"
fi
chmod +x run.sh vlm.sh llm.sh update.sh

# 4. Optional service -----------------------------------------------------------
if [ "$SERVICE" = 1 ]; then
    sudo tee /etc/systemd/system/doorwatch.service > /dev/null <<EOF
[Unit]
Description=DoorWatch smart doorbell
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$DIR
ExecStart=$VENV/bin/python $DIR/app.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable --now doorwatch
    ok "DoorWatch service started (logs: journalctl -u doorwatch -f)"
fi

echo ""
echo "Done. Start DoorWatch with:  ./run.sh"
echo "Then open:  http://$(hostname -I | awk '{print $1}'):5000"
