#!/usr/bin/env bash
# Install a new DoorWatch version over an existing one, keeping your data,
# settings (doorwatch.env), venv and downloaded models.
#
# Usage (from the unpacked new version):
#     ./update.sh                 updates ~/doorwatch
#     ./update.sh /path/to/doorwatch
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HOME/doorwatch}"
if [ ! -d "$DEST" ]; then
    echo "No DoorWatch found at $DEST"; exit 1
fi
if [ "$SRC" = "$(cd "$DEST" && pwd)" ]; then
    echo "Run this from the unpacked new version, not from $DEST"; exit 1
fi
echo "Updating $DEST from $SRC ..."
# Code and the two small detection models. Never touches data/, venv/, doorwatch.env
# or the downloaded language models in models/vlm and models/llm.
for item in app.py benchmark.py prompt_test.py get_model.py install.sh run.sh vlm.sh llm.sh update.sh \
            test_inputs.py README.md requirements.txt doorwatch.env.example dw templates static; do
    if [ -e "$SRC/$item" ]; then
        rm -rf "$DEST/$item"
        cp -r "$SRC/$item" "$DEST/$item"
    fi
done
mkdir -p "$DEST/models"
cp "$SRC"/models/*.tflite "$SRC"/models/*.onnx "$DEST/models/"
rm -f "$DEST/get_vlm_model.py"   # replaced by get_model.py
chmod +x "$DEST"/*.sh
"$DEST/venv/bin/python" -m pip install -q -r "$DEST/requirements.txt" || true
echo "Done. Restart DoorWatch (Ctrl+C in its tmux window, then ./run.sh)."
