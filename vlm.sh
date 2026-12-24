#!/usr/bin/env bash
# Start the vision-language model (SmolVLM) that describes visitors and answers
# questions about snapshots. Run it in its own tmux window:
#     tmux new -s vlm      then      ./vlm.sh        (or ./vlm.sh 256m for the faster one)
cd "$(dirname "$0")"
SIZE="${1:-500m}"
SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
DIR="models/vlm/$SIZE"

if curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok; then
    echo "The vision model is already running on port 8080 - nothing to do."
    echo "To restart it: stop the old one (tmux attach -t vlm, then Ctrl+C) or: pkill -f 'port 8080'"
    exit 0
fi
if [ ! -x "$SERVER" ]; then
    echo "llama-server not found at $SERVER"
    echo "Build llama.cpp first (see README), or set LLAMA_SERVER=/path/to/llama-server"
    exit 1
fi
find_files() {
    MODEL=$(ls "$DIR"/*.gguf 2>/dev/null | grep -v '/mmproj' | head -1)
    MMPROJ=$(ls "$DIR"/mmproj*.gguf 2>/dev/null | head -1)
}
find_files
if [ -z "$MODEL" ] || [ -z "$MMPROJ" ]; then
    echo "Model files not found in $DIR - downloading (needs internet, once) ..."
    ./venv/bin/python get_model.py "vlm-$SIZE" || exit 1
    find_files
fi
echo "Starting SmolVLM ($SIZE): $MODEL"
echo "DoorWatch uses it at http://127.0.0.1:8080 (Ctrl+C to stop)"
exec "$SERVER" -m "$MODEL" --mmproj "$MMPROJ" --host 127.0.0.1 --port 8080 -c 4096 -t 4
