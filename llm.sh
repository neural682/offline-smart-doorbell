#!/usr/bin/env bash
# Start the small text model (Qwen2.5) that answers questions about past visits and
# writes the daily summary. Optional: without it, the vision model's server is used.
# Run it in its own tmux window:
#     tmux new -s llm      then      ./llm.sh        (or ./llm.sh 1.5b for better answers)
cd "$(dirname "$0")"
SIZE="${1:-0.5b}"
SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
DIR="models/llm/$SIZE"

if curl -s --max-time 2 http://127.0.0.1:8081/health | grep -q ok; then
    echo "The text model is already running on port 8081 - nothing to do."
    echo "To restart it: stop the old one (tmux attach -t llm, then Ctrl+C) or: pkill -f 'port 8081'"
    exit 0
fi
if [ ! -x "$SERVER" ]; then
    echo "llama-server not found at $SERVER"
    exit 1
fi
MODEL=$(ls "$DIR"/*.gguf 2>/dev/null | head -1)
if [ -z "$MODEL" ]; then
    echo "Model file not found in $DIR - downloading (needs internet, once) ..."
    ./venv/bin/python get_model.py "llm-$SIZE" || exit 1
    MODEL=$(ls "$DIR"/*.gguf 2>/dev/null | head -1)
fi
echo "Starting Qwen2.5 ($SIZE): $MODEL"
echo "DoorWatch uses it at http://127.0.0.1:8081 (Ctrl+C to stop)"
exec "$SERVER" -m "$MODEL" --host 127.0.0.1 --port 8081 -c 4096 -t 3
