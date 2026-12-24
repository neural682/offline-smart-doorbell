#!/usr/bin/env python3
"""
Download the language models (GGUF files for llama-server) into models/vlm/ and
models/llm/. Needs internet once; resumes if the download breaks.

Usage:
    ./venv/bin/python get_model.py vlm-500m   # SmolVLM-500M vision model (~0.5 GB)
    ./venv/bin/python get_model.py vlm-256m   # SmolVLM-256M vision model (faster, ~0.3 GB)
    ./venv/bin/python get_model.py llm-0.5b   # Qwen2.5-0.5B text model (~0.4 GB)
    ./venv/bin/python get_model.py llm-1.5b   # Qwen2.5-1.5B text model (better, slower, ~1 GB)
"""
import sys
import time
from pathlib import Path

import requests

# name: (Hugging Face repo, folder, preferred quantization, needs an image projector)
MODELS = {
    "vlm-500m": ("ggml-org/SmolVLM-500M-Instruct-GGUF", "vlm/500m", "q8_0", True),
    "vlm-256m": ("ggml-org/SmolVLM-256M-Instruct-GGUF", "vlm/256m", "q8_0", True),
    "llm-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "llm/0.5b", "q4_k_m", False),
    "llm-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "llm/1.5b", "q4_k_m", False),
}


def pick_files(repo, quant, needs_mmproj):
    r = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=30)
    r.raise_for_status()
    names = [f["path"] for f in r.json() if f["path"].endswith(".gguf")]
    models = [n for n in names if not n.lower().startswith("mmproj") and "-of-" not in n]
    projs = [n for n in names if n.lower().startswith("mmproj")]
    # Prefer the quantized file (smaller and faster than 16-bit)
    model = next((n for n in models if quant in n.lower()), models[0] if models else None)
    files = [model]
    if needs_mmproj:
        mmproj = next((n for n in projs if "q8_0" in n.lower()), projs[0] if projs else None)
        files.append(mmproj)
    if not all(files):
        sys.exit(f"Could not find the model files in {repo}: {names}")
    return files


def download(repo, name, dest_dir):
    dest = dest_dir / name
    if dest.exists():
        print(f"  already have {name}")
        return dest
    part = dest.with_name(name + ".part")
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    for attempt in range(1, 11):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored the resume request
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                mode = "ab" if have else "wb"
                done, shown = have, -1
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        pct = int(done * 100 / total) if total else 0
                        if pct // 5 != shown:
                            shown = pct // 5
                            print(f"\r  {name}: {pct:3d}%  ({done / 1e6:.0f} MB)", end="", flush=True)
            print()
            break
        except requests.RequestException as e:
            print(f"\n  connection problem ({e}); retrying in 5 s ... [{attempt}/10]")
            time.sleep(5)
    else:
        sys.exit("Download failed - check the Pi's internet connection and run this again")
    part.rename(dest)
    return dest


def main():
    choice = (sys.argv[1] if len(sys.argv) > 1 else "vlm-500m").lower()
    if choice not in MODELS:
        sys.exit(f"Choose one of: {', '.join(MODELS)}")
    repo, folder, quant, needs_mmproj = MODELS[choice]
    dest_dir = Path(__file__).resolve().parent / "models" / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} into {dest_dir}")
    for name in pick_files(repo, quant, needs_mmproj):
        download(repo, name, dest_dir)
    print("Done.")


if __name__ == "__main__":
    main()
