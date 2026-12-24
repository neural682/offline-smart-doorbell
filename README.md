# DoorWatch

An offline smart doorbell for a Raspberry Pi 4 with a USB webcam. All models run on the Pi.

**What it does**
- **Notices visitors by itself.** The camera watches the door (a cheap motion check first, then a person detector), so no sensor is needed. The doorbell button means "they rang".
- **Recognizes people.** Every visit is one of: a **name** (known person), **Unknown person**, **Person, face not visible**, or **No one**. During the first seconds of a visit it keeps looking for a better photo, so someone walking up with their head turned is upgraded once their face shows.
- **Remembers unknown visitors.** Unknown faces are grouped: *"Unknown visitor U3 is back (4th visit)"*. Give U3 a name with one click and they become a known person.
- **Describes visitors** in one sentence (*"a man in a red jacket carrying a box"*) using a small vision-language model.
- **Spots deliveries and watches the package.** After a delivery it checks the doorstep: *"📦 Package left at the door"*, then *"picked up by Zoya"* or *"⚠️ taken, last person at the door: unknown visitor U2"*.
- **Loitering alert** when someone stays at the door (default 60 s) without ringing.
- **Answers questions about past visits**: *"Did a package arrive today?"*, *"Was any unknown person here more than once?"*. Common questions (last visitor, who came, packages, repeat visitors) are answered straight from the visit log, instantly and exactly; anything else goes to the small text model.
- **Daily summary** of the day's visits (default 21:00).
- Live web page for phone or laptop, a visit log (`data/visitors.csv`) and optional phone alerts.

## Models (all on the Pi)

| Job | Model | Runs with | Size |
|---|---|---|---|
| Person detection | SSD MobileNet v2 (COCO), int8-quantized | LiteRT (TensorFlow Lite) | 6 MB |
| Face detection | YuNet CNN (dlib HOG as a backup for close-ups) | OpenCV (ONNX) | 0.3 MB |
| Face recognition | dlib ResNet face embeddings (128 numbers per face) | dlib | 22 MB |
| Descriptions, delivery and package checks, photo questions | SmolVLM-500M, 8-bit | llama.cpp | ~0.5 GB |
| Questions about past visits, daily summary | Qwen2.5-0.5B, 4-bit (optional) | llama.cpp | ~0.4 GB |

```
camera ─► motion check ─► person detector ─► face detector ─► face embeddings ─► known / unknown memory
   │                                                                        │
   └─ visit = from arrival until they leave (best photo, ring, loitering)   ▼
                                       snapshot + visitors.csv + web page + alerts
                                                     │
                     SmolVLM: description, delivery? ─► package watch on the doorstep
                     Qwen2.5: questions about the log, daily summary
```

## Hardware

| Part | Connection |
|---|---|
| USB webcam | any USB port (found automatically) |
| Push button (optional) | GPIO17 (pin 11) and GND (pin 9) |
| PIR sensor (optional) | VCC → 5V (pin 2), GND → pin 6, OUT → GPIO27 (pin 13); set `PIR_ENABLED=1` |

## Install

```bash
git clone https://github.com/neural682/offline-smart-doorbell ~/doorwatch
cd ~/doorwatch
./install.sh                          # fresh install (builds dlib: 30-60 min)
./install.sh --copy-venv /path/venv   # or copy a venv that already has face_recognition
```

**Updating** to a new version (keeps your data, settings, venv and downloaded models):
```bash
cd ~ && rm -rf /tmp/dwu && unzip -q doorwatch.zip -d /tmp/dwu && /tmp/dwu/doorwatch/update.sh
```

## Run

Use **tmux** so everything keeps running if SSH disconnects (`Ctrl+b` then `d` to leave a window, `tmux attach -t NAME` to return).

```bash
tmux new -s doorwatch      # 1. the doorbell
cd ~/doorwatch && ./run.sh

tmux new -s vlm            # 2. vision model (optional; first run downloads it)
cd ~/doorwatch && ./vlm.sh

tmux new -s llm            # 3. text model (optional; first run downloads it)
cd ~/doorwatch && ./llm.sh
```
Open `http://<Pi IP>:5000` (find the IP with `hostname -I`). DoorWatch notices the models when they start; the status bar shows which are running. Without the text model, history questions use the vision model's server (answers are weaker).

The language models need llama.cpp, built once (20-40 min):
```bash
cd ~ && git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release -j3 --target llama-server
```

## Add known people

Stand in front of the webcam, type the name and click **📸 Add from camera** 3-5 times (turn your head a little each time). Or upload photos, or name a remembered unknown visitor under **Unknown Visitors**.

## Measure performance

```bash
./venv/bin/python benchmark.py
```
Runs every detector on the saved snapshots and prints how often each finds a person/face and its average time on this Pi (`data/benchmark.csv` has the details). The web page also shows each model's time for every visit, and the status bar shows how many camera frames the motion check skipped.

## Settings

Edit `doorwatch.env` (see `doorwatch.env.example` for everything), then restart DoorWatch. The most useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `CAMERA_TRIGGER` | `1` | Start visits when the camera sees a person |
| `LOITER_SECONDS` | `60` | Loitering alert after this long without ringing |
| `ABSENCE_SECONDS` | `8` | A visit ends when nobody has been seen for this long |
| `CAMERA_INDEX` | `-1` | Camera number; `-1` finds it automatically |
| `TOLERANCE` | `0.5` | Known-person matching; lower is stricter. The log shows each face's distance to the nearest known person, to help tune it |
| `UNKNOWN_MATCH` | `0.55` | How similar two unknown faces must be to count as the same visitor |
| `PACKAGE_CHECK_SECONDS` | `120` | How often the doorstep is checked while a package waits |
| `SUMMARY_TIME` | `21:00` | Daily summary alert (empty = off) |
| `PUSHOVER_TOKEN` / `PUSHOVER_USER` | empty | Phone alerts (needs internet) |

## Files

```
doorwatch/
├── app.py              web page and API
├── dw/                 the doorbell: camera watch, visits, models, memory, alerts
├── models/             person detector (.tflite), face detector (.onnx); vlm/ and llm/ after download
├── run.sh  vlm.sh  llm.sh  install.sh  update.sh
├── get_model.py        downloads the language models (used by vlm.sh / llm.sh)
├── benchmark.py        measures the detectors on saved snapshots
├── prompt_test.py      compares description prompts on your snapshots (vision model running)
├── test_inputs.py      button + PIR test
├── templates/ static/  web page
└── data/               known_faces/, captures/ (raw/ = without boxes), unknown/, visitors.csv
```

## Limits worth knowing

- The camera trigger needs light; at night it needs an IR camera or a lamp.
- A poster or TV showing a person can start a visit.
- Small language models can be wrong, especially when counting or reading small text. Package checks are confirmed twice before alerting.
- Recognition needs a mostly front-facing face; side views are usually "Unknown person".

## Troubleshooting

| Problem | Fix |
|---|---|
| "Camera ✗" | `ls /dev/video*`; replug the webcam; set `CAMERA_INDEX` |
| `GPIO busy` or `Port 5000 is in use` | An old DoorWatch is still running: `pkill -f "python app.py"` |
| Visits start too often | Raise `PRESENCE_CONFIRM` or `PERSON_THRESHOLD` |
| Known person shows "Unknown" | Add more photos from the camera, or raise `TOLERANCE` to 0.55 |
| Strangers recognized as a known person | Lower `TOLERANCE` (e.g. 0.45); check the "nearest ... distance" numbers in the log |
| "Vision model off" | Start `./vlm.sh` in its own tmux window and wait until it is listening |
| Model download stops | Run `./vlm.sh` (or `./llm.sh`) again; it resumes |

## Project

Course project, UMass Amherst, Fall 2026, by Zoya Siddiqui and Vijay Rayavarapu. The original proposal is in [docs/PROPOSAL.md](docs/PROPOSAL.md).
