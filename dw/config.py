"""
DoorWatch settings.

Settings come from doorwatch.env (KEY=value lines in the DoorWatch folder) or
from environment variables. Environment variables win.
"""
import os
import re
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = re.split(r"\s+#", value, maxsplit=1)[0]  # drop inline comments
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(BASE_DIR / "doorwatch.env")


def env_str(name, default):
    return os.environ.get(name, default)


def env_int(name, default):
    return int(os.environ.get(name, default))


def env_float(name, default):
    return float(os.environ.get(name, default))


def env_bool(name, default):
    return str(os.environ.get(name, default)).strip().lower() in ("1", "true", "yes", "on")


class Config:
    # ---- Paths
    BASE_DIR = BASE_DIR
    DATA_DIR = BASE_DIR / "data"
    KNOWN_FACES_DIR = DATA_DIR / "known_faces"
    CAPTURES_DIR = DATA_DIR / "captures"          # snapshots with boxes drawn
    RAW_DIR = CAPTURES_DIR / "raw"                # the same snapshots without boxes
    UNKNOWN_DIR = DATA_DIR / "unknown"            # face crops of unknown visitors
    ENCODINGS_FILE = DATA_DIR / "encodings.pkl"
    LOG_FILE = DATA_DIR / "visitors.csv"
    MODELS_DIR = BASE_DIR / "models"
    PERSON_MODEL = MODELS_DIR / "person_ssd_mobilenet_v2_int8.tflite"
    FACE_MODEL = MODELS_DIR / "face_yunet.onnx"

    # ---- Triggers
    CAMERA_TRIGGER = env_bool("CAMERA_TRIGGER", True)    # start a visit when a person appears
    WATCH_FPS = env_float("WATCH_FPS", 2)                # camera checks per second
    MOTION_PIXELS = env_float("MOTION_PIXELS", 0.01)     # fraction of pixels that must change
    PRESENCE_CONFIRM = env_int("PRESENCE_CONFIRM", 2)    # person seen in N checks in a row
    ABSENCE_SECONDS = env_float("ABSENCE_SECONDS", 8)    # visit ends after this long unseen
    BEST_SHOT_SECONDS = env_float("BEST_SHOT_SECONDS", 15)  # keep looking for a better face
    LOITER_SECONDS = env_float("LOITER_SECONDS", 60)     # alert if someone stays this long
    MAX_VISIT_SECONDS = env_float("MAX_VISIT_SECONDS", 0)  # >0: split visits longer than this
    WATCH_LOG = env_bool("WATCH_LOG", True)               # log why visits start and end
    BUTTON_ENABLED = env_bool("BUTTON_ENABLED", True)
    BUTTON_PIN = env_int("BUTTON_PIN", 17)               # physical pin 11, other leg to GND
    PIR_ENABLED = env_bool("PIR_ENABLED", False)
    PIR_PIN = env_int("PIR_PIN", 27)                     # physical pin 13
    MOTION_COOLDOWN = env_float("MOTION_COOLDOWN", 30)

    # ---- Camera
    CAMERA_INDEX = env_int("CAMERA_INDEX", -1)           # -1 = try 0..4 automatically
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480

    # ---- Detection
    PERSON_DETECTION = env_bool("PERSON_DETECTION", True)
    PERSON_THRESHOLD = env_float("PERSON_THRESHOLD", 0.5)
    FACE_DETECTOR = env_str("FACE_DETECTOR", "yunet").lower()  # "yunet" (CNN) or "hog"
    FACE_THRESHOLD = env_float("FACE_THRESHOLD", 0.6)
    MIN_FACE_SIZE = 24
    DETECT_SCALE = env_float("DETECT_SCALE", 1.0)        # HOG only

    # ---- Recognition
    TOLERANCE = env_float("TOLERANCE", 0.5)              # lower = stricter matching
    UNKNOWN_MATCH = env_float("UNKNOWN_MATCH", 0.55)     # same unknown visitor if closer
    MAX_PHOTO_SIZE = 1024

    # ---- Vision-language model (./vlm.sh) and text model (./llm.sh)
    VLM_URL = env_str("VLM_URL", "http://127.0.0.1:8080")
    LLM_URL = env_str("LLM_URL", "http://127.0.0.1:8081")
    VLM_MAX_TOKENS = env_int("VLM_MAX_TOKENS", 60)
    VLM_IMAGE_SIZE = env_int("VLM_IMAGE_SIZE", 512)
    VLM_TIMEOUT = env_float("VLM_TIMEOUT", 240)
    DESCRIBE_VISITS = env_bool("DESCRIBE_VISITS", True)  # one-sentence description per visit
    DELIVERY_CHECK = env_bool("DELIVERY_CHECK", True)
    PACKAGE_WATCH = env_bool("PACKAGE_WATCH", True)
    PACKAGE_CHECK_SECONDS = env_float("PACKAGE_CHECK_SECONDS", 120)

    # ---- Daily summary
    SUMMARY_TIME = env_str("SUMMARY_TIME", "21:00")      # empty = no automatic summary

    # ---- Phone alerts via Pushover (optional; needs internet)
    PUSHOVER_TOKEN = env_str("PUSHOVER_TOKEN", "")
    PUSHOVER_USER = env_str("PUSHOVER_USER", "")
    PUBLIC_URL = env_str("PUBLIC_URL", "")

    # ---- Web server
    HOST = "0.0.0.0"
    PORT = env_int("PORT", 5000)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)
