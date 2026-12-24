"""
Camera and the three on-device vision models:
  - person detection: SSD MobileNet v2 (COCO), int8 TFLite, run with LiteRT
  - face detection:   YuNet CNN (ONNX, OpenCV), dlib HOG as a backup
  - face recognition: dlib ResNet embeddings (128 numbers per face)
"""
import pickle
import shutil
import threading
import time
from datetime import datetime

import cv2
import face_recognition
import numpy as np

from .config import Config, log


# =============================================================================
# CAMERA  (a background thread always holds the latest frame)
# =============================================================================
class Camera:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        indices = [Config.CAMERA_INDEX] if Config.CAMERA_INDEX >= 0 else range(5)
        for i in indices:
            cap = cv2.VideoCapture(i)
            if cap.isOpened() and cap.read()[0]:
                self.cap = cap
                log(f"[OK] Camera opened at /dev/video{i}")
                break
            cap.release()
        if self.cap is None:
            log("[ERROR] No camera found - check `ls /dev/video*` and the USB cable")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            with self.lock:
                self.frame = frame

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def jpeg(self, quality=70):
        frame = self.get_frame()
        if frame is None:
            return None
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def stop(self):
        self.running = False
        time.sleep(0.2)
        if self.cap is not None:
            self.cap.release()


# =============================================================================
# PERSON DETECTION  -  SSD MobileNet v2 (COCO), int8-quantized TFLite model
# =============================================================================
class PersonDetector:
    COCO_PERSON = 0

    def __init__(self):
        self.interpreter = None
        self.lock = threading.Lock()
        self.name = "off"
        if not Config.PERSON_DETECTION:
            log("[INFO] Person detection off (PERSON_DETECTION=0)")
            return
        try:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                from tflite_runtime.interpreter import Interpreter
            it = Interpreter(model_path=str(Config.PERSON_MODEL), num_threads=4)
            it.allocate_tensors()
            self.input = it.get_input_details()[0]
            # Outputs of the built-in SSD post-processing op: boxes, classes, scores, count
            self.outputs = sorted(it.get_output_details(), key=lambda o: o["name"])
            _, self.in_h, self.in_w, _ = self.input["shape"]
            self.interpreter = it
            self.name = "SSD MobileNet v2 int8 (TFLite)"
            log(f"[OK] Person detector: {self.name}, input {self.in_w}x{self.in_h}")
        except Exception as e:
            log(f"[WARN] Person detector not available ({e}). "
                "Install it with: ./venv/bin/python -m pip install ai-edge-litert")

    def detect(self, frame):
        """Returns a list of {"box": (x1, y1, x2, y2), "score": float} for each person."""
        if self.interpreter is None:
            return []
        x = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (self.in_w, self.in_h))
        x = np.expand_dims(x, 0)
        if self.input["dtype"] == np.float32:
            x = (x.astype(np.float32) - 127.5) / 127.5
        with self.lock:
            self.interpreter.set_tensor(self.input["index"], x.astype(self.input["dtype"]))
            self.interpreter.invoke()
            boxes, classes, scores, count = (self.interpreter.get_tensor(o["index"])[0]
                                             for o in self.outputs)
        h, w = frame.shape[:2]
        people = []
        for i in range(int(count)):
            if int(classes[i]) == self.COCO_PERSON and scores[i] >= Config.PERSON_THRESHOLD:
                y1, x1, y2, x2 = boxes[i]
                people.append({"box": (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)),
                               "score": round(float(scores[i]), 2)})
        return people


# =============================================================================
# FACE DETECTION  -  YuNet (small CNN, ONNX) with dlib HOG as a fallback
# Faces are returned as (top, right, bottom, left), the format dlib uses.
# =============================================================================
# dlib can crash if two threads use it at the same time, so every dlib call
# goes through this lock.
DLIB_LOCK = threading.Lock()


class FaceDetector:
    def __init__(self):
        self.yunet = None
        self.lock = threading.Lock()
        if Config.FACE_DETECTOR == "yunet":
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(Config.FACE_MODEL), "", (320, 320), Config.FACE_THRESHOLD, 0.3, 50)
            except Exception as e:
                log(f"[WARN] YuNet face detector failed to load ({e}) - using HOG instead")
        self.name = "YuNet CNN (ONNX)" if self.yunet is not None else "dlib HOG"
        log(f"[OK] Face detector: {self.name}")

    def detect(self, img_bgr, allow_fallback=True):
        """YuNet first. If it finds nothing (e.g. a face filling the whole frame),
        optionally try HOG as a backup."""
        if self.yunet is None:
            return self.detect_hog(img_bgr)
        faces = self.detect_yunet(img_bgr)
        if not faces and allow_fallback:
            faces = self.detect_hog(img_bgr)
        return faces

    def detect_yunet(self, img_bgr):
        h, w = img_bgr.shape[:2]
        with self.lock:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(img_bgr)
        out = []
        for f in ([] if faces is None else faces):
            x, y, fw, fh = (int(v) for v in f[:4])
            if fw < Config.MIN_FACE_SIZE or fh < Config.MIN_FACE_SIZE:
                continue
            top, left = max(0, y), max(0, x)
            bottom, right = min(h, y + fh), min(w, x + fw)
            if bottom - top > 0 and right - left > 0:
                out.append((top, right, bottom, left))
        return out

    def detect_hog(self, img_bgr):
        s = Config.DETECT_SCALE
        small = img_bgr if s == 1 else cv2.resize(img_bgr, (0, 0), fx=s, fy=s)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        with DLIB_LOCK:
            locs = face_recognition.face_locations(rgb, model="hog")
        return [tuple(int(v / s) for v in loc) for loc in locs]


# =============================================================================
# FACE RECOGNITION  -  dlib ResNet face embeddings (128 numbers per face)
# =============================================================================
def prepare_photo(img_bgr):
    """Shrink large photos and return (bgr, rgb). dlib wants a contiguous RGB array."""
    h, w = img_bgr.shape[:2]
    scale = Config.MAX_PHOTO_SIZE / max(h, w)
    if scale < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return img_bgr, rgb


def face_area(loc):
    top, right, bottom, left = loc
    return (bottom - top) * (right - left)


class FaceEngine:
    IMAGE_TYPES = (".jpg", ".jpeg", ".png")

    def __init__(self, detector):
        self.detector = detector
        self.lock = threading.Lock()
        self.known_encodings = []
        self.known_names = []
        self.load_encodings()

    def load_encodings(self):
        if Config.ENCODINGS_FILE.exists():
            with open(Config.ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
            self.known_encodings = data.get("encodings", [])
            self.known_names = data.get("names", [])
            log(f"[OK] Loaded {len(self.known_names)} face encodings "
                f"({len(set(self.known_names))} people)")
        elif any(Config.KNOWN_FACES_DIR.glob("*/*")):
            self.build_encodings()
        else:
            log("[INFO] No known faces yet - add some from the web page")

    def _save(self):
        Config.ENCODINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(Config.ENCODINGS_FILE, "wb") as f:
            pickle.dump({"encodings": self.known_encodings, "names": self.known_names}, f)

    def _encode_largest_face(self, img_bgr):
        """Returns (encoding, None) or (None, error message)."""
        img_bgr, rgb = prepare_photo(img_bgr)
        locations = self.detector.detect(img_bgr)
        if not locations:
            return None, "No face found - use a clear, front-facing photo"
        largest = max(locations, key=face_area)
        with DLIB_LOCK:
            encodings = face_recognition.face_encodings(rgb, [largest])
        return (encodings[0], None) if encodings else (None, "Could not read the face")

    def build_encodings(self):
        """Rebuild encodings from data/known_faces/<Name>/*.jpg"""
        log("[INFO] Building face encodings ...")
        encs, names = [], []
        Config.KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
        for person_dir in sorted(Config.KNOWN_FACES_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in self.IMAGE_TYPES:
                    continue
                log(f"  Reading {person_dir.name}/{img_path.name} ...")
                img = cv2.imread(str(img_path))  # also applies phone photo rotation (EXIF)
                if img is None:
                    log(f"  [WARN] Could not read {img_path.name} - skipped")
                    continue
                enc, error = self._encode_largest_face(img)
                if enc is None:
                    log(f"  [WARN] {person_dir.name}/{img_path.name}: {error}")
                    continue
                encs.append(enc)
                names.append(person_dir.name)
        with self.lock:
            self.known_encodings, self.known_names = encs, names
            self._save()
        log(f"[OK] Saved {len(names)} encodings ({len(set(names))} people)")
        return len(names)

    def add_face(self, name, img):
        """Add one photo (BGR image) of a person. Returns an error message, or None."""
        if img is None:
            return "Could not read that image"
        enc, error = self._encode_largest_face(img)
        if enc is None:
            return error
        name = self.find_name(name)  # "zoya" and "Zoya" are the same person
        person_dir = Config.KNOWN_FACES_DIR / name
        person_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(person_dir / f"{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"),
                    prepare_photo(img)[0])
        with self.lock:
            self.known_encodings.append(enc)
            self.known_names.append(name)
            self._save()
        log(f"[OK] Added a photo of {name}")
        return None

    def people(self):
        with self.lock:
            counts = {}
            for n in self.known_names:
                counts[n] = counts.get(n, 0) + 1
        return [{"name": n, "photos": c} for n, c in sorted(counts.items())]

    def recognize(self, frame, locations):
        """For each face location, returns {name, confidence, location}."""
        if not locations:
            return []
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        with DLIB_LOCK:
            encodings = face_recognition.face_encodings(rgb, locations)
        with self.lock:
            known_encs = list(self.known_encodings)
            known_names = list(self.known_names)
        results = []
        for enc, loc in zip(encodings, locations):
            name, confidence, distance, closest = "Unknown", 0.0, 1.0, ""
            if known_encs:
                dists = face_recognition.face_distance(known_encs, enc)
                best = int(np.argmin(dists))
                distance, closest = float(dists[best]), known_names[best]
                if distance < Config.TOLERANCE:
                    name = closest
                    confidence = round((1 - distance) * 100, 1)
            results.append({"name": name, "confidence": confidence, "location": loc,
                            "encoding": enc, "distance": round(distance, 3), "closest": closest})
        return results

    def find_name(self, name):
        """Existing spelling of a name, ignoring case ("zoya" -> "Zoya")."""
        Config.KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
        for existing in Config.KNOWN_FACES_DIR.iterdir():
            if existing.is_dir() and existing.name.lower() == name.lower():
                return existing.name
        return name

    def add_person(self, name, encodings, photos):
        """Add several face encodings + photo files at once (used to name an unknown visitor)."""
        name = self.find_name(name)
        person_dir = Config.KNOWN_FACES_DIR / name
        person_dir.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            if photo.exists():
                shutil.copy(photo, person_dir / f"{datetime.now():%Y%m%d_%H%M%S_%f}.jpg")
        with self.lock:
            self.known_encodings.extend(encodings)
            self.known_names.extend([name] * len(encodings))
            self._save()
        log(f"[OK] Added {len(encodings)} face encodings for {name}")
        return name

