#!/usr/bin/env python3
"""
DoorWatch benchmark: runs the detection models on saved snapshots and reports
how many people/faces each finds and how long each takes on this device.

Usage (DoorWatch does not need to be running):
    ./venv/bin/python benchmark.py               # uses data/captures/raw/*.jpg
    ./venv/bin/python benchmark.py some/folder   # or any folder of .jpg images

Also writes the per-image results to data/benchmark.csv.
"""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PERSON_DETECTION", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import face_recognition  # noqa: E402

from dw.config import Config  # noqa: E402
from dw.vision import FaceDetector, PersonDetector  # noqa: E402

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Config.RAW_DIR
images = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
if not images:
    sys.exit(f"No images found in {folder}. Ring the doorbell a few times first.")

person = PersonDetector()
Config.FACE_DETECTOR = "yunet"
yunet = FaceDetector()


def hog(img, scale):
    small = img if scale == 1 else cv2.resize(img, (0, 0), fx=scale, fy=scale)
    rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    return face_recognition.face_locations(rgb, model="hog")


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t) * 1000


# Warm up (the first run of each model is slower)
first = cv2.imread(str(images[0]))
person.detect(first), yunet.detect_yunet(first), hog(first, 1.0)

rows = []
print(f"\nBenchmarking {len(images)} images from {folder}\n")
print(f"{'image':30s} {'persons':>8s} {'YuNet':>6s} {'HOG':>5s} {'HOG.5':>6s}")
for path in images:
    img = cv2.imread(str(path))
    if img is None:
        continue
    persons, t_person = timed(person.detect, img)
    faces_y, t_yunet = timed(yunet.detect_yunet, img)
    faces_h, t_hog = timed(hog, img, 1.0)
    faces_h2, t_hog2 = timed(hog, img, 0.5)
    rows.append({
        "image": path.name, "persons": len(persons), "ms_person": round(t_person, 1),
        "faces_yunet": len(faces_y), "ms_yunet": round(t_yunet, 1),
        "faces_hog": len(faces_h), "ms_hog": round(t_hog, 1),
        "faces_hog_half": len(faces_h2), "ms_hog_half": round(t_hog2, 1),
    })
    print(f"{path.name[:30]:30s} {len(persons):8d} {len(faces_y):6d} {len(faces_h):5d} {len(faces_h2):6d}")


def summary(key_count, key_ms, label):
    found = sum(1 for r in rows if r[key_count] > 0)
    avg = sum(r[key_ms] for r in rows) / len(rows)
    print(f"  {label:32s} found in {found:3d}/{len(rows)} images   avg {avg:7.1f} ms")


print("\nSummary on this device:")
summary("persons", "ms_person", "Person: SSD MobileNet v2 int8")
summary("faces_yunet", "ms_yunet", "Face: YuNet CNN")
summary("faces_hog", "ms_hog", "Face: dlib HOG (full size)")
summary("faces_hog_half", "ms_hog_half", "Face: dlib HOG (half size)")
combo = sum(1 for r in rows if r["faces_yunet"] > 0 or (r["persons"] > 0 and r["faces_hog"] > 0))
print(f"  {'Face: YuNet + HOG backup (DoorWatch)':32s} found in {combo:3d}/{len(rows)} images")
both = sum(1 for r in rows if r["persons"] > 0 and r["faces_yunet"] == 0 and r["faces_hog"] == 0)
print(f"\n  Images with a person but no face found: {both}  -> 'Person, face not visible'")

out = Config.DATA_DIR / "benchmark.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"\nPer-image results saved to {out}")
