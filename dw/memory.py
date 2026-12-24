"""
Memory of unknown visitors.

Every unknown face's 128-number embedding is compared with the unknown faces seen
before. If it is close enough (distance < UNKNOWN_MATCH) it is the same visitor
("U3 - 4th visit"); otherwise a new visitor id is created. A remembered visitor can
be named later, which turns them into a known person (no retraining needed).
"""
import pickle
import shutil
import threading
from datetime import datetime

import cv2
import face_recognition
import numpy as np

from .config import Config, log

MAX_ENCODINGS = 10  # per visitor


class UnknownMemory:
    def __init__(self):
        self.lock = threading.Lock()
        self.file = Config.UNKNOWN_DIR / "memory.pkl"
        self.data = {"next": 1, "visitors": {}}
        Config.UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)
        if self.file.exists():
            with open(self.file, "rb") as f:
                self.data = pickle.load(f)
            log(f"[OK] Remembering {len(self.data['visitors'])} unknown visitors")

    def _save(self):
        with open(self.file, "wb") as f:
            pickle.dump(self.data, f)

    def assign(self, visit_id, encoding, frame, location, when):
        """Match an unknown face to a remembered visitor (or create one).
        Returns (visitor id, number of visits by that visitor)."""
        with self.lock:
            best_id, best_dist = None, 1.0
            for vid, v in self.data["visitors"].items():
                d = float(np.min(face_recognition.face_distance(v["encodings"], encoding)))
                if d < best_dist:
                    best_id, best_dist = vid, d
            if best_id is not None and best_dist < Config.UNKNOWN_MATCH:
                v = self.data["visitors"][best_id]
            else:
                best_id = f"U{self.data['next']}"
                self.data["next"] += 1
                v = {"id": best_id, "encodings": [], "visits": [], "crops": [],
                     "first": when, "last": when}
                self.data["visitors"][best_id] = v
                log(f"[MEMORY] New unknown visitor {best_id}")
            if len(v["encodings"]) < MAX_ENCODINGS:
                v["encodings"].append(encoding)
            if visit_id not in v["visits"]:
                v["visits"].append(visit_id)
            v["last"] = when
            crop = self._save_crop(best_id, visit_id, frame, location)
            if crop and len(v["crops"]) < MAX_ENCODINGS:
                v["crops"].append(crop)
            self._save()
            return best_id, len(v["visits"])

    def unassign(self, visitor_id, visit_id):
        """Remove a visit from a visitor (e.g. the face later turned out to be known)."""
        with self.lock:
            v = self.data["visitors"].get(visitor_id)
            if not v or visit_id not in v["visits"]:
                return
            v["visits"].remove(visit_id)
            if not v["visits"]:
                del self.data["visitors"][visitor_id]
                shutil.rmtree(Config.UNKNOWN_DIR / visitor_id, ignore_errors=True)
            self._save()

    @staticmethod
    def _save_crop(visitor_id, visit_id, frame, location):
        top, right, bottom, left = location
        pad = int((bottom - top) * 0.3)
        crop = frame[max(0, top - pad):bottom + pad, max(0, left - pad):right + pad]
        if crop.size == 0:
            return None
        folder = Config.UNKNOWN_DIR / visitor_id
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{visit_id}.jpg"
        cv2.imwrite(str(folder / name), crop)
        return name

    def take(self, visitor_id):
        """Remove a visitor from memory and return their data (used when naming them)."""
        with self.lock:
            v = self.data["visitors"].pop(visitor_id, None)
            self._save()
            return v

    def crop_paths(self, visitor):
        return [Config.UNKNOWN_DIR / visitor["id"] / c for c in visitor["crops"]]

    def listing(self):
        with self.lock:
            out = []
            for v in self.data["visitors"].values():
                out.append({"id": v["id"], "visits": len(v["visits"]),
                            "first": v["first"], "last": v["last"],
                            "thumb": f"{v['id']}/{v['crops'][-1]}" if v["crops"] else ""})
        return sorted(out, key=lambda x: x["last"], reverse=True)

    def visit_count(self, visitor_id):
        with self.lock:
            v = self.data["visitors"].get(visitor_id)
            return len(v["visits"]) if v else 0


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
