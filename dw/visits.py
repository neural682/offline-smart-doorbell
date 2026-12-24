"""Visit records and the visit log (data/visitors.csv - survives restarts)."""
import csv
import threading
from dataclasses import asdict, dataclass, fields

from .config import Config, log


@dataclass
class Visit:
    id: str             # 20261209_141011_123
    time: str           # 2026-12-09 14:10:11
    trigger: str        # camera / button / web / motion
    status: str         # known / unknown / person / nobody
    result: str         # "Zoya", "Unknown person", "Person, face not visible", "No one"
    known: bool         # True if a known person was recognized
    people: int         # number of people seen
    faces: int          # number of faces seen
    confidence: float   # best match of a known face (0-100)
    image: str          # snapshot file name in data/captures (raw copy in captures/raw)
    seconds: float      # detection + recognition time
    ms_person: int = 0
    ms_face: int = 0
    ms_recognize: int = 0
    delivery: str = ""      # "" / checking / yes / no / error
    ms_vlm: int = 0         # time the vision model needed for this visit
    description: str = ""   # one sentence from the vision model
    visitor: str = ""       # id of a remembered unknown visitor, e.g. U3
    seen: int = 0           # how many visits this unknown visitor has made
    duration: int = 0       # seconds the person stayed (camera trigger)
    rang: bool = False      # pressed the doorbell button
    loiter: bool = False    # stayed longer than LOITER_SECONDS without ringing
    package: str = ""       # package watch result for a delivery
    notes: str = ""

    def short_time(self):
        return self.time[11:16]


BOOL_FIELDS = {f.name for f in fields(Visit) if f.type in (bool, "bool")}
INT_FIELDS = {f.name for f in fields(Visit) if f.type in (int, "int")}
FLOAT_FIELDS = {f.name for f in fields(Visit) if f.type in (float, "float")}


def _visit_from_row(row):
    values = {}
    for f in fields(Visit):
        raw = row.get(f.name)
        if raw is None or raw == "":
            if f.name in ("id", "time"):
                raise KeyError(f.name)
            continue  # use the default
        if f.name in BOOL_FIELDS:
            values[f.name] = raw == "True"
        elif f.name in INT_FIELDS:
            values[f.name] = int(float(raw))
        elif f.name in FLOAT_FIELDS:
            values[f.name] = float(raw)
        else:
            values[f.name] = raw
    # logs from older versions
    values.setdefault("trigger", "")
    values.setdefault("result", "")
    values.setdefault("image", "")
    values.setdefault("known", False)
    values.setdefault("faces", 0)
    values.setdefault("people", values["faces"])
    values.setdefault("confidence", 0.0)
    values.setdefault("seconds", 0.0)
    values.setdefault("status", "known" if values["known"] else
                      "unknown" if values["faces"] else "nobody")
    return Visit(**values)


class VisitorLog:
    FIELDS = [f.name for f in fields(Visit)]

    def __init__(self):
        self.lock = threading.RLock()
        self.visits = []
        if Config.LOG_FILE.exists():
            with open(Config.LOG_FILE, newline="") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames
                for row in reader:
                    try:
                        self.visits.append(_visit_from_row(row))
                    except (KeyError, ValueError):
                        pass
            if header != self.FIELDS:  # log from an older version: rewrite with new columns
                self._rewrite()
            log(f"[OK] Loaded {len(self.visits)} past visits from the log")

    def _rewrite(self):
        tmp = Config.LOG_FILE.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            for v in self.visits:
                w.writerow(asdict(v))
        tmp.replace(Config.LOG_FILE)

    def add(self, visit):
        with self.lock:
            self.visits.append(visit)
            new = not Config.LOG_FILE.exists()
            with open(Config.LOG_FILE, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.FIELDS)
                if new:
                    w.writeheader()
                w.writerow(asdict(visit))

    def update(self, visit, **changes):
        """Change fields of a logged visit and save the log."""
        with self.lock:
            for k, val in changes.items():
                setattr(visit, k, val)
            self._rewrite()

    def remove(self, visit):
        with self.lock:
            if visit in self.visits:
                self.visits.remove(visit)
                self._rewrite()

    def recent(self, n=30):
        with self.lock:
            return [asdict(v) for v in reversed(self.visits[-n:])]

    def find(self, image=None, visit_id=None):
        with self.lock:
            for v in reversed(self.visits):
                if (image and v.image == image) or (visit_id and v.id == visit_id):
                    return v
        return None

    def on_day(self, day):
        """Visits on a date string like 2026-12-09, oldest first."""
        with self.lock:
            return [v for v in self.visits if v.time.startswith(day)]

    def since(self, start_time_str):
        with self.lock:
            return [v for v in self.visits if v.time >= start_time_str]

    def with_visitor(self, visitor_id):
        with self.lock:
            return [v for v in self.visits if v.visitor == visitor_id]
