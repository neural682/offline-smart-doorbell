"""
The doorbell itself: watches the camera, turns detections into visits, and runs the
extra features (descriptions, delivery + package watch, loitering, unknown-visitor
memory, history questions and the daily summary).
"""
import re
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime, timedelta
from queue import Queue

import cv2
import numpy as np

from .alerts import Notifier, Triggers
from .config import Config, log
from .language import TextModel, VisionModel
from .memory import UnknownMemory, ordinal, stamp
from .vision import Camera, FaceDetector, FaceEngine, PersonDetector, face_area
from .visits import Visit, VisitorLog

# How good a result is: a later frame may give a better one during the same visit
RANK = {"nobody": 0, "person": 1, "unknown": 2, "known": 3}

STOP_WORDS = set("""a an and any anyone are at be been by came come did do does for from had has
have here how i in is it me my of on or someone something that the there this to today was
were what when where which who whom why with yesterday week you""".split())


class Session:
    """Someone is at the door: from the moment they are seen until they have left."""

    def __init__(self, rang=False):
        now = time.time()
        self.start = now
        self.last_seen = now
        self.last_analysis = now
        self.visit = None
        self.rang = rang
        self.loiter_sent = False
        self.upgrades = 0
        self.long_logged = False
        self.alerted = False  # camera-started visits alert once someone is actually seen


def visit_context(visit):
    """A short hint from the detectors, given to the vision model with the photo."""
    if visit is None:
        return ""
    if visit.status == "known":
        return f"{visit.people} person(s) in view; recognized: {visit.result}."
    if visit.status == "unknown":
        return f"{visit.people} person(s) in view; face not recognized."
    if visit.status == "person":
        return f"{visit.people} person(s) in view; face not visible."
    return "The person detector found no one."


def visit_line(v):
    """One line of text per visit, used for history questions."""
    parts = [v.time[:16], v.result]
    if v.visitor:
        parts.append(f"unknown visitor {v.visitor} ({ordinal(max(v.seen, 1))} visit)")
    if v.description:
        parts.append(f"looked like: {v.description}")
    if v.delivery == "yes":
        parts.append("delivery")
    if v.package:
        parts.append(f"package {v.package}")
    if v.rang:
        parts.append("rang the bell")
    if v.loiter:
        parts.append(f"waited {v.duration}s without ringing")
    elif v.duration:
        parts.append(f"stayed {v.duration}s")
    return " | ".join(parts)


class DoorWatch:
    def __init__(self, emit=None):
        self.emit = emit or (lambda *args, **kwargs: None)
        for d in (Config.KNOWN_FACES_DIR, Config.CAPTURES_DIR, Config.RAW_DIR, Config.UNKNOWN_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self.camera = Camera()
        self.person_detector = PersonDetector()
        self.face_detector = FaceDetector()
        self.faces = FaceEngine(self.face_detector)
        self.log = VisitorLog()
        self.memory = UnknownMemory()
        self.notifier = Notifier()
        self.vision = VisionModel()
        self.text_model = TextModel(self.vision)

        self.queue = Queue()        # visits to analyze
        self.vlm_jobs = Queue()     # (run_at, kind, visit) for the vision model
        self.busy = False
        self.running = True
        self.last_motion = 0.0
        self.session = None
        self.slock = threading.RLock()
        self.package = None         # package watch state
        self.package_pending = None # delivery visit whose person is still at the door
        self.stats = {"checks": 0, "skipped": 0, "person_runs": 0}
        now = datetime.now()
        self.summary_sent_on = (now.strftime("%Y-%m-%d")
                                if Config.SUMMARY_TIME and now.strftime("%H:%M") >= Config.SUMMARY_TIME
                                else "")
        self.triggers = Triggers(self.trigger)

    # ------------------------------------------------------------------ setup
    def start(self):
        self.camera.start()
        for target in (self._worker, self._vlm_worker, self._scheduler):
            threading.Thread(target=target, daemon=True).start()
        if Config.CAMERA_TRIGGER:
            threading.Thread(target=self._watch, daemon=True).start()
            log(f"[OK] Camera trigger on: a visit starts when a person is seen "
                f"({Config.WATCH_FPS:g} checks/s, motion-gated)")
        if self.vision.ready():
            log(f"[OK] Vision-language model ready at {Config.VLM_URL}")
        else:
            log("[INFO] Vision-language model not running (start it with ./vlm.sh)")
        if self.text_model.ready():
            log(f"[OK] Text model ready at {Config.LLM_URL}")

    def stop(self):
        self.running = False
        self.triggers.close()
        self.camera.stop()

    # ---------------------------------------------------------------- helpers
    def alert(self, visit, title=None, message=None):
        threading.Thread(target=self.notifier.send, args=(visit, title, message),
                         daemon=True).start()

    def update(self, visit, **changes):
        self.log.update(visit, **changes)
        self.emit("visit_update", asdict(visit))

    @staticmethod
    def add_note(visit, note):
        return f"{visit.notes}; {note}" if visit.notes else note

    # --------------------------------------------------------------- triggers
    def trigger(self, source):
        """camera / button / web / motion. The heavy work runs in the worker thread."""
        if source == "motion":
            now = time.time()
            if now - self.last_motion < Config.MOTION_COOLDOWN:
                return
            self.last_motion = now
        with self.slock:
            s = self.session
            if s is not None:  # already handling someone at the door
                if source in ("button", "web"):
                    self._rang(s)
                return
            if self.busy or not self.queue.empty():
                log(f"[INFO] Ignored {source} trigger (still processing the last visitor)")
                return
            if Config.CAMERA_TRIGGER:
                self.session = Session(rang=source in ("button", "web"))
        log(f"[RING] Triggered by {source}"
            + (f" - visit started; it ends after {Config.ABSENCE_SECONDS:g}s with nobody in view"
               if Config.CAMERA_TRIGGER else ""))
        self.queue.put(source)
        self.emit("ring", {"trigger": source})

    def _rang(self, s):
        if s.rang:
            return
        s.rang = True
        v = s.visit
        if v is not None:
            self.update(v, rang=True)
            log(f"[RING] {v.result} rang the doorbell")
            self.alert(v, f"🔔 {v.result} rang the doorbell", f"at {datetime.now():%H:%M:%S}")
            self.emit("ring", {"trigger": "button"})

    # ---------------------------------------------------------- camera watch
    def _watch(self):
        """Watches the camera. Cheap motion check first; the person detector only runs
        when something moves or someone is already at the door."""
        prev, streak = None, 0
        interval = 1.0 / max(Config.WATCH_FPS, 0.2)
        while self.running:
            time.sleep(interval)
            frame = self.camera.get_frame()
            if frame is None:
                continue
            self.stats["checks"] += 1
            small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (160, 120)),
                                                  cv2.COLOR_BGR2GRAY), (5, 5), 0)
            moved = False
            if prev is not None:
                changed = np.count_nonzero(cv2.absdiff(small, prev) > 25)
                moved = changed / small.size > Config.MOTION_PIXELS
            prev = small
            with self.slock:
                s = self.session
            if not moved and s is None and streak == 0:
                self.stats["skipped"] += 1
                continue
            persons = self.person_detector.detect(frame)
            self.stats["person_runs"] += 1
            now = time.time()
            if persons:
                if s is None:
                    streak += 1
                    if Config.WATCH_LOG and streak == 1:
                        log(f"[WATCH] Person seen (score {max(p['score'] for p in persons):.2f}), "
                            f"confirming ({Config.PRESENCE_CONFIRM} checks in a row needed)")
                    if streak >= Config.PRESENCE_CONFIRM:
                        streak = 0
                        self.trigger("camera")
                else:
                    s.last_seen = now
                    self._session_tick(s, frame)
                    open_for = now - s.start
                    if Config.MAX_VISIT_SECONDS and open_for > Config.MAX_VISIT_SECONDS:
                        log(f"[WATCH] Visit open for {int(open_for)}s with people still in view: "
                            "closing it so the next arrival starts a new visit")
                        self._end_session(s)
                    elif not s.long_logged and open_for > 120:
                        s.long_logged = True
                        log("[WATCH] Someone has been in view for 2 min, so this visit stays open "
                            "and new arrivals don't start new visits. If people pass in the "
                            "background, aim the camera at the door or set MAX_VISIT_SECONDS=90.")
            else:
                if Config.WATCH_LOG and streak:
                    log("[WATCH] Person not confirmed (seen only briefly)")
                streak = 0
                if s is not None and now - s.last_seen > Config.ABSENCE_SECONDS:
                    self._end_session(s)

    def _session_tick(self, s, frame):
        v = s.visit
        if v is None:
            return
        now = time.time()
        # A better photo: the first frame often catches someone walking up, face turned away
        if (now - s.start < Config.BEST_SHOT_SECONDS and RANK.get(v.status, 0) < RANK["known"]
                and now - s.last_analysis >= 2.0 and not self.busy):
            s.last_analysis = now
            self._try_better_shot(s, frame)
        # Loitering: at the door for a while without ringing
        if (not s.loiter_sent and not s.rang and v.status != "known"
                and now - s.start >= Config.LOITER_SECONDS):
            s.loiter_sent = True
            seconds = int(now - s.start)
            self.update(v, loiter=True, notes=self.add_note(v, f"waited {seconds}s without ringing"))
            log(f"[LOITER] {v.result} has been at the door for {seconds}s without ringing")
            self.alert(v, "⏱️ Someone is waiting at the door",
                       f"{v.result} has been at the door for {seconds} s without ringing")
            self.emit("loiter", asdict(v))

    def _end_session(self, s):
        with self.slock:
            if self.session is not s:
                return
            self.session = None
        v = s.visit
        if v is None:
            return
        if v.trigger == "camera" and v.status == "nobody":
            self.log.remove(v)  # a false start: never confirmed anyone
            self.emit("refresh", {})
            log("[INFO] Dropped a camera visit where no one was confirmed")
            return
        duration = max(1, int(s.last_seen - s.start))
        self.update(v, duration=duration)
        log(f"[LEFT] {v.result} left after {duration}s")
        if self.package_pending is v:  # a delivery: look for a package once they're gone
            self.package_pending = None
            self.vlm_jobs.put((time.time() + 3, "porch", v))

    # --------------------------------------------------------------- analysis
    def analyze(self, frame):
        """Run all models on one frame. Returns (persons, faces, timings in ms)."""
        t0 = time.perf_counter()
        persons = self.person_detector.detect(frame)
        t1 = time.perf_counter()
        fallback = bool(persons) or self.person_detector.interpreter is None
        locations = self.face_detector.detect(frame, allow_fallback=fallback)
        t2 = time.perf_counter()
        faces = self.faces.recognize(frame, locations)
        t3 = time.perf_counter()
        return persons, faces, [int((b - a) * 1000) for a, b in ((t0, t1), (t1, t2), (t2, t3))]

    @staticmethod
    def classify(persons, faces):
        known = [f for f in faces if f["name"] != "Unknown"]
        unknown = len(faces) - len(known)
        if known:
            names = ", ".join(dict.fromkeys(f["name"] for f in known))
            return "known", names + (f" + {unknown} unknown" if unknown else "")
        if faces:
            return "unknown", "Unknown person" if len(faces) == 1 else f"{len(faces)} unknown people"
        if persons:
            return "person", ("Person, face not visible" if len(persons) == 1
                              else f"{len(persons)} people, faces not visible")
        return "nobody", "No one"

    @staticmethod
    def draw(frame, persons, faces):
        snap = frame.copy()
        for p in persons:
            x1, y1, x2, y2 = p["box"]
            cv2.rectangle(snap, (x1, y1), (x2, y2), (255, 160, 60), 1)
            cv2.putText(snap, f"person {p['score']:.2f}", (x1 + 3, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 60), 1)
        for f in faces:
            top, right, bottom, left = f["location"]
            color = (0, 200, 0) if f["name"] != "Unknown" else (0, 0, 255)
            cv2.rectangle(snap, (left, top), (right, bottom), color, 2)
            label = f["name"] + (f" {f['confidence']:.0f}%" if f["confidence"] else "")
            cv2.putText(snap, label, (left, max(15, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return snap

    def _save_snapshot(self, frame, persons, faces, image):
        cv2.imwrite(str(Config.RAW_DIR / image), frame)
        cv2.imwrite(str(Config.CAPTURES_DIR / image), self.draw(frame, persons, faces))

    def _remember_unknown(self, visit_id, frame, faces):
        unknown = [f for f in faces if f["name"] == "Unknown"]
        if not unknown:
            return "", 0
        f = max(unknown, key=lambda f: face_area(f["location"]))
        return self.memory.assign(visit_id, f["encoding"], frame, f["location"], stamp())

    @staticmethod
    def match_info(faces):
        """For the log: how close each face was to the nearest known person."""
        parts = [f"{f['closest']} at distance {f['distance']:.2f}" for f in faces if f.get("closest")]
        return f"  [nearest: {'; '.join(parts)}, tolerance {Config.TOLERANCE}]" if parts else ""

    @staticmethod
    def _best_known_confidence(faces):
        return max((f["confidence"] for f in faces if f["name"] != "Unknown"), default=0.0)

    # ----------------------------------------------------------- new visits
    def _worker(self):
        while self.running:
            source = self.queue.get()
            self.busy = True
            try:
                visit = self._new_visit(source)
                if visit:
                    self.emit("visit", asdict(visit))
            except Exception as e:
                log(f"[ERROR] Processing failed: {e}")
                with self.slock:
                    if self.session is not None and self.session.visit is None:
                        self.session = None
            finally:
                self.busy = False

    def _new_visit(self, source):
        frame = self.camera.get_frame()
        if frame is None:
            log("[ERROR] No camera frame")
            with self.slock:
                self.session = None
            return None
        now = datetime.now()
        persons, faces, ms = self.analyze(frame)
        status, result = self.classify(persons, faces)
        image = f"{now:%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg"
        visit_id = image[:-4]
        self._save_snapshot(frame, persons, faces, image)
        visitor, seen = (self._remember_unknown(visit_id, frame, faces)
                         if status == "unknown" else ("", 0))
        visit = Visit(
            id=visit_id, time=f"{now:%Y-%m-%d %H:%M:%S}", trigger=source,
            status=status, result=result, known=status == "known",
            people=max(len(persons), len(faces)), faces=len(faces),
            confidence=self._best_known_confidence(faces), image=image,
            seconds=round(sum(ms) / 1000, 2), ms_person=ms[0], ms_face=ms[1],
            ms_recognize=ms[2], visitor=visitor, seen=seen,
            rang=source in ("button", "web"),
        )
        managed = False
        with self.slock:
            s = self.session
            if s is not None and s.visit is None:
                s.visit = visit
                s.last_analysis = time.time()
                visit.rang = visit.rang or s.rang
                managed = True
        if self.package and status != "nobody":
            self.package["visitors"].append(visit)
        vlm = self._wants_vlm(visit)
        if vlm and Config.DELIVERY_CHECK and status in ("unknown", "person"):
            visit.delivery = "checking"
        self.log.add(visit)
        extra = f", {ordinal(seen)} visit of {visitor}" if seen > 1 else ""
        log(f"[VISIT] {result}{extra}  (people {len(persons)}, faces {len(faces)} | "
            f"person {ms[0]} ms, face {ms[1]} ms, recognize {ms[2]} ms){self.match_info(faces)}")
        if source == "camera" and status == "nobody":
            pass  # the detector flickered: wait for the better photo before alerting
        else:
            self.alert(visit)
            with self.slock:
                if self.session is not None and self.session.visit is visit:
                    self.session.alerted = True
        if vlm:
            # With the camera trigger, wait for the best photo before describing it
            delay = Config.BEST_SHOT_SECONDS if managed else 0
            self.vlm_jobs.put((time.time() + delay, "describe", visit))
        return visit

    def _try_better_shot(self, s, frame):
        v = s.visit
        persons, faces, ms = self.analyze(frame)
        status, result = self.classify(persons, faces)
        if RANK[status] <= RANK.get(v.status, 0):
            return
        s.upgrades += 1
        image = f"{v.id}_{s.upgrades}.jpg"
        self._save_snapshot(frame, persons, faces, image)
        old_visitor = v.visitor
        visitor, seen = ("", 0)
        if status == "unknown":
            visitor, seen = self._remember_unknown(v.id, frame, faces)
        elif old_visitor:  # it was a known person after all
            self.memory.unassign(old_visitor, v.id)
        seconds = int(time.time() - s.start)
        self.update(v, status=status, result=result, known=status == "known",
                    people=max(len(persons), len(faces)), faces=len(faces),
                    confidence=self._best_known_confidence(faces), image=image,
                    visitor=visitor, seen=seen,
                    notes=self.add_note(v, f"better photo after {seconds}s"))
        log(f"[BETTER] Visit {v.id}: now '{result}' (after {seconds}s){self.match_info(faces)}")
        if not s.alerted:  # the first alert was held back (camera saw no one at first)
            s.alerted = True
            self.alert(v)
        elif status == "known":
            self.alert(v, f"Update: it's {result}", f"Recognized ({v.confidence:.0f}% match)")
        elif status == "unknown" and seen > 1:
            self.alert(v, f"Update: unknown visitor {visitor} is back", f"Visit number {seen}")

    # --------------------------------------------------- vision model jobs
    def _wants_vlm(self, visit):
        if visit.status == "nobody":
            return False
        if not (Config.DESCRIBE_VISITS or Config.DELIVERY_CHECK):
            return False
        if not self.vision.ready():
            log("[INFO] Vision model not reachable - no description for this visit")
            return False
        return True

    def _vlm_worker(self):
        while self.running:
            run_at, kind, visit = self.vlm_jobs.get()
            self.vision.waiting = self.vlm_jobs.qsize() + 1
            wait = run_at - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                if kind == "describe":
                    self._describe(visit)
                elif kind == "porch":
                    self._porch_first_check(visit)
                elif kind == "package":
                    self._package_recheck()
            except Exception as e:
                log(f"[WARN] Vision model job '{kind}' failed: {type(e).__name__}: {e}")
                if visit is not None and visit.delivery == "checking":
                    self.update(visit, delivery="error")
                if kind == "package" and self.package:
                    self.package["queued"] = False
                    self.package["next"] = time.time() + 60
            finally:
                self.vision.waiting = self.vlm_jobs.qsize()

    def _describe(self, visit):
        image = Config.RAW_DIR / visit.image
        context = visit_context(visit)
        changes, total, verdict = {}, 0.0, ""
        if Config.DESCRIBE_VISITS:
            description, seconds = self.vision.describe(image, context)
            changes["description"] = description
            total += seconds
        if Config.DELIVERY_CHECK and visit.status in ("unknown", "person"):
            verdict, seconds = self.vision.is_delivery(image, context)
            changes["delivery"] = verdict
            total += seconds
        elif visit.delivery == "checking":  # became a known person meanwhile
            changes["delivery"] = ""
        changes["ms_vlm"] = int(total * 1000)
        self.update(visit, **changes)
        log(f"[VLM] {visit.result}: '{changes.get('description', '')}'"
            f"{' | delivery: ' + verdict if verdict else ''} ({total:.1f}s)")

        if visit.status in ("unknown", "person"):
            if verdict == "yes":
                self.alert(visit, "📦 Delivery at the door",
                           visit.description or "Looks like a delivery")
                self.emit("delivery", asdict(visit))
            elif visit.description:
                self.alert(visit, f"Visitor at {visit.short_time()}", visit.description)
        if verdict == "yes" and Config.PACKAGE_WATCH:
            with self.slock:
                still_here = self.session is not None and self.session.visit is visit
            if still_here:
                self.package_pending = visit       # checked when they leave
            else:
                self.vlm_jobs.put((time.time() + 3, "porch", visit))

    # ---------------------------------------------------------- package watch
    def _porch_first_check(self, delivery_visit):
        if self.package is not None:  # already watching an earlier package
            self.update(delivery_visit, package="delivered while another package was waiting")
            return
        frame = self.camera.get_frame()
        if frame is None:
            return
        verdict, seconds = self.vision.package_on_porch(frame)
        log(f"[PACKAGE] Package on the doorstep after the delivery? {verdict} ({seconds}s)")
        if verdict == "yes":
            self.package = {"visit": delivery_visit, "since": stamp(), "visitors": [],
                            "next": time.time() + Config.PACKAGE_CHECK_SECONDS,
                            "misses": 0, "queued": False}
            self.update(delivery_visit, package="left at the door")
            self.alert(delivery_visit, "📦 Package left at the door",
                       f"Delivered at {delivery_visit.short_time()}. "
                       "DoorWatch will tell you when it's picked up.")
            self.emit("package", {"state": "waiting", "visit": asdict(delivery_visit)})
        else:
            self.update(delivery_visit, package="not left at the door")

    def _package_recheck(self):
        p = self.package
        if not p:
            return
        p["queued"] = False
        frame = self.camera.get_frame()
        if frame is None:
            return
        verdict, seconds = self.vision.package_on_porch(frame)
        log(f"[PACKAGE] Still on the doorstep? {verdict} ({seconds}s)")
        if verdict == "yes":
            p["misses"] = 0
            p["next"] = time.time() + Config.PACKAGE_CHECK_SECONDS
            return
        p["misses"] += 1
        if p["misses"] < 2:  # small models can be wrong once: check again soon
            p["next"] = time.time() + min(30, Config.PACKAGE_CHECK_SECONDS)
            return
        when = datetime.now().strftime("%H:%M")
        visitors = [v for v in p["visitors"] if v is not p["visit"]]
        last = visitors[-1] if visitors else None
        if last is None:
            title, text = "📦 Package no longer at the door", f"gone by {when}"
        elif last.status == "known":
            title = f"📦 Package picked up by {last.result}"
            text = f"picked up by {last.result} around {when}"
        else:
            who = (f"unknown visitor {last.visitor}" if last.visitor
                   else "someone whose face wasn't visible")
            title = "⚠️ Package taken"
            text = f"taken around {when}; last person at the door: {who} at {last.short_time()}"
        self.update(p["visit"], package=text)
        if last is not None:
            self.update(last, notes=self.add_note(last, "package gone after this visit"))
        log(f"[PACKAGE] {title}: {text}")
        self.alert(last, title, text)
        self.emit("package", {"state": "gone", "text": text})
        self.package = None

    # -------------------------------------------------------------- scheduler
    def _scheduler(self):
        while self.running:
            time.sleep(5)
            p = self.package
            with self.slock:
                someone_there = self.session is not None
            if p and not someone_there and not p["queued"] and time.time() >= p["next"]:
                p["queued"] = True
                self.vlm_jobs.put((0, "package", None))
            if Config.SUMMARY_TIME:
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                if now.strftime("%H:%M") >= Config.SUMMARY_TIME and self.summary_sent_on != today:
                    self.summary_sent_on = today
                    s = self.summary(today, use_model=True)
                    self.alert(None, "📋 DoorWatch: today at your door", s["ai_text"] or s["text"])
                    self.emit("summary", s)
                    log(f"[SUMMARY] {s['text']}")

    # ---------------------------------------------------------- unknown memory
    def name_visitor(self, visitor_id, name):
        """Turn a remembered unknown visitor into a known person."""
        v = self.memory.take(visitor_id)
        if v is None:
            return None
        name = self.faces.add_person(name, v["encodings"], self.memory.crop_paths(v))
        for visit in self.log.with_visitor(visitor_id):
            if visit.status == "unknown":
                self.log.update(visit, status="known", known=True, result=name,
                                notes=self.add_note(visit, f"named {name} later (was {visitor_id})"))
        self.emit("refresh", {})
        log(f"[MEMORY] Unknown visitor {visitor_id} is now known as {name}")
        return name

    # ------------------------------------------------------- history questions
    @staticmethod
    def _period(question):
        q = question.lower()
        today = date.today()
        if "yesterday" in q:
            d = today - timedelta(days=1)
            return d, d, "yesterday"
        if any(w in q for w in ("today", "this morning", "tonight", "this evening")):
            return today, today, "today"
        return today - timedelta(days=6), today, "in the last 7 days"

    @staticmethod
    def _who(v):
        if v.status == "known":
            return v.result
        if v.status == "unknown":
            return f"an unknown person ({v.visitor})" if v.visitor else "an unknown person"
        return "someone whose face wasn't visible"

    def _rule_answer(self, q, visits, period):
        """Answers common questions straight from the log: instant and always right.
        Returns (answer, related visits) or None if the question needs the language model."""
        if not visits:
            return f"No visitors {period}.", []

        # "Did a package arrive today?" / "Who picked up the package?"
        if re.search(r"packag|parcel|deliver|courier|box", q):
            deliveries = [v for v in visits if v.delivery == "yes"]
            if re.search(r"\b(pick|picked|took|take|taken|collect|stole|steal)", q):
                gone = [v for v in deliveries
                        if v.package.startswith(("picked up", "taken", "gone"))]
                if gone:
                    return " ".join(f"The package delivered at {v.short_time()} was {v.package}."
                                    for v in gone), gone
                if self.package:
                    return (f"Nobody has picked it up yet: a package has been waiting at the door "
                            f"since {self.package['since'][11:16]}."), [self.package["visit"]]
                return f"No package was picked up {period}.", deliveries
            if not deliveries:
                return f"No deliveries {period}.", []
            parts = [v.short_time() + (f" (package {v.package})" if v.package else "")
                     for v in deliveries]
            yes = "Yes, " if re.match(r"(did|was|were|has|have|is|any)\b", q) else ""
            answer = (f"{yes}{len(deliveries)} delivery visit{'s' if len(deliveries) > 1 else ''} "
                      f"{period}: at " + ", ".join(parts) + ".")
            if self.package:
                answer += " A package is waiting at the door right now."
            return answer[0].upper() + answer[1:], deliveries

        # "Was any unknown person here more than once?"
        if re.search(r"more than once|again|twice|repeat|came back|return", q):
            counts = Counter(v.visitor for v in visits if v.visitor and v.status != "known")
            repeat = [(vid, c) for vid, c in counts.most_common() if c > 1]
            if not repeat:
                return f"No unknown visitor came more than once {period}.", []
            answer = "Yes: " + ", ".join(f"unknown visitor {vid} came {c} times" for vid, c in repeat)
            return answer + f" {period}.", [v for v in visits if v.visitor in dict(repeat)]

        # "What was the last visitor wearing?" / "Who was the last visitor?"
        if re.search(r"\b(last|latest|most recent)\b(?!\s+(week|month|few|couple|\d))", q):
            v = visits[-1]
            answer = f"The last visitor was {self._who(v)} at {v.short_time()} on {v.time[:10]}"
            answer += f": {v.description.rstrip('.')}." if v.description else "."
            if v.delivery == "yes":
                answer += " It looked like a delivery."
            return answer, [v]

        # "Who came today?" / "How many people came?"
        if re.search(r"\bwho (came|visited|was (here|at))|how many|anyone come|anybody come", q):
            known = Counter()
            for v in visits:
                if v.status == "known":
                    for name in v.result.split(" + ")[0].split(", "):
                        known[name] += 1
            unknown_ids = {v.visitor for v in visits if v.status == "unknown" and v.visitor}
            faceless = sum(1 for v in visits if v.status == "person")
            parts = [f"{n} ({c}×)" for n, c in known.most_common()]
            if unknown_ids:
                parts.append(f"{len(unknown_ids)} unknown "
                             f"{'person' if len(unknown_ids) == 1 else 'people'} "
                             f"({', '.join(sorted(unknown_ids))})")
            if faceless:
                parts.append(f"{faceless} visit{'s' if faceless > 1 else ''} where the face "
                             "wasn't visible")
            return f"{len(visits)} visits {period}: " + "; ".join(parts) + ".", visits[-6:][::-1]
        return None

    def ask_history(self, question):
        start, end, period = self._period(question)
        s, e = start.isoformat(), end.isoformat()
        with self.log.lock:
            visits = [v for v in self.log.visits
                      if s <= v.time[:10] <= e and v.status != "nobody"][-30:]
        q = question.lower()
        rule = self._rule_answer(q, visits, period)
        if rule is not None:
            answer, related = rule
            log(f"[ASK] {question} -> {answer} (from the log)")
            return {"answer": answer, "seconds": 0, "model": "log", "period": period,
                    "visits": len(visits), "matches": [asdict(v) for v in related[:6]]}

        words = {w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 2 and w not in STOP_WORDS}
        scored = [(sum(w in visit_line(v).lower() for w in words), v) for v in visits]
        matches = [asdict(v) for score, v in sorted(scored, key=lambda x: (x[0], x[1].time),
                                                    reverse=True) if score > 0][:6]
        # Newest first, numbered: small models handle this much better than a long list
        newest = visits[::-1]
        lines = [f"{i}. {visit_line(v)}" + ("  <- most recent" if i == 1 else "")
                 for i, v in enumerate(newest, 1)]
        system = ("You answer questions about a home doorbell's visit log. Each numbered line is "
                  "one visit (newest first): time | who | details. Use only the log. Answer in "
                  "one or two short sentences and mention times. If the log does not contain "
                  "the answer, say you don't know.")
        user = f"Visit log ({period}, newest first):\n" + "\n".join(lines) + f"\n\nQuestion: {question}"
        answer, seconds, model = self.text_model.chat(system, user, max_tokens=120)
        log(f"[ASK] {question} -> {answer} ({seconds}s, {model} model, {len(visits)} visits)")
        return {"answer": answer, "seconds": seconds, "model": model, "period": period,
                "visits": len(visits), "matches": matches}

    # ------------------------------------------------------------ daily summary
    def summary(self, day=None, use_model=False):
        day = day or date.today().isoformat()
        nice = datetime.strptime(day, "%Y-%m-%d").strftime("%A %d %B")
        visits = [v for v in self.log.on_day(day) if v.status != "nobody"]
        if not visits:
            return {"day": day, "text": f"{nice}: no visitors.", "ai_text": "", "visits": 0}
        sentences = [f"{nice}: {len(visits)} visit{'s' if len(visits) != 1 else ''}."]

        known = Counter()
        last_known = {}
        for v in visits:
            if v.status == "known":
                for name in v.result.split(" + ")[0].split(", "):
                    known[name] += 1
                    last_known[name] = v.short_time()
        if known:
            sentences.append("Known: " + ", ".join(
                f"{n} ({c}×, last at {last_known[n]})" for n, c in known.most_common()) + ".")

        unknown = [v for v in visits if v.status == "unknown"]
        if unknown:
            ids = Counter(v.visitor for v in unknown if v.visitor)
            repeat = [f"{vid} came {c} times" for vid, c in ids.most_common() if c > 1]
            sentences.append(f"{len(unknown)} visit{'s' if len(unknown) != 1 else ''} by unknown "
                             f"people ({len(ids)} different)" + (f"; {', '.join(repeat)}" if repeat else "")
                             + ".")
        faceless = [v for v in visits if v.status == "person"]
        if faceless:
            sentences.append(f"{len(faceless)} time{'s' if len(faceless) != 1 else ''} someone "
                             "came whose face wasn't visible.")
        for v in visits:
            if v.delivery == "yes":
                sentences.append(f"Delivery at {v.short_time()}"
                                 + (f" ({v.package})" if v.package else "") + ".")
        for v in visits:
            if v.loiter:
                sentences.append(f"At {v.short_time()} {v.result.lower()} waited "
                                 f"{v.duration} s without ringing.")
        rang = sum(1 for v in visits if v.rang)
        if rang:
            sentences.append(f"The bell was rung {rang} time{'s' if rang != 1 else ''}.")
        text = " ".join(sentences)

        ai_text = ""
        if use_model and self.text_model.which():
            try:
                ai_text, seconds, _ = self.text_model.chat(
                    "You write short, friendly updates for a homeowner about their doorbell.",
                    "Rewrite this doorbell report as a friendly message of 2-3 sentences. "
                    f"Keep every fact and time.\n\nReport: {text}", max_tokens=150)
            except Exception as e:
                log(f"[WARN] Summary rewrite failed: {e}")
        return {"day": day, "text": text, "ai_text": ai_text, "visits": len(visits)}

    # ------------------------------------------------------------------ status
    def current_visit(self):
        with self.slock:
            s = self.session
        if s is None:
            return None
        return {"seconds": int(time.time() - s.start),
                "result": s.visit.result if s.visit else "checking...",
                "unseen": int(time.time() - s.last_seen)}

    def watch_stats(self):
        c = self.stats["checks"] or 1
        return {"checks": self.stats["checks"], "person_runs": self.stats["person_runs"],
                "skipped_pct": round(100 * self.stats["skipped"] / c)}
