#!/usr/bin/env python3
"""
DoorWatch - an offline smart doorbell for Raspberry Pi.

  camera sees a person (or the button is pressed)
    -> person detection   (SSD MobileNet v2, int8 TFLite, run with LiteRT)
    -> face detection     (YuNet CNN, ONNX, run with OpenCV)
    -> face recognition   (dlib 128-d face embeddings, compared with known people)
    -> Known person / Unknown person (remembered: "U3, 4th visit") /
       Person, face not visible / No one
    -> snapshot + data/visitors.csv + live web page + optional phone alert
  optional, with the vision-language model (./vlm.sh) and text model (./llm.sh):
    -> one-sentence description of each visitor, delivery check, package watch,
       questions about past visits, daily summary

This file is the web page and its API. The doorbell itself is in dw/.
"""
import logging
import os
import re
import time
from dataclasses import asdict

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from flask_socketio import SocketIO, emit

from dw.config import Config, log
from dw.doorbell import DoorWatch, visit_context

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # hide one line per web request
socketio = SocketIO(app, async_mode="threading")
dw = None


def clean_name(raw):
    # The name becomes a folder name, so only allow letters, numbers, spaces, - and _
    return re.sub(r"[^A-Za-z0-9 _-]", "", raw or "").strip()[:40]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream")
def stream():
    def generate():
        while True:
            jpg = dw.camera.jpeg()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.1)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/captures/<path:filename>")
def capture_file(filename):
    return send_from_directory(Config.CAPTURES_DIR, filename)


@app.route("/unknown/<path:filename>")
def unknown_file(filename):
    return send_from_directory(Config.UNKNOWN_DIR, filename)


@app.route("/api/status")
def status():
    p = dw.package
    return jsonify({
        "camera": dw.camera.cap is not None,
        "camera_trigger": Config.CAMERA_TRIGGER,
        "button": dw.triggers.status["button"],
        "pir": dw.triggers.status["pir"],
        "alerts": dw.notifier.enabled,
        "person_model": dw.person_detector.name,
        "face_model": dw.face_detector.name,
        "vlm": dw.vision.ready(),
        "vlm_waiting": dw.vision.waiting,
        "llm": dw.text_model.ready(),
        "watch": dw.watch_stats(),
        "at_door": dw.current_visit(),
        "package": ({"since": p["since"], "visit": p["visit"].image} if p else None),
        "people": dw.faces.people(),
    })


@app.route("/api/visitors")
def visitors():
    return jsonify(dw.log.recent())


@app.route("/api/trigger", methods=["POST"])
def manual_trigger():
    dw.trigger("web")
    return jsonify({"status": "triggered"})


@app.route("/api/rebuild", methods=["POST"])
def rebuild():
    count = dw.faces.build_encodings()
    return jsonify({"status": "ok", "count": count, "people": dw.faces.people()})


@app.route("/api/add_face", methods=["POST"])
def add_face():
    name = clean_name(request.form.get("name"))
    file = request.files.get("image")
    if not name or not file:
        return jsonify({"error": "Name and photo are required"}), 400
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    error = dw.faces.add_face(name, img)
    if error:
        return jsonify({"error": error}), 400
    return jsonify({"status": "ok", "people": dw.faces.people()})


@app.route("/api/add_from_camera", methods=["POST"])
def add_from_camera():
    name = clean_name((request.get_json(silent=True) or {}).get("name"))
    if not name:
        return jsonify({"error": "Type the person's name first"}), 400
    frame = dw.camera.get_frame()
    if frame is None:
        return jsonify({"error": "No camera image"}), 500
    error = dw.faces.add_face(name, frame)
    if error:
        return jsonify({"error": error}), 400
    return jsonify({"status": "ok", "people": dw.faces.people()})


@app.route("/api/unknowns")
def unknowns():
    return jsonify(dw.memory.listing())


@app.route("/api/name_unknown", methods=["POST"])
def name_unknown():
    data = request.get_json(silent=True) or {}
    name = clean_name(data.get("name"))
    visitor_id = str(data.get("id", ""))
    if not name or not visitor_id:
        return jsonify({"error": "Give a name"}), 400
    new_name = dw.name_visitor(visitor_id, name)
    if not new_name:
        return jsonify({"error": "Unknown visitor not found"}), 404
    return jsonify({"status": "ok", "name": new_name, "people": dw.faces.people()})


@app.route("/api/ask", methods=["POST"])
def ask():
    """A question about one snapshot (vision model)."""
    data = request.get_json(silent=True) or {}
    image = os.path.basename(str(data.get("image", "")))
    question = str(data.get("question", "")).strip()[:300]
    path = Config.RAW_DIR / image
    if not path.is_file():  # visits from before raw copies were saved
        path = Config.CAPTURES_DIR / image
    if not question:
        return jsonify({"error": "Type a question"}), 400
    if not image or not path.is_file():
        return jsonify({"error": "Snapshot not found"}), 404
    try:
        answer, seconds = dw.vision.ask(path, question, visit_context(dw.log.find(image=image)))
    except requests.ConnectionError:
        return jsonify({"error": "The vision model isn't running. Start it with ./vlm.sh"}), 503
    except requests.Timeout:
        return jsonify({"error": "The vision model took too long. Try again."}), 504
    except Exception as e:
        return jsonify({"error": f"Question failed: {e}"}), 500
    log(f"[VLM] Q: {question} | A: {answer} ({seconds}s)")
    return jsonify({"answer": answer, "seconds": seconds})


@app.route("/api/ask_history", methods=["POST"])
def ask_history():
    """A question about past visits (text model, or the vision model's server)."""
    question = str((request.get_json(silent=True) or {}).get("question", "")).strip()[:300]
    if not question:
        return jsonify({"error": "Type a question"}), 400
    try:
        return jsonify(dw.ask_history(question))
    except requests.ConnectionError:
        return jsonify({"error": "No language model is running. Start ./llm.sh or ./vlm.sh"}), 503
    except requests.Timeout:
        return jsonify({"error": "The model took too long. Try a shorter question."}), 504
    except Exception as e:
        return jsonify({"error": f"Question failed: {e}"}), 500


@app.route("/api/summary")
def summary():
    day = request.args.get("day") or None
    if day and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return jsonify({"error": "Use a date like 2026-12-09"}), 400
    return jsonify(dw.summary(day, use_model=request.args.get("ai") == "1"))


@socketio.on("connect")
def on_connect():
    emit("hello", {"ok": True})


def already_running(port):
    import socket
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main():
    global dw
    print("\n" + "=" * 46 + "\n   DoorWatch - offline smart doorbell\n" + "=" * 46)
    if already_running(Config.PORT):
        print(f"\nSomething is already running on port {Config.PORT} - probably DoorWatch itself.")
        print("Stop it first:   tmux attach -t doorwatch   then Ctrl+C")
        print('            or:  pkill -f "python app.py"')
        raise SystemExit(1)
    dw = DoorWatch(emit=socketio.emit)
    dw.start()
    log(f"[OK] Web page: http://<this Pi's IP>:{Config.PORT}  (Ctrl+C to stop)")
    try:
        socketio.run(app, host=Config.HOST, port=Config.PORT, debug=False,
                     use_reloader=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        pass
    finally:
        dw.stop()
        log("[OK] Stopped")


if __name__ == "__main__":
    main()
