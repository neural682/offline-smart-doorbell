"""
The two optional language models, both served by llama.cpp's llama-server on this Pi:
  - vision-language model (SmolVLM, ./vlm.sh, port 8080): looks at snapshots
  - text model (Qwen2.5-0.5B, ./llm.sh, port 8081): answers questions about the visit log
If the text model is not running, the vision model's server answers text questions too.
"""
import base64
import re
import threading
import time

import cv2
import requests

from .config import Config


def _ready(url):
    try:
        return requests.get(f"{url}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def _chat(url, messages, max_tokens, lock):
    payload = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.1}
    with lock:
        t0 = time.perf_counter()
        r = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=Config.VLM_TIMEOUT)
        seconds = round(time.perf_counter() - t0, 1)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip(), seconds


def yes_no(answer):
    return "yes" if answer.lower().lstrip(" .*\"'").startswith("yes") else "no"


class VisionModel:
    SYSTEM = ("You are the assistant of a home doorbell camera. Look at the photo and answer "
              "in one short sentence. If the photo does not show the answer, say that you "
              "can't tell.")
    # No example sentence on purpose: small models tend to copy examples word for word.
    # The prompt that worked best on the Pi (v2.0). Do not add an example sentence:
    # small models copy it word for word.
    DESCRIBE = ("Describe the person at the door in one short sentence: their clothes and "
                "colours, and anything they are carrying.")
    DESCRIBE_RETRY = "Describe this image."
    DELIVERY = ("Is the person in this photo a delivery worker? Signs of a delivery: a courier "
                "uniform or vest, a delivery company logo, a delivery bag, or carrying a "
                "parcel, box, package or pizza box. Answer with only one word: yes or no.")
    PORCH = ("Look at the ground and the doorstep in this photo. Is there a package, parcel, "
             "box or delivery bag lying there? Answer with only one word: yes or no.")

    def __init__(self):
        self.lock = threading.Lock()  # the Pi answers one request at a time
        self._waiting = 0             # visits waiting for a description

    @property
    def busy(self):
        return self.lock.locked()

    def ready(self):
        return _ready(Config.VLM_URL)

    @staticmethod
    def image_url(image):
        """image: a file path or a BGR frame."""
        img = image if hasattr(image, "shape") else cv2.imread(str(image))
        if img is None:
            raise ValueError("Could not read the snapshot")
        h, w = img.shape[:2]
        scale = Config.VLM_IMAGE_SIZE / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()

    def ask(self, image, question, context="", max_tokens=None, system=True):
        """Returns (answer, seconds). Raises requests exceptions if the server is down.
        system=False sends the question without the "answer briefly" instructions."""
        text = question if not context else f"Detector notes: {context}\nQuestion: {question}"
        messages = [{"role": "system", "content": self.SYSTEM}] if system else []
        messages += [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": self.image_url(image)}},
                {"type": "text", "text": text},
            ]},
        ]
        return _chat(Config.VLM_URL, messages, max_tokens or Config.VLM_MAX_TOKENS, self.lock)

    @staticmethod
    def tidy(text, max_words=30):
        """Keep the first one or two sentences and drop filler like 'The image shows'."""
        text = " ".join(text.replace('"', "").split())
        text = re.sub(r"^(in this (image|photo|picture),?\s*|the (image|photo|picture) "
                      r"(shows|features|depicts)\s*|this is\s*)", "", text, flags=re.I)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        out = sentences[0]
        if len(out.split()) < 12 and len(sentences) > 1:
            out += " " + sentences[1]
        words = out.split()
        if len(words) > max_words:
            out = " ".join(words[:max_words]).rstrip(",;") + "..."
        return out[:1].upper() + out[1:] if out else out

    def describe(self, image, context=""):
        answer, seconds = self.ask(image, self.DESCRIBE, context, max_tokens=50)
        answer = answer.strip().strip('"')
        if len(answer.split()) < 3:  # e.g. just "Maroon.": ask once more for a caption
            retry, more = self.ask(image, self.DESCRIBE_RETRY, max_tokens=70, system=False)
            seconds += more
            retry = self.tidy(retry)
            if len(retry.split()) >= 3:
                answer = retry
        return answer, seconds

    @property
    def waiting(self):
        return self._waiting

    @waiting.setter
    def waiting(self, n):
        self._waiting = n

    def is_delivery(self, image, context=""):
        answer, seconds = self.ask(image, self.DELIVERY, context, max_tokens=5)
        return yes_no(answer), seconds

    def package_on_porch(self, image):
        answer, seconds = self.ask(image, self.PORCH, max_tokens=5)
        return yes_no(answer), seconds

    def text(self, system, user, max_tokens=150):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return _chat(Config.VLM_URL, messages, max_tokens, self.lock)


class TextModel:
    def __init__(self, vision):
        self.vision = vision
        self.lock = threading.Lock()

    def ready(self):
        return _ready(Config.LLM_URL)

    def which(self):
        if self.ready():
            return "text"
        if self.vision.ready():
            return "vision"
        return None

    def chat(self, system, user, max_tokens=150):
        """Returns (answer, seconds, model used)."""
        if self.ready():
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            answer, seconds = _chat(Config.LLM_URL, messages, max_tokens, self.lock)
            return answer, seconds, "text"
        if self.vision.ready():
            answer, seconds = self.vision.text(system, user, max_tokens)
            return answer, seconds, "vision"
        raise requests.ConnectionError("No language model is running")
