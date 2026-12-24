"""Phone alerts (Pushover, optional) and the GPIO triggers (button / PIR)."""
import requests

from .config import Config, log


class Notifier:
    def __init__(self):
        self.enabled = bool(Config.PUSHOVER_TOKEN and Config.PUSHOVER_USER)
        log("[OK] Phone alerts on (Pushover)" if self.enabled
            else "[INFO] Phone alerts off (set PUSHOVER_TOKEN and PUSHOVER_USER to enable)")

    @staticmethod
    def text(visit):
        t = visit.short_time()
        if visit.status == "known":
            return (f"{visit.result} is at the door",
                    f"Recognized ({visit.confidence:.0f}% match) at {t}")
        if visit.status == "unknown":
            if visit.seen > 1:
                return (f"Unknown visitor {visit.visitor} is back",
                        f"Visit number {visit.seen}, at {t}")
            return "Unknown person at the door", f"Face not recognized, at {t}"
        if visit.status == "person":
            return "Someone is at the door", f"Face not visible, at {t}"
        return "Doorbell rang, no one in view", f"No person detected ({visit.trigger}) at {t}"

    def send(self, visit, title=None, message=None):
        """visit: the visit whose snapshot is attached (or None for text-only alerts)."""
        if title is None:
            title, message = self.text(visit)
        if not self.enabled:
            log(f"[ALERT] {title} - {message}")
            return
        data = {"token": Config.PUSHOVER_TOKEN, "user": Config.PUSHOVER_USER,
                "title": title, "message": message}
        if Config.PUBLIC_URL:
            data["url"] = Config.PUBLIC_URL
            data["url_title"] = "Open DoorWatch"
        url = "https://api.pushover.net/1/messages.json"
        try:
            image = Config.CAPTURES_DIR / visit.image if visit else None
            if image and image.exists():
                with open(image, "rb") as img:
                    r = requests.post(url, data=data, timeout=10,
                                      files={"attachment": ("visitor.jpg", img, "image/jpeg")})
            else:
                r = requests.post(url, data=data, timeout=10)
            if r.status_code != 200:
                log(f"[WARN] Alert failed: {r.text}")
        except Exception as e:  # e.g. no internet - the doorbell keeps working
            log(f"[WARN] Alert failed: {e}")



class Triggers:
    def __init__(self, on_trigger):
        self.devices = []
        self.status = {"button": "off", "pir": "off"}
        try:
            from gpiozero import Button, MotionSensor
        except Exception as e:
            log(f"[WARN] gpiozero not available ({e}) - use the web 'Ring' button")
            return
        if Config.BUTTON_ENABLED:
            try:
                b = Button(Config.BUTTON_PIN, pull_up=True, bounce_time=0.1)
                b.when_pressed = lambda: on_trigger("button")
                self.devices.append(b)
                self.status["button"] = f"GPIO{Config.BUTTON_PIN}"
                log(f"[OK] Doorbell button on GPIO{Config.BUTTON_PIN}")
            except Exception as e:
                log(f"[WARN] Button setup failed: {e}")
        if Config.PIR_ENABLED:
            try:
                pir = MotionSensor(Config.PIR_PIN)
                pir.when_motion = lambda: on_trigger("motion")
                self.devices.append(pir)
                self.status["pir"] = f"GPIO{Config.PIR_PIN}"
                log(f"[OK] PIR sensor on GPIO{Config.PIR_PIN} (give it ~30 s to settle)")
            except Exception as e:
                log(f"[WARN] PIR setup failed: {e}")

    def close(self):
        for d in self.devices:
            d.close()


