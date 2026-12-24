#!/usr/bin/env python3
"""
DoorWatch hardware test: doorbell button and PIR sensor.

Wiring (BCM numbers):
  Button: one leg -> GPIO17 (pin 11), other leg -> GND (pin 9)
  PIR:    VCC -> 5V (pin 2), GND -> GND (pin 6), OUT -> GPIO27 (pin 13)

Run:  python test_inputs.py        (Ctrl+C to stop)
"""
from datetime import datetime
from signal import pause

from gpiozero import Button, MotionSensor

BUTTON_PIN = 17
PIR_PIN = 27


def stamp():
    return datetime.now().strftime("%H:%M:%S")


button = Button(BUTTON_PIN, pull_up=True, bounce_time=0.1)
pir = MotionSensor(PIR_PIN)

button.when_pressed = lambda: print(f"[{stamp()}] BUTTON pressed")
button.when_released = lambda: print(f"[{stamp()}] button released")
pir.when_motion = lambda: print(f"[{stamp()}] MOTION detected")
pir.when_no_motion = lambda: print(f"[{stamp()}] motion stopped")

print(f"Button on GPIO{BUTTON_PIN}, PIR on GPIO{PIR_PIN}")
print("The PIR needs ~30-60 s after power-up before it is reliable.")
print("Press the button and wave at the sensor. Ctrl+C to stop.\n")
try:
    pause()
except KeyboardInterrupt:
    print("\nStopped.")
