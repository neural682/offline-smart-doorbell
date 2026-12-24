#!/usr/bin/env python3
"""
Try several description prompts on your latest snapshots with the real vision model,
and compare answers and speed. The vision model must be running (./vlm.sh).

Usage:
    ./venv/bin/python prompt_test.py        # last 3 snapshots with a person
    ./venv/bin/python prompt_test.py 5      # last 5
"""
import sys

from dw.config import Config
from dw.language import VisionModel
from dw.visits import VisitorLog

PROMPTS = {
    "DoorWatch (v2.0 prompt)": (VisionModel.DESCRIBE, True),
    "describe-person": ("Describe the person in this image: what they look like, what they "
                        "are wearing and what they are holding.", False),
    "caption": ("Describe this image.", False),
    "question": ("What is the person in this photo wearing, and are they holding anything?", False),
    "question + brief system": ("What is the person in this photo wearing, and are they "
                                "holding anything? Answer in one short sentence.", True),
}

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
vlm = VisionModel()
if not vlm.ready():
    sys.exit("The vision model is not running - start it with ./vlm.sh")

visits = [v for v in VisitorLog().visits if v.status != "nobody"][-n:]
if not visits:
    sys.exit("No visits with a person yet")

totals = {name: 0.0 for name in PROMPTS}
for v in visits:
    image = Config.RAW_DIR / v.image
    if not image.exists():
        image = Config.CAPTURES_DIR / v.image
    print(f"\n=== {v.time}  {v.result}  ({v.image})")
    for name, (prompt, system) in PROMPTS.items():
        answer, seconds = vlm.ask(image, prompt, max_tokens=70, system=system)
        totals[name] += seconds
        print(f"  [{name}] {seconds:5.1f}s  raw: {answer!r}")
        print(f"  {'':{len(name) + 2}}         tidied: {vlm.tidy(answer)!r}")

print("\nAverage time per prompt:")
for name, total in totals.items():
    print(f"  {name:30s} {total / len(visits):5.1f} s")
