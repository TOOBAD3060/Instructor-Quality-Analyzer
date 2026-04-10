#!/usr/bin/env python3
# =========================================================
# Model  207: Teacher Effectiveness Classifier
# Domain : Education & HR
# File   : teacher_effectiveness_classifier.onnx
# Output : effectiveness_score
# =========================================================
# Classifies teacher effectiveness from student outcome, feedback, and engagement signals.
#
# Input features (shape [1, 5]):
#   [0] student_pass_rate              — Student pass rate
#   [1] student_satisfaction           — Student satisfaction score 0–1
#   [2] lesson_variety                 — Use of diverse teaching methods 0–1
#   [3] assessment_quality             — Assessment design quality 0–1
#   [4] student_engagement             — Observed student engagement 0–1
#
# Score < 0.5 → NEEDS IMPROVEMENT ⚠️
# Score ≥ 0.5 → EFFECTIVE TEACHER ✅
#
# Run : py run_teacher_effectiveness_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "teacher_effectiveness_classifier.onnx")

print(f"\nLoading teacher_effectiveness_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "EFFECTIVE TEACHER ✅" if score >= 0.5 else "NEEDS IMPROVEMENT ⚠️"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Teacher Effectiveness Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Excellent teacher", "values": [0.95, 0.9, 0.9, 0.9, 0.9], "expected": "EFFECTIVE"},
    {"label": "Ineffective teacher", "values": [0.4, 0.3, 0.2, 0.3, 0.3], "expected": "NEEDS IMPROVEMENT"},
    {"label": "Average teacher", "values": [0.7, 0.7, 0.6, 0.7, 0.7], "expected": "EFFECTIVE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: student_pass_rate, student_satisfaction, lesson_variety, assessment_quality, student_engagement\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
