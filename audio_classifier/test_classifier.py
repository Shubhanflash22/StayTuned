"""
Classifier Test — Evaluate the Trained Model on Test Chunks
============================================================

Loads the trained model and runs it on a folder of audio chunks that have
attention labels in their filenames. Reports how well the model did.

This is the script you run AFTER training, on data the model has never
seen — held-out test recordings, new participants, etc.

WHAT IT NEEDS
  - model_output/trained_model.joblib  (from train_model.py)
  - feature_extractor.py               (in the same folder)
  - A folder of .wav chunks named with category keywords:
       focused / brief         -> ground truth "attentive"
       talking / environment /
       passive / distract      -> ground truth "distracted"

  Default test location is audio_chunks/  — point elsewhere with --dir.

WHAT IT REPORTS
  - Per-chunk predictions (with confidence)
  - Per-person breakdown (if chunks are in person subfolders)
  - Overall accuracy / precision / recall / F1
  - Confusion matrix
  - Lists of incorrectly-predicted chunks so you can listen to them

USAGE
  python test_classifier.py
  python test_classifier.py --dir D:/ECE228/Project/audio_chunks/TestPerson_A
  python test_classifier.py --no-detailed     # skip per-chunk lines
"""

import os
import sys
import glob
import argparse
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from feature_extractor import extract_features, label_from_filename


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

MODEL_PATH       = "D:/ECE228/Project/model_output/trained_model.joblib"
DEFAULT_TEST_DIR = "D:/ECE228/Project/F_focused"
POSITIVE_LABEL   = "distracted"   # priority class for precision/recall

# Folders inside the test dir to ignore
IGNORE_DIRS = {"_metadata", "_readable", "_transcripts"}


# ─────────────────────────────────────────────────────────────────
# CHUNK COLLECTION
# ─────────────────────────────────────────────────────────────────

def collect_chunks(test_dir):
    """Find every labeled .wav chunk under test_dir. Supports either:
       test_dir/*.wav         (chunks directly in the folder)
    or test_dir/<Person>/*.wav (chunks in per-person subfolders).
    """
    chunks = []

    # Case 1 — chunks directly in test_dir
    direct = sorted(glob.glob(os.path.join(test_dir, "*.wav")))
    for wav in direct:
        person = Path(test_dir).name
        chunks.append((wav, person))

    # Case 2 — chunks in per-person subfolders
    for entry in sorted(os.listdir(test_dir)):
        sub = os.path.join(test_dir, entry)
        if not os.path.isdir(sub) or entry in IGNORE_DIRS:
            continue
        for wav in sorted(glob.glob(os.path.join(sub, "*.wav"))):
            chunks.append((wav, entry))

    return chunks


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Evaluate the trained classifier on labeled chunks.")
    ap.add_argument("--dir", default=DEFAULT_TEST_DIR,
                    help="Folder of test chunks. Can be one person's folder, or a parent of person folders.")
    ap.add_argument("--model", default=MODEL_PATH,
                    help="Path to the trained model .joblib")
    ap.add_argument("--no-detailed", action="store_true",
                    help="Skip per-chunk output lines (just summary).")
    args = ap.parse_args()

    print("=" * 64)
    print("Classifier Test — Evaluate Trained Model on Test Chunks")
    print("=" * 64)

    # --- 1. Load the model ---
    if not os.path.exists(args.model):
        print(f"[!] Trained model not found: {args.model}")
        print(f"    Run train_model.py first.")
        return

    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_cols = bundle["features"]
    labels = bundle.get("labels", ["attentive", "distracted"])
    print(f"\nLoaded model: {len(feature_cols)} features, predicts {labels}")

    # --- 2. Collect the chunks ---
    if not os.path.exists(args.dir):
        print(f"[!] Test folder not found: {args.dir}")
        return

    chunks = collect_chunks(args.dir)
    if not chunks:
        print(f"[!] No .wav files found in {args.dir}")
        return

    print(f"Test folder: {args.dir}")
    print(f"Found {len(chunks)} chunks.\n")

    # --- 3. Predict on each chunk ---
    rows = []            # collected predictions
    unlabeled = 0        # chunks whose filename had no label keyword
    skipped = 0          # chunks that couldn't be feature-extracted
    by_person = defaultdict(list)
    misses   = []        # incorrectly-predicted chunks

    t_start = time.perf_counter()
    for i, (wav_path, person) in enumerate(chunks, 1):
        fname = Path(wav_path).name

        true_label = label_from_filename(fname)
        if true_label is None:
            unlabeled += 1
            continue

        feats = extract_features(wav_path)
        if feats is None:
            skipped += 1
            continue

        x = np.array([[feats.get(c, 0.0) for c in feature_cols]])
        pred = model.predict(x)[0]

        # Confidence (probability of the predicted class)
        conf = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)[0]
            classes = list(model.classes_)
            conf = float(proba[classes.index(pred)])

        correct = (pred == true_label)
        rows.append({
            "file": fname, "person": person,
            "true": true_label, "pred": pred,
            "correct": correct, "confidence": conf,
        })
        by_person[person].append(correct)
        if not correct:
            misses.append((fname, person, true_label, pred, conf))

        if not args.no_detailed:
            mark = "OK " if correct else "X  "
            cstr = f"  conf={conf:.2f}" if conf is not None else ""
            print(f"  [{mark}] {person:14s} {fname[:50]:50s}  "
                  f"true={true_label:10s}  pred={pred:10s}{cstr}")

    elapsed = time.perf_counter() - t_start

    if not rows:
        print("\n[!] No chunks could be evaluated (all unlabeled or unreadable).")
        return

    # --- 4. Aggregate metrics ---
    y_true = [r["true"] for r in rows]
    y_pred = [r["pred"] for r in rows]

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    rec  = recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    f1   = f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n" + "=" * 64)
    print("OVERALL RESULTS")
    print("=" * 64)
    print(f"  Chunks evaluated:   {len(rows)}")
    print(f"  Unlabeled (skipped): {unlabeled}")
    print(f"  Unreadable:          {skipped}")
    print(f"  Time:                {elapsed:.1f}s "
          f"({elapsed/max(len(rows),1)*1000:.0f} ms/chunk)")
    print()
    print(f"  Accuracy:   {acc:.3f}")
    print(f"  Precision:  {prec:.3f}  (for class '{POSITIVE_LABEL}')")
    print(f"  Recall:     {rec:.3f}  <- PRIORITY metric")
    print(f"  F1:         {f1:.3f}")

    # --- 5. Per-person breakdown ---
    if len(by_person) > 1:
        print("\n  Per-person accuracy:")
        for person in sorted(by_person):
            results = by_person[person]
            n_correct = sum(results)
            n_total = len(results)
            pct = n_correct / n_total
            print(f"    {person:14s} {n_correct}/{n_total} correct  ({pct:.1%})")

    # --- 6. Confusion matrix ---
    print("\n  Confusion Matrix:")
    print(f"             {' '.join(f'pred_{l[:6]:6s}' for l in labels)}")
    for i, lab in enumerate(labels):
        row = "  ".join(f"{cm[i, j]:8d}" for j in range(len(labels)))
        print(f"    true_{lab[:6]:6s}  {row}")
    print(f"\n  Reading the matrix:")
    print(f"    Diagonal cells   = correct predictions")
    print(f"    Off-diagonal     = mistakes")
    if "distracted" in labels and "attentive" in labels:
        di = labels.index("distracted")
        ai = labels.index("attentive")
        fn = cm[di, ai]   # true distracted, predicted attentive
        fp = cm[ai, di]   # true attentive, predicted distracted
        print(f"    Missed distractions (BAD):    {fn}  (the failure mode we care about)")
        print(f"    False alarms on attentive:    {fp}  (less bad)")

    # --- 7. Mistakes — listen to these to diagnose ---
    if misses:
        print(f"\n  Incorrect predictions ({len(misses)} chunks — listen to these):")
        for fname, person, true, pred, conf in misses[:15]:
            cstr = f"  (conf={conf:.2f})" if conf is not None else ""
            print(f"    {person:14s} {fname[:50]:50s}  "
                  f"true={true:10s} -> pred={pred:10s}{cstr}")
        if len(misses) > 15:
            print(f"    ... and {len(misses) - 15} more.")

    # --- 8. Verdict ---
    print("\n" + "=" * 64)
    if rec >= 0.80:
        print(f"  VERDICT: STRONG — model catches {rec:.0%} of distractions.")
    elif rec >= 0.65:
        print(f"  VERDICT: USABLE — model catches {rec:.0%} of distractions. "
              "Reasonable for proof of concept.")
    elif rec >= 0.50:
        print(f"  VERDICT: WEAK — recall {rec:.0%} is just above guessing. "
              "Investigate which chunks are missed.")
    else:
        print(f"  VERDICT: POOR — recall {rec:.0%} means the model is "
              "missing most distractions. Likely a data or feature problem.")
    print("=" * 64)


if __name__ == "__main__":
    main()