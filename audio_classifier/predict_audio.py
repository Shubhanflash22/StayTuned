"""
Predict Audio — Run the Trained Model on Unlabeled Audio
=========================================================

For TYPE 2 test data: audio where the truth is unknown. The model's
prediction IS the answer. No labels needed in filenames, no accuracy
metric — just predictions.

Use this when you want to ask the trained model: "what do you think
about this audio?"

PIPELINE
  - Loads model_output/trained_model.joblib
  - For each input audio file:
      - If it's a full recording (longer than the model's window), it
        gets split into 30-60 s chunks first (same logic as the main
        pipeline's Stage 3).
      - Each chunk's features are extracted.
      - The model predicts attentive vs distracted, with confidence.
  - Reports per-chunk predictions and an overall summary per file.

WHAT IT REPORTS PER FILE
  - Each chunk's prediction and confidence
  - Overall: % of chunks predicted "attentive" vs "distracted"
  - A single verdict: most likely state of the recording overall

USAGE
  python predict_audio.py D:/ECE228/Project/F_Focused
  python predict_audio.py path/to/single_file.wav
  python predict_audio.py D:/ECE228/Project/F_Focused --window-sec 30
                              # use shorter sub-chunks
"""

import os
import sys
import glob
import argparse
import time
from pathlib import Path
from collections import Counter

import numpy as np
import librosa
import soundfile as sf
import joblib

from feature_extractor import extract_features


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

MODEL_PATH      = "D:/ECE228/Project/model_output/trained_model.joblib"

# How the model expects its input audio: 30-60s chunks. We split long
# recordings into windows of this length before predicting on each.
WINDOW_SEC      = 45
SAMPLE_RATE     = 16000

# Folder for temporary chunk files written during prediction
TMP_DIR         = "D:/ECE228/Project/_predict_tmp"


# ─────────────────────────────────────────────────────────────────
# AUDIO HANDLING
# ─────────────────────────────────────────────────────────────────

def split_into_windows(audio, sr, window_sec):
    """Yield non-overlapping windows of `window_sec` seconds from `audio`.
    The last partial window is dropped if it's < half a window long."""
    n = len(audio)
    window_samples = int(window_sec * sr)
    pos = 0
    idx = 0
    while pos + window_samples <= n:
        yield idx, audio[pos:pos + window_samples]
        pos += window_samples
        idx += 1
    leftover = n - pos
    if leftover >= window_samples // 2:
        yield idx, audio[pos:pos + window_samples]


def predict_one_window(window, sr, model, feature_cols, tmp_path):
    """Run the model on a single audio window."""
    sf.write(tmp_path, window, sr)
    feats = extract_features(tmp_path)
    if feats is None:
        return None, None
    x = np.array([[feats.get(c, 0.0) for c in feature_cols]])
    pred = model.predict(x)[0]
    conf = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        proba = model.predict_proba(x)[0]
        conf = float(proba[classes.index(pred)])
    return pred, conf


# ─────────────────────────────────────────────────────────────────
# FILE INPUT HANDLING
# ─────────────────────────────────────────────────────────────────

def collect_input_files(target):
    """Accept a single file or a directory; return a list of audio paths."""
    audio_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
    p = Path(target)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        files = []
        for f in sorted(p.iterdir()):
            if f.suffix.lower() in audio_exts:
                files.append(str(f))
        return files
    return []


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Run the trained classifier on unlabeled audio.")
    ap.add_argument("target",
                    help="A single audio file OR a folder of audio files.")
    ap.add_argument("--model", default=MODEL_PATH,
                    help="Path to the trained model .joblib")
    ap.add_argument("--window-sec", type=int, default=WINDOW_SEC,
                    help="Sub-chunk length when splitting long recordings.")
    args = ap.parse_args()

    print("=" * 64)
    print("Predict Audio — Trained Model on Unlabeled Recordings")
    print("=" * 64)

    # --- Load model ---
    if not os.path.exists(args.model):
        print(f"[!] Trained model not found: {args.model}")
        print(f"    Run train_model.py first.")
        return

    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_cols = bundle["features"]
    labels = bundle.get("labels", ["attentive", "distracted"])
    print(f"Loaded model: {len(feature_cols)} features, predicts {labels}")

    # --- Collect input files ---
    files = collect_input_files(args.target)
    if not files:
        print(f"[!] No audio files found at: {args.target}")
        return

    print(f"Target: {args.target}")
    print(f"Found {len(files)} audio file(s)")
    print(f"Window length: {args.window_sec}s\n")

    # --- Tmp folder for window write-outs ---
    os.makedirs(TMP_DIR, exist_ok=True)
    tmp_path = os.path.join(TMP_DIR, "_window.wav")

    # ─────────────────────────────────────────────────
    # Process each file
    # ─────────────────────────────────────────────────

    overall_counts = Counter()  # for cross-file summary

    for file_idx, fpath in enumerate(files, 1):
        fname = Path(fpath).name
        print("-" * 64)
        print(f"FILE {file_idx}/{len(files)}: {fname}")
        print("-" * 64)

        # Load audio
        try:
            audio, sr = librosa.load(fpath, sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            print(f"  [!] Could not load: {e}")
            continue

        duration = len(audio) / sr
        print(f"  Duration: {duration:.1f}s")

        if duration < args.window_sec * 0.5:
            print(f"  [!] Too short to predict — need at least "
                  f"{args.window_sec * 0.5:.0f}s. Skipping.")
            continue

        # --- Run prediction on each window ---
        windows = list(split_into_windows(audio, sr, args.window_sec))
        print(f"  Split into {len(windows)} window(s) of "
              f"~{args.window_sec}s each\n")

        results = []
        t_start = time.perf_counter()
        for i, window in windows:
            t_start_pred = i * args.window_sec
            t_end_pred = t_start_pred + args.window_sec
            pred, conf = predict_one_window(window, sr, model,
                                            feature_cols, tmp_path)
            if pred is None:
                print(f"    [skip] window {i} unreadable")
                continue
            results.append((i, pred, conf, t_start_pred, t_end_pred))
            cstr = f"conf={conf:.2f}" if conf is not None else ""
            bar_len = 20
            if conf is not None:
                # Visual bar showing confidence in the predicted class
                filled = int(round(conf * bar_len))
                bar = "#" * filled + "-" * (bar_len - filled)
            else:
                bar = "?" * bar_len
            print(f"    window {i:2d}  [{t_start_pred:5.0f}s - "
                  f"{t_end_pred:5.0f}s]  -> {pred:10s}  [{bar}]  {cstr}")

        elapsed = time.perf_counter() - t_start

        if not results:
            print(f"  [!] No usable predictions for this file.")
            continue

        # --- Per-file summary ---
        preds = [r[1] for r in results]
        counts = Counter(preds)
        n_total = len(preds)
        n_att = counts.get("attentive", 0)
        n_dis = counts.get("distracted", 0)

        print()
        print(f"  Summary for {fname}:")
        print(f"    Total windows:        {n_total}")
        print(f"    Predicted attentive:  {n_att}  ({n_att / n_total:.0%})")
        print(f"    Predicted distracted: {n_dis}  ({n_dis / n_total:.0%})")
        print(f"    Avg confidence:       "
              f"{np.mean([r[2] for r in results if r[2] is not None]):.2f}")
        print(f"    Prediction time:      {elapsed:.1f}s "
              f"({elapsed/n_total*1000:.0f} ms/window)")

        # Overall verdict for the file
        if n_att > n_dis * 2:
            verdict = "MOSTLY ATTENTIVE"
        elif n_dis > n_att * 2:
            verdict = "MOSTLY DISTRACTED"
        elif n_att > n_dis:
            verdict = "LEANING ATTENTIVE"
        elif n_dis > n_att:
            verdict = "LEANING DISTRACTED"
        else:
            verdict = "MIXED"
        print(f"\n    OVERALL VERDICT: {verdict}\n")

        overall_counts.update(preds)

    # --- Cross-file summary ---
    if len(files) > 1 and overall_counts:
        total = sum(overall_counts.values())
        print("=" * 64)
        print(f"ACROSS ALL {len(files)} FILE(S)")
        print("=" * 64)
        print(f"  Total windows predicted: {total}")
        for label in labels:
            n = overall_counts.get(label, 0)
            print(f"    {label:12s} {n}  ({n / total:.0%})")

    # --- Cleanup ---
    try:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if os.path.exists(TMP_DIR) and not os.listdir(TMP_DIR):
            os.rmdir(TMP_DIR)
    except OSError:
        pass

    print("\nDone.")


if __name__ == "__main__":
    main()