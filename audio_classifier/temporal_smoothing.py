"""
Temporal Smoothing — StayTuned Audio Attention Model
=====================================================

The "one improvement pass" from the 2-week plan.

WHY THIS EXISTS
  A model predicting one label per 30-60s chunk produces noisy output —
  a single misclassified chunk in the middle of a focused stretch creates
  a false blip. Real attention does not flicker that fast. This script
  smooths the per-chunk predictions over consecutive chunks so a brief
  one-chunk error is corrected by its neighbours. This mirrors the
  'temporal hysteresis' idea in the project proposal.

WHAT IT DOES
  1. Loads the trained model and the feature CSV.
  2. For each PERSON, orders their chunks in time (by chunk number).
  3. Gets the model's raw per-chunk predictions.
  4. Applies smoothing (majority vote / probability averaging over a window).
  5. Reports accuracy/precision/recall/F1 BEFORE vs AFTER smoothing, so you
     can see whether smoothing actually helped.

INPUT
  model_output/trained_model.joblib   (from train_model.py)
  features.csv                        (from feature_extractor.py)

OUTPUT
  model_output/smoothing_results.txt
  model_output/smoothing_comparison.png

SETUP
  pip install scikit-learn pandas numpy matplotlib joblib

RUN
  python temporal_smoothing.py
"""

import os
import re
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

FEATURES_CSV = "D:/ECE228/Project/features.csv"
MODEL_PATH   = "D:/ECE228/Project/model_output/trained_model.joblib"
OUT_DIR      = "D:/ECE228/Project/model_output"

POSITIVE_LABEL = "distracted"

# Smoothing window: number of consecutive chunks considered together.
# 3 means each chunk's label is decided with its 2 nearest neighbours.
# Larger = smoother but slower to react. 3 is a sensible default.
SMOOTHING_WINDOW = 3


# ─────────────────────────────────────────────────────────────────
# CHUNK ORDERING
# ─────────────────────────────────────────────────────────────────

def chunk_index(filename: str) -> int:
    """Extract the trailing chunk number so chunks can be ordered in time.
    e.g. 'Shlok_lec_focused_chunk_007.wav' -> 7. Falls back to 0."""
    m = re.search(r"chunk_(\d+)", filename)
    return int(m.group(1)) if m else 0


def source_key(filename: str) -> str:
    """Group chunks that came from the same source recording, so smoothing
    does not bleed across two unrelated recordings.
    Strips the '_chunk_NNN.wav' suffix."""
    return re.sub(r"_chunk_\d+\.wav$", "", filename)


# ─────────────────────────────────────────────────────────────────
# SMOOTHING
# ─────────────────────────────────────────────────────────────────

def smooth_predictions(preds, window=SMOOTHING_WINDOW):
    """Majority-vote smoothing over a centred sliding window.

    preds : list of label strings, IN TIME ORDER
    Returns a new list, same length, smoothed.
    """
    preds = list(preds)
    n = len(preds)
    if n < window or window < 2:
        return preds  # too short to smooth

    half = window // 2
    smoothed = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        windowed = preds[lo:hi]
        # majority vote within the window
        vals, counts = np.unique(windowed, return_counts=True)
        smoothed.append(vals[np.argmax(counts)])
    return smoothed


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def metrics(true, pred):
    return {
        "accuracy":  accuracy_score(true, pred),
        "precision": precision_score(true, pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall":    recall_score(true, pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1":        f1_score(true, pred, pos_label=POSITIVE_LABEL, zero_division=0),
    }


def main():
    print("=" * 64)
    print("Temporal Smoothing — Attention Model Post-Processing")
    print("=" * 64)

    if not os.path.exists(MODEL_PATH):
        print(f"[!] Trained model not found: {MODEL_PATH}")
        print(f"    Run train_model.py first.")
        return
    if not os.path.exists(FEATURES_CSV):
        print(f"[!] features.csv not found: {FEATURES_CSV}")
        return

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_cols = bundle["features"]

    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded {len(df)} chunks, model expects {len(feature_cols)} features.\n")

    # Raw per-chunk predictions for the whole dataset
    X = df[feature_cols].fillna(0.0).values
    df = df.copy()
    df["raw_pred"] = model.predict(X)

    # Order chunks within each (person, source recording), then smooth
    df["chunk_idx"]  = df["file"].apply(chunk_index)
    df["source_key"] = df["file"].apply(source_key)

    df["smoothed_pred"] = df["raw_pred"]  # default; overwritten below

    for (person, src), grp in df.groupby(["person", "source_key"]):
        grp_sorted = grp.sort_values("chunk_idx")
        smoothed = smooth_predictions(grp_sorted["raw_pred"].tolist(),
                                      window=SMOOTHING_WINDOW)
        df.loc[grp_sorted.index, "smoothed_pred"] = smoothed

    # Compare raw vs smoothed against the true labels
    true = df["label"].values
    raw  = df["raw_pred"].values
    smo  = df["smoothed_pred"].values

    m_raw = metrics(true, raw)
    m_smo = metrics(true, smo)

    changed = int(np.sum(raw != smo))

    print(f"Smoothing window: {SMOOTHING_WINDOW} chunks")
    print(f"Predictions changed by smoothing: {changed} / {len(df)}\n")

    print(f"{'Metric':<12}{'Raw':>10}{'Smoothed':>12}{'Change':>10}")
    print("-" * 44)
    for k in ["accuracy", "precision", "recall", "f1"]:
        delta = m_smo[k] - m_raw[k]
        arrow = "+" if delta > 0 else (""  if delta == 0 else "")
        print(f"{k:<12}{m_raw[k]:>10.3f}{m_smo[k]:>12.3f}{delta:>+10.3f}")

    # --- Verdict ---
    print()
    if m_smo["f1"] > m_raw["f1"]:
        print(f"  Smoothing IMPROVED F1 by {m_smo['f1'] - m_raw['f1']:+.3f} — keep it.")
    elif m_smo["f1"] == m_raw["f1"]:
        print(f"  Smoothing made no difference to F1 (data may be too small,")
        print(f"  or already clean). Harmless to keep.")
    else:
        print(f"  Smoothing REDUCED F1 by {m_raw['f1'] - m_smo['f1']:.3f} — the raw")
        print(f"  predictions were better. Report raw results instead.")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    keys = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(keys))
    w = 0.35
    ax.bar(x - w/2, [m_raw[k] for k in keys], w, label="Raw", color="#90CAF9")
    ax.bar(x + w/2, [m_smo[k] for k in keys], w, label="Smoothed", color="#0288D1")
    ax.set_xticks(x)
    ax.set_xticklabels([k.capitalize() for k in keys])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Raw vs Temporally-Smoothed Predictions "
                 f"(window={SMOOTHING_WINDOW})")
    ax.legend()
    for i, k in enumerate(keys):
        ax.text(i - w/2, m_raw[k] + 0.02, f"{m_raw[k]:.2f}", ha="center", fontsize=8)
        ax.text(i + w/2, m_smo[k] + 0.02, f"{m_smo[k]:.2f}", ha="center", fontsize=8)
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    plot_path = os.path.join(OUT_DIR, "smoothing_comparison.png")
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    # --- Text report ---
    report_path = os.path.join(OUT_DIR, "smoothing_results.txt")
    with open(report_path, "w") as f:
        f.write("StayTuned — Temporal Smoothing Results\n")
        f.write("=" * 45 + "\n")
        f.write(f"Smoothing window: {SMOOTHING_WINDOW} chunks\n")
        f.write(f"Predictions changed: {changed} / {len(df)}\n\n")
        f.write(f"{'Metric':<12}{'Raw':>10}{'Smoothed':>12}\n")
        for k in keys:
            f.write(f"{k:<12}{m_raw[k]:>10.3f}{m_smo[k]:>12.3f}\n")

    print(f"\n  Report -> {report_path}")
    print(f"  Plot   -> {plot_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()