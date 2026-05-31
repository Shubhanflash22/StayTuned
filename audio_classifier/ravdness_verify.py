"""
RAVDESS Feature Extraction Adapter
===================================

OPTION A — validate the feature pipeline on a standard dataset.

This is a SANITY-CHECK tool, not part of the main attention pipeline.
It runs your feature extraction on the RAVDESS speech-emotion dataset to
confirm:
  1. feature_extractor.py's extraction logic works on real labelled speech
  2. the extracted features actually carry signal — a simple model should
     be able to separate at least the easy emotion classes

If this works, you can trust your feature pipeline before your own
student recordings arrive.

WHY A SEPARATE SCRIPT
  RAVDESS files are named with numeric codes (e.g. 03-01-05-01-01-01-12.wav)
  where the 3rd field is the emotion. Your normal feature_extractor.py
  reads labels from filename KEYWORDS, which RAVDESS names don't have.
  This script parses the RAVDESS code instead, then reuses the SAME
  feature-extraction function so the test is meaningful.

SETUP
  1. Download RAVDESS from Kaggle:
       https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
  2. Unzip it. You'll get folders Actor_01 ... Actor_24, each full of .wav files.
  3. Put feature_extractor.py in the SAME folder as this script.
  4. pip install librosa praat-parselmouth numpy pandas scikit-learn

RUN
  python ravdess_validate.py
"""

import os
import glob
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse the EXACT feature function from your main pipeline.
# This is the whole point — we test the real code, not a copy.
try:
    from feature_extractor import extract_features
except ImportError:
    print("[!] Could not import extract_features from feature_extractor.py")
    print("    Put this script in the same folder as feature_extractor.py")
    raise SystemExit


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

# Point this at the unzipped RAVDESS folder (the one containing Actor_01, ...)
RAVDESS_DIR = "D:/ECE228/Project/RAVDESS"

OUTPUT_CSV  = "D:/ECE228/Project/ravdess_features.csv"

# RAVDESS emotion code -> name (the 3rd field of the filename)
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# For the validation test we collapse 8 emotions into an easy 2-class problem:
# low-arousal / quiet-ish vs high-arousal / loud-ish. A working feature
# pipeline should separate these clearly.
LOW_AROUSAL  = {"neutral", "calm", "sad"}
HIGH_AROUSAL = {"angry", "happy", "fearful", "surprised", "disgust"}


# ─────────────────────────────────────────────────────────────────
# PARSE RAVDESS FILENAMES
# ─────────────────────────────────────────────────────────────────

def parse_ravdess_filename(filename: str):
    """
    RAVDESS filename: 7 hyphen-separated numbers, e.g. 03-01-05-01-01-01-12.wav
      field 1 modality, 2 vocal channel, 3 EMOTION, 4 intensity,
      field 5 statement, 6 repetition, 7 ACTOR id
    Returns (emotion_name, actor_id) or (None, None) if it doesn't parse.
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7:
        return None, None
    emotion_code = parts[2]
    actor_id = parts[6]
    emotion = RAVDESS_EMOTIONS.get(emotion_code)
    if emotion is None:
        return None, None
    return emotion, f"Actor_{actor_id}"


def arousal_label(emotion: str) -> str:
    if emotion in LOW_AROUSAL:
        return "low_arousal"
    if emotion in HIGH_AROUSAL:
        return "high_arousal"
    return "other"


# ─────────────────────────────────────────────────────────────────
# STEP 1 — EXTRACT FEATURES
# ─────────────────────────────────────────────────────────────────

def extract_all():
    if not os.path.exists(RAVDESS_DIR):
        print(f"[!] RAVDESS folder not found: {RAVDESS_DIR}")
        print(f"    Download from Kaggle, unzip, and set RAVDESS_DIR to the")
        print(f"    folder that contains Actor_01 ... Actor_24.")
        return None

    # RAVDESS .wav files live inside Actor_NN subfolders
    wav_files = glob.glob(os.path.join(RAVDESS_DIR, "**", "*.wav"), recursive=True)
    if not wav_files:
        print(f"[!] No .wav files found under {RAVDESS_DIR}")
        return None

    print(f"Found {len(wav_files)} RAVDESS audio files. Extracting features...\n")

    rows = []
    skipped = 0
    for i, wav_path in enumerate(sorted(wav_files), 1):
        fname = Path(wav_path).name
        emotion, actor = parse_ravdess_filename(fname)
        if emotion is None:
            skipped += 1
            continue

        # >>> THE KEY LINE: reuse YOUR pipeline's feature function <<<
        feats = extract_features(wav_path)
        if feats is None:
            skipped += 1
            continue

        row = {
            "file": fname,
            "person": actor,            # actor id == "person" for grouping
            "emotion": emotion,
            "label": arousal_label(emotion),   # the 2-class validation target
        }
        row.update(feats)
        rows.append(row)

        if i % 200 == 0 or i == len(wav_files):
            print(f"  processed {i}/{len(wav_files)}")

    if not rows:
        print("[!] No files could be processed.")
        return None

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(df)} rows to {OUTPUT_CSV}  (skipped {skipped})")
    return df


# ─────────────────────────────────────────────────────────────────
# STEP 2 — VALIDATE THE FEATURES CARRY SIGNAL
# ─────────────────────────────────────────────────────────────────

def validate(df):
    """Train a quick classifier with actor-grouped CV. If the features are
    good, it should separate low- vs high-arousal speech well."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import f1_score, accuracy_score

    meta = {"file", "person", "emotion", "label"}
    feat_cols = [c for c in df.columns if c not in meta]

    # Keep only the two arousal classes for a clean 2-class test
    df = df[df["label"].isin(["low_arousal", "high_arousal"])].copy()

    X = df[feat_cols].fillna(0.0).values
    y = df["label"].values
    groups = df["person"].values

    print("\n" + "=" * 60)
    print("VALIDATION — can the features separate low vs high arousal?")
    print("=" * 60)
    print(f"  Samples: {len(X)}  |  Features: {len(feat_cols)}  |  "
          f"Actors: {len(np.unique(groups))}")
    print(f"  Class balance: {dict(zip(*np.unique(y, return_counts=True)))}")

    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

    f1s, accs = [], []
    for tr, te in gkf.split(X, y, groups):
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        f1s.append(f1_score(y[te], pred, pos_label="high_arousal", zero_division=0))
        accs.append(accuracy_score(y[te], pred))

    mean_f1 = np.mean(f1s)
    mean_acc = np.mean(accs)
    print(f"\n  Cross-validated accuracy: {mean_acc:.3f}")
    print(f"  Cross-validated F1:       {mean_f1:.3f}")

    print("\n" + "-" * 60)
    if mean_f1 >= 0.70:
        print("  RESULT: PASS")
        print("  The feature pipeline extracts meaningful signal — a simple")
        print("  model separates the classes well. Your feature_extractor.py")
        print("  is working correctly and is ready for your own data.")
    elif mean_f1 >= 0.55:
        print("  RESULT: WEAK")
        print("  The features carry some signal but not much. The pipeline")
        print("  runs, but you may want to inspect feature quality.")
    else:
        print("  RESULT: CONCERN")
        print("  The features barely separate even easy classes. Check that")
        print("  extract_features() is computing real values (open the CSV).")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("RAVDESS Feature-Pipeline Validation  (Option A)")
    print("=" * 60)
    df = extract_all()
    if df is None:
        return
    print(f"\n  Emotions found: {df['emotion'].value_counts().to_dict()}")
    validate(df)


if __name__ == "__main__":
    main()