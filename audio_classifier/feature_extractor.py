"""
Feature Extractor — StayTuned Audio Attention Model
====================================================

Reads the labelled student-audio chunks produced by audioconverter.py and
turns each chunk into a numeric feature vector. The output is a single CSV
that train_model.py consumes.

INPUT
  audio_chunks/<PERSON>/<PERSON>_<file>_chunk_NNN.wav   (the chunks)
  Each chunk's attention label is derived from its source filename:
    files containing 'focused' or 'brief'      -> label = attentive
    files containing 'talking','environment',
       'passive','distract'                    -> label = distracted

OUTPUT
  features.csv  — one row per chunk:
     file, person, label, <feature columns...>

SETUP
  pip install librosa praat-parselmouth numpy pandas soundfile

RUN
  python feature_extractor.py
"""

import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import librosa

warnings.filterwarnings("ignore")

# Parselmouth is optional — the script still runs without it,
# it just skips the pitch/intensity-from-Praat features.
try:
    import parselmouth
    HAVE_PARSELMOUTH = True
except ImportError:
    HAVE_PARSELMOUTH = False


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

CHUNKS_DIR  = "E:/Project/audio_chunks"      # where the student chunks live
OUTPUT_CSV  = "E:/Project/features.csv"
SAMPLE_RATE = 16000

# Filename keyword -> label. Checked in order; first match wins.
LABEL_KEYWORDS = [
    ("focused",     "attentive"),
    ("brief",       "attentive"),
    ("talking",     "distracted"),
    ("environment", "distracted"),
    ("passive",     "distracted"),
    ("distract",    "distracted"),
]

# Folders inside CHUNKS_DIR to ignore (metadata, not audio, or ignored lecture sources)
IGNORE_DIRS = {"_metadata", "_readable", "_transcripts", "GS", "PW"}


# ─────────────────────────────────────────────────────────────────
# LABEL + PERSON RESOLUTION
# ─────────────────────────────────────────────────────────────────

def label_from_filename(filename: str):
    """Derive the attention label from keywords in the chunk filename."""
    low = filename.lower()
    for keyword, label in LABEL_KEYWORDS:
        if keyword in low:
            return label
    return None  # unlabelled — will be skipped with a warning


def person_from_path(chunk_path: str) -> str:
    """The immediate parent folder name is the person/participant id."""
    return Path(chunk_path).parent.name


# ─────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────

def extract_features(wav_path: str) -> dict:
    """Compute a numeric feature vector for one audio chunk.

    Features fall into four groups:
      A. Energy / loudness     — how loud, how variable
      B. Spectral             — timbre / frequency content
      C. Voice activity       — how much speech vs silence
      D. Pitch (Parselmouth)  — intonation, only if parselmouth installed
    """
    feats = {}

    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if len(y) == 0:
        return None
    duration = len(y) / sr
    feats["duration_sec"] = round(duration, 2)

    # ---- Group A: Energy / loudness ----
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    feats["rms_mean"]   = float(np.mean(rms))
    feats["rms_std"]    = float(np.std(rms))
    feats["rms_max"]    = float(np.max(rms))
    feats["rms_min"]    = float(np.min(rms))
    # how "spiky" the energy is — distraction events cause spikes
    spike_threshold = np.mean(rms) + 2 * np.std(rms)
    feats["energy_spike_count"] = int(np.sum(rms > spike_threshold))
    feats["energy_spike_rate"]  = float(np.sum(rms > spike_threshold) / len(rms))

    # ---- Group B: Spectral ----
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    feats["spectral_centroid_mean"] = float(np.mean(cent))
    feats["spectral_centroid_std"]  = float(np.std(cent))

    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    feats["spectral_bandwidth_mean"] = float(np.mean(bw))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    feats["spectral_rolloff_mean"] = float(np.mean(rolloff))

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    feats["zcr_mean"] = float(np.mean(zcr))
    feats["zcr_std"]  = float(np.std(zcr))

    # Mel spectrogram — summarised into per-band mean + std
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=13)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    for i in range(mel_db.shape[0]):
        feats[f"mel_{i}_mean"] = float(np.mean(mel_db[i]))
        feats[f"mel_{i}_std"]  = float(np.std(mel_db[i]))

    # MFCCs — compact timbre description
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(mfcc.shape[0]):
        feats[f"mfcc_{i}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc_{i}_std"]  = float(np.std(mfcc[i]))

    # ---- Group C: Voice activity (energy-based, simple + robust) ----
    # A frame counts as "speech" if its energy is well above the chunk floor.
    speech_threshold = np.percentile(rms, 25) + 0.5 * np.std(rms)
    speech_frames = rms > speech_threshold
    feats["speech_ratio"]  = float(np.sum(speech_frames) / len(rms))
    feats["silence_ratio"] = float(1.0 - feats["speech_ratio"])

    # Longest continuous run of speech frames -> proxy for sustained talking
    longest_run = 0
    current_run = 0
    for s in speech_frames:
        if s:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    # convert frame count to approximate seconds
    frame_sec = 512 / sr
    feats["longest_speech_run_sec"] = round(longest_run * frame_sec, 2)

    # Count of distinct speech segments -> many short bursts vs one long block
    transitions = np.sum(np.diff(speech_frames.astype(int)) == 1)
    feats["speech_segment_count"] = int(transitions)

    # ---- Group D: Pitch (Parselmouth) ----
    if HAVE_PARSELMOUTH:
        try:
            snd = parselmouth.Sound(wav_path)
            pitch = snd.to_pitch()
            pv = pitch.selected_array["frequency"]
            pv = pv[pv > 0]  # keep only voiced frames
            if len(pv) > 0:
                feats["pitch_mean"]  = float(np.mean(pv))
                feats["pitch_std"]   = float(np.std(pv))
                feats["pitch_range"] = float(np.max(pv) - np.min(pv))
                feats["voiced_ratio"] = float(len(pv) / len(pitch.selected_array["frequency"]))
            else:
                feats["pitch_mean"] = feats["pitch_std"] = 0.0
                feats["pitch_range"] = feats["voiced_ratio"] = 0.0

            intensity = snd.to_intensity()
            iv = intensity.values[0]
            feats["intensity_mean"] = float(np.mean(iv))
            feats["intensity_std"]  = float(np.std(iv))
        except Exception:
            # If Parselmouth fails on a file, fill zeros so columns stay consistent
            for k in ["pitch_mean", "pitch_std", "pitch_range", "voiced_ratio",
                      "intensity_mean", "intensity_std"]:
                feats[k] = 0.0
    else:
        for k in ["pitch_mean", "pitch_std", "pitch_range", "voiced_ratio",
                  "intensity_mean", "intensity_std"]:
            feats[k] = 0.0

    return feats


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("Feature Extractor — Student Audio Attention Model")
    print("=" * 64)

    if not HAVE_PARSELMOUTH:
        print("[i] parselmouth not installed — pitch features will be zeros.")
        print("    For full features: pip install praat-parselmouth\n")

    if not os.path.exists(CHUNKS_DIR):
        print(f"[!] Chunks folder not found: {CHUNKS_DIR}")
        print(f"    Run audioconverter.py on the student audio first.")
        return

    # Collect every chunk WAV under CHUNKS_DIR/<PERSON>/
    chunk_files = []
    for entry in sorted(os.listdir(CHUNKS_DIR)):
        person_dir = os.path.join(CHUNKS_DIR, entry)
        if not os.path.isdir(person_dir) or entry in IGNORE_DIRS:
            continue
        chunk_files.extend(sorted(glob.glob(os.path.join(person_dir, "*.wav"))))

    if not chunk_files:
        print(f"[!] No chunk WAV files found under {CHUNKS_DIR}/<PERSON>/")
        return

    print(f"Found {len(chunk_files)} chunks. Extracting features...\n")

    rows = []
    skipped = 0
    for i, wav_path in enumerate(chunk_files, 1):
        fname  = Path(wav_path).name
        person = person_from_path(wav_path)
        label  = label_from_filename(fname)

        if label is None:
            skipped += 1
            if skipped <= 5:
                print(f"  [skip] no label keyword in: {fname}")
            continue

        feats = extract_features(wav_path)
        if feats is None:
            skipped += 1
            print(f"  [skip] empty/unreadable audio: {fname}")
            continue

        row = {"file": fname, "person": person, "label": label}
        row.update(feats)
        rows.append(row)

        if i % 25 == 0 or i == len(chunk_files):
            print(f"  processed {i}/{len(chunk_files)}")

    if not rows:
        print("\n[!] No chunks could be labelled. Check your filenames contain "
              "keywords like 'focused', 'talking', 'passive', etc.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'=' * 64}")
    print(f"Done. Wrote {len(df)} rows to {OUTPUT_CSV}")
    print(f"  Skipped: {skipped}")
    print(f"\n  Label balance:")
    for lab, cnt in df["label"].value_counts().items():
        print(f"    {lab:12} {cnt}")
    print(f"\n  Chunks per person:")
    for person, cnt in df["person"].value_counts().items():
        print(f"    {person:16} {cnt}")
    n_features = len([c for c in df.columns if c not in ("file", "person", "label")])
    print(f"\n  Feature columns: {n_features}")
    print("=" * 64)


if __name__ == "__main__":
    main()