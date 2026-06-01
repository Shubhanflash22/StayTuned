"""
hyperparameter_tuning.py
========================
Hyperparameter search over audio/video fusion weights and decision thresholds
for the multimodal attention detector.

HOW IT WORKS
------------
1. Runs the full video-processing pipeline ONCE per video to collect the raw
   per-interval (s_video, s_audio) probability scores.
2. Sweeps all (w_video, w_audio, threshold) combinations without re-running
   the expensive video/audio feature extraction.
3. Compares every combination against the ground truth and records metrics.
4. Writes a ranked Excel report and prints the single best combo.

"""

import os
import sys
import math
import json
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    confusion_matrix,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit these paths / settings as needed
# ─────────────────────────────────────────────────────────────────────────────

VIDEOS_FOLDER = r"C:\Users\shubh\Desktop\Data for 228 proj\Videos"

GROUND_TRUTH_XLSX = (
    r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD"
    r"\Y1Q3\ECE 228 - Machine Learning for Physical Applications"
    r"\Project\Codes\Combined\Ground truth.xlsx"
)

# Output Excel file for the full results table
OUTPUT_EXCEL = (
    r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD"
    r"\Y1Q3\ECE 228 - Machine Learning for Physical Applications"
    r"\Project\Codes\Combined\hyperparameter_results.xlsx"
)

# Weight sweep: from 0.0 to 1.0 in steps of 0.05
WEIGHT_STEP  = 0.01

# Threshold sweep: from 0.0 to 1.0 in steps of 0.05
THRESHOLD_STEP = 0.01

# Primary metric used to rank combos  (options: "f1_macro", "accuracy",
#  "f1_attentive", "f1_distracted", "recall_attentive", "precision_attentive")
PRIMARY_METRIC = "f1_macro"

# ─────────────────────────────────────────────────────────────────────────────
# BOILERPLATE — silence TF / MediaPipe noise
# ─────────────────────────────────────────────────────────────────────────────

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

# Add Conda ffmpeg to PATH (same as main script)
for _p in [
    r"C:\Users\shubh\anaconda3\envs\datascience_CV\Library\bin",
    r"C:\Users\shubh\anaconda3\envs\robotics\Library\bin",
    r"C:\Users\shubh\anaconda3\Library\bin",
]:
    if os.path.isdir(_p):
        os.environ["PATH"] = _p + os.pathsep + os.environ["PATH"]
        break

# ─────────────────────────────────────────────────────────────────────────────
# IMPORT THE DETECTOR  (must be in the same folder or on sys.path)
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from multimodal_attention_detector import MultimodalAttentionDetector, VIDEO_EXTENSIONS
except ImportError as e:
    print(f"[!] Cannot import multimodal_attention_detector: {e}")
    print("    Make sure this script is in the same folder as multimodal_attention_detector.py")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# GROUND-TRUTH HELPERS  (adapted from validate_predictions.py)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_label(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in ("yes", "y", "attention", "paying attention", "attentive",
             "1", "1.0", "true", "focused"):
        return 1
    if s in ("no", "n", "no attention", "distracted",
             "0", "0.0", "false", "inattentive", "disengaged"):
        return 0
    try:
        return 1 if float(s) >= 0.5 else 0
    except ValueError:
        return None


def normalize_time(val):
    import re
    if pd.isna(val):
        return ""
    s = re.sub(r"\s*\(\d+\.?\d*s?\)", "", str(val).strip(), flags=re.IGNORECASE)

    def to_sec(tok):
        tok = tok.strip().lower().rstrip("s")
        if ":" in tok:
            m, sc = tok.split(":")
            return int(m) * 60 + int(sc)
        try:
            return int(float(tok))
        except ValueError:
            return None

    parts = re.split(r"\s*-\s*", s)
    if len(parts) == 2:
        a, b = to_sec(parts[0]), to_sec(parts[1])
        if a is not None and b is not None:
            return f"{a}-{b}"
    return s.strip().lower()


def find_column(df, keywords):
    for col in df.columns:
        if any(k in str(col).lower() for k in keywords):
            return col
    return None


def load_ground_truth(path):
    df = pd.read_excel(path)
    fc = find_column(df, ["name", "file", "video", "clip"])
    tc = find_column(df, ["interval", "time", "second", "range"])
    lc = find_column(df, ["status", "attention", "label", "state", "truth", "ground"])
    if not (fc and tc and lc):
        raise ValueError(f"Could not identify required columns in ground truth: {df.columns.tolist()}")
    return pd.DataFrame({
        "file": df[fc].apply(lambda x: os.path.splitext(os.path.basename(str(x).strip().lower()))[0]),
        "time": df[tc].apply(normalize_time),
        "true": df[lc].apply(normalize_label),
    }).dropna()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Extract raw scores from every video  (runs once)
# ─────────────────────────────────────────────────────────────────────────────

def collect_raw_scores(videos_folder: str) -> pd.DataFrame:
    """
    Process every video in *videos_folder* using the detector and return a
    DataFrame with columns:
        file, time, s_video, s_audio_available, s_audio
    where s_audio_available indicates whether an audio score was produced.
    """
    folder = Path(videos_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Videos folder not found: {folder}")

    video_files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not video_files:
        raise FileNotFoundError(f"No video files found in: {folder}")

    print(f"\n{'='*60}")
    print(f" PHASE 1 — Feature extraction ({len(video_files)} video(s))")
    print(f"{'='*60}")

    detector = MultimodalAttentionDetector()

    all_rows = []
    for vf in video_files:
        print(f"\n  Processing: {vf.name}")
        rows = detector.run_recorded_video(video_path=str(vf), output_excel_path=None)
        if not rows:
            print(f"  [!] No results for {vf.name} — skipping.")
            continue
        for r in rows:
            s_audio = r.get("_audio_prob", np.nan)
            all_rows.append({
                "file": r["Name"].lower(),
                "time": normalize_time(r["Interval"]),
                "s_video": float(r["_video_prob"]),
                "s_audio": float(s_audio) if not (isinstance(s_audio, float) and math.isnan(s_audio)) else np.nan,
                "audio_available": not (isinstance(s_audio, float) and math.isnan(s_audio)),
            })

    if not all_rows:
        raise RuntimeError("No interval data was collected from any video.")

    df = pd.DataFrame(all_rows)
    print(f"\n  [✓] Collected {len(df)} intervals across {df['file'].nunique()} video(s).")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Sweep weights × thresholds and evaluate
# ─────────────────────────────────────────────────────────────────────────────

def round2(x):
    return round(float(x), 2)


def build_weight_pairs(step=0.05):
    """Return list of (w_video, w_audio) tuples that sum to 1.0."""
    pairs = []
    n = round(1.0 / step)
    for i in range(n + 1):
        wv = round2(i * step)
        wa = round2(1.0 - wv)
        pairs.append((wv, wa))
    return pairs


def build_thresholds(step=0.05):
    n = round(1.0 / step)
    return [round2(i * step) for i in range(n + 1)]


def sweep(raw_df: pd.DataFrame, gt_df: pd.DataFrame,
          weight_step=0.05, threshold_step=0.05) -> pd.DataFrame:
    """
    For every (w_video, w_audio, threshold) combination compute classification
    metrics against ground truth and return a DataFrame of results.
    """
    # Merge raw scores with ground truth on (file, time)
    merged = pd.merge(raw_df, gt_df, on=["file", "time"], how="inner")
    if merged.empty:
        raise RuntimeError(
            "No matching (file, time) pairs between raw scores and ground truth.\n"
            "Check that the video file names match the 'Name' column in ground truth."
        )
    print(f"\n  [✓] Aligned {len(merged)} intervals with ground truth.")

    y_true = merged["true"].astype(int).values
    s_video = merged["s_video"].values
    s_audio = merged["s_audio"].values
    audio_ok = merged["audio_available"].values  # bool array

    weight_pairs = build_weight_pairs(weight_step)
    thresholds   = build_thresholds(threshold_step)
    total_combos = len(weight_pairs) * len(thresholds)

    print(f"\n{'='*60}")
    print(f" PHASE 2 — Hyperparameter sweep ({total_combos} combinations)")
    print(f"{'='*60}\n")

    results = []
    for combo_idx, ((wv, wa), thr) in enumerate(
            itertools.product(weight_pairs, thresholds), start=1):

        # Compute fused score per interval
        fused = np.where(
            audio_ok,
            wv * s_video + wa * s_audio,   # multimodal where audio available
            s_video,                         # video-only fallback
        )

        y_pred = (fused >= thr).astype(int)

        acc        = accuracy_score(y_true, y_pred)
        f1_macro   = f1_score(y_true, y_pred, average="macro",   zero_division=0)
        f1_att     = f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)
        f1_dis     = f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
        prec_att   = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec_att    = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        prec_dis   = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        rec_dis    = recall_score(y_true, y_pred, pos_label=0, zero_division=0)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        results.append({
            "w_video":           wv,
            "w_audio":           wa,
            "threshold":         thr,
            "accuracy":          round(acc,      4),
            "f1_macro":          round(f1_macro, 4),
            "f1_attentive":      round(f1_att,   4),
            "f1_distracted":     round(f1_dis,   4),
            "precision_att":     round(prec_att, 4),
            "recall_att":        round(rec_att,  4),
            "precision_dis":     round(prec_dis, 4),
            "recall_dis":        round(rec_dis,  4),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        })

        if combo_idx % 100 == 0 or combo_idx == total_combos:
            print(f"  Completed {combo_idx}/{total_combos} combinations ...", end="\r")

    print()  # newline after \r progress
    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Write Excel report
# ─────────────────────────────────────────────────────────────────────────────

def write_results(results_df: pd.DataFrame, output_path: str, primary_metric: str):
    """
    Write two sheets to the output Excel:
      'All Results'  — full sorted table
      'Top 20'       — top 20 combos by primary_metric
    """
    results_sorted = results_df.sort_values(primary_metric, ascending=False).reset_index(drop=True)
    results_sorted.insert(0, "Rank", results_sorted.index + 1)

    top20 = results_sorted.head(20).copy()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        results_sorted.to_excel(writer, sheet_name="All Results", index=False)
        top20.to_excel(writer, sheet_name="Top 20", index=False)

        # Auto-size columns (best effort)
        for sheet_name, df_sheet in [("All Results", results_sorted), ("Top 20", top20)]:
            ws = writer.sheets[sheet_name]
            for col_cells in ws.columns:
                max_len = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in col_cells
                )
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 3, 25)

    print(f"\n[✓] Results written to: {output_path}")
    print(f"    Sheets: 'All Results' ({len(results_sorted)} rows)  |  'Top 20'")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  MULTIMODAL ATTENTION — HYPERPARAMETER TUNING")
    print("=" * 60)
    print(f"  Videos folder  : {VIDEOS_FOLDER}")
    print(f"  Ground truth   : {GROUND_TRUTH_XLSX}")
    print(f"  Output Excel   : {OUTPUT_EXCEL}")
    print(f"  Weight step    : {WEIGHT_STEP}  "
          f"({round(1/WEIGHT_STEP)+1} weight pairs)")
    print(f"  Threshold step : {THRESHOLD_STEP}  "
          f"({round(1/THRESHOLD_STEP)+1} thresholds)")
    print(f"  Primary metric : {PRIMARY_METRIC}")
    print("=" * 60)

    # ── 1. Load ground truth ─────────────────────────────────────────────────
    if not os.path.exists(GROUND_TRUTH_XLSX):
        print(f"[!] Ground truth file not found: {GROUND_TRUTH_XLSX}")
        return
    gt_df = load_ground_truth(GROUND_TRUTH_XLSX)
    print(f"\n[✓] Ground truth loaded: {len(gt_df)} labelled intervals.")

    # ── 2. Extract raw video + audio scores (once per video) ─────────────────
    raw_df = collect_raw_scores(VIDEOS_FOLDER)

    # ── 3. Sweep all hyperparameter combos ───────────────────────────────────
    results_df = sweep(
        raw_df, gt_df,
        weight_step=WEIGHT_STEP,
        threshold_step=THRESHOLD_STEP,
    )

    # ── 4. Write Excel report ────────────────────────────────────────────────
    write_results(results_df, OUTPUT_EXCEL, PRIMARY_METRIC)

    # ── 5. Print the best combo ──────────────────────────────────────────────
    best = results_df.sort_values(PRIMARY_METRIC, ascending=False).iloc[0]

    print("\n" + "=" * 60)
    print("  BEST HYPERPARAMETER COMBINATION")
    print("=" * 60)
    print(f"  w_video    = {best['w_video']:.2f}")
    print(f"  w_audio    = {best['w_audio']:.2f}")
    print(f"  threshold  = {best['threshold']:.2f}")
    print("-" * 60)
    print(f"  Accuracy          : {best['accuracy']:.4f}  ({best['accuracy']*100:.2f}%)")
    print(f"  F1 Macro          : {best['f1_macro']:.4f}")
    print(f"  F1 Attentive      : {best['f1_attentive']:.4f}")
    print(f"  F1 Distracted     : {best['f1_distracted']:.4f}")
    print(f"  Precision (Att.)  : {best['precision_att']:.4f}")
    print(f"  Recall    (Att.)  : {best['recall_att']:.4f}")
    print(f"  Precision (Dis.)  : {best['precision_dis']:.4f}")
    print(f"  Recall    (Dis.)  : {best['recall_dis']:.4f}")
    print(f"  TP={best['TP']}  TN={best['TN']}  FP={best['FP']}  FN={best['FN']}")
    print("=" * 60)
    print(f"\n  → To use these settings, update multimodal_attention_detector.py:")
    print(f"      dec_threshold = {best['threshold']:.2f}     (line ~552)")
    print(f"      s_fused = {best['w_video']:.2f} * s_video + {best['w_audio']:.2f} * s_audio   (line ~558)")
    print()

    # Also show the top-5 for awareness
    top5 = results_df.sort_values(PRIMARY_METRIC, ascending=False).head(5)
    print("  Top 5 combinations:")
    print(f"  {'w_video':>8} {'w_audio':>8} {'threshold':>10} {PRIMARY_METRIC:>12}")
    print("  " + "-" * 44)
    for _, row in top5.iterrows():
        print(f"  {row['w_video']:>8.2f} {row['w_audio']:>8.2f} "
              f"{row['threshold']:>10.2f} {row[PRIMARY_METRIC]:>12.4f}")
    print()


if __name__ == "__main__":
    main()