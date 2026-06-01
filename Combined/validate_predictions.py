import os
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def normalize_label(val):
    """Normalize label values into binary 1 (attentive) or 0 (distracted)."""
    if pd.isna(val):
        return None
    val_str = str(val).strip().lower()
    
    # Ground-truth style: Yes / No
    if val_str in ("yes", "y"):
        return 1
    if val_str in ("no", "n"):
        return 0
    
    # Legacy style: attention / no attention
    if val_str in ("attention", "paying attention", "attentive", "1", "1.0", "true", "focused", "Yes"):
        return 1
    if val_str in ("no attention", "distracted", "0", "0.0", "false", "inattentive", "disengaged", "No"):
        return 0
    
    # Try parsing as float thresholding
    try:
        fval = float(val_str)
        return 1 if fval >= 0.5 else 0
    except ValueError:
        pass
    
    return None

def normalize_time(val):
    """Normalize time intervals to a canonical 'START_SEC-END_SEC' key.

    Handles multiple formats:
      - Legacy seconds style  : "0s - 5s", "30s - 35s"
      - New MM:SS style       : "00:00 - 00:05", "02:05 - 02:08"
      - Partial-window suffix : "02:05 - 02:08 (3.0s)"
    All formats are reduced to an integer-seconds pair, e.g. "0-5", "30-35".
    This ensures ground-truth and generated files match regardless of format.
    """
    import re
    if pd.isna(val):
        return ""
    val_str = str(val).strip()

    # Strip optional partial-duration suffix like " (3.0s)"
    val_str = re.sub(r"\s*\(\d+\.?\d*s?\)", "", val_str, flags=re.IGNORECASE)

    def to_seconds(token):
        """Convert 'MM:SS' or plain seconds string to integer seconds."""
        token = token.strip().lower().rstrip("s")
        if ":" in token:
            parts = token.split(":")
            return int(parts[0]) * 60 + int(parts[1])
        try:
            return int(float(token))
        except ValueError:
            return None

    # Split on '-' surrounded by optional spaces (works for both styles)
    parts = re.split(r"\s*-\s*", val_str)
    if len(parts) == 2:
        s = to_seconds(parts[0])
        e = to_seconds(parts[1])
        if s is not None and e is not None:
            return f"{s}-{e}"

    # Fallback: return stripped string
    return val_str.strip().lower()

def find_column(df, keywords):
    """Search for a column that matches a set of case-insensitive keywords."""
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in keywords):
            return col
    return None

def main():
    generated_path = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\attention_report.xlsx"

    gt_path = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\Ground truth.xlsx"

    if not os.path.exists(generated_path):
        print(f"[!] Generated predictions file not found: {generated_path}")
        return

    if not os.path.exists(gt_path):
        print(f"[!] Ground truth file not found: {gt_path}")
        return

    print("=" * 64)
    print("ATTENTION PREDICTIONS VALIDATION")
    print("=" * 64)
    print(f"Generated File   : {generated_path}")
    print(f"Ground Truth File: {gt_path}\n")

    try:
        df_gen = pd.read_excel(generated_path)
        df_gt = pd.read_excel(gt_path)
    except Exception as e:
        print(f"[!] Error loading Excel files: {e}")
        return

    # Find columns dynamically
    file_keywords  = ["name", "file", "video", "clip"]
    time_keywords  = ["interval", "time", "second", "range"]
    label_keywords = ["status", "attention", "label", "state", "truth", "ground"]

    col_gen_file  = find_column(df_gen, file_keywords)
    col_gen_time  = find_column(df_gen, time_keywords)
    col_gen_label = find_column(df_gen, label_keywords)

    col_gt_file  = find_column(df_gt, file_keywords)
    col_gt_time  = find_column(df_gt, time_keywords)
    col_gt_label = find_column(df_gt, label_keywords)

    if not (col_gen_file and col_gen_time and col_gen_label):
        print("[!] Generated columns mapping failed.")
        return

    if not (col_gt_file and col_gt_time and col_gt_label):
        print("[!] Ground truth columns mapping failed.")
        return

    df_gen_clean = pd.DataFrame({
        "file": df_gen[col_gen_file].apply(lambda x: os.path.basename(str(x).strip().lower())),
        "time": df_gen[col_gen_time].apply(normalize_time),
        "pred": df_gen[col_gen_label].apply(normalize_label)
    }).dropna()

    df_gt_clean = pd.DataFrame({
        "file": df_gt[col_gt_file].apply(lambda x: os.path.basename(str(x).strip().lower())),
        "time": df_gt[col_gt_time].apply(normalize_time),
        "true": df_gt[col_gt_label].apply(normalize_label)
    }).dropna()

    merged = pd.merge(df_gen_clean, df_gt_clean, on=["file", "time"], how="inner")

    if merged.empty:
        print("[!] No matching (file, time) pairs found.")
        return

    print(f"Successfully aligned {len(merged)} intervals.\n")

    y_true = merged["true"].astype(int).values
    y_pred = merged["pred"].astype(int).values

    acc = accuracy_score(y_true, y_pred)
    prec_att = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_att = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_att = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    prec_dist = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec_dist = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1_dist = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    print("-" * 48)
    print(f"{'Metric':25s} | {'Attentive (1)':15s} | {'Distracted (0)':15s}")
    print("-" * 48)
    print(f"{'Precision':25s} | {prec_att:13.4f}   | {prec_dist:13.4f}")
    print(f"{'Recall':25s} | {rec_att:13.4f}   | {rec_dist:13.4f}")
    print(f"{'F1-score':25s} | {f1_att:13.4f}   | {f1_dist:13.4f}")
    print("-" * 48)
    print(f"Overall Accuracy: {acc:.4%}\n")

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Distracted (0)", "Attentive (1)"]))
    
if __name__ == "__main__":
    main()