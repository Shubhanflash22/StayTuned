# ============================================================
# STEP 5 — DRIVER ATTENTION CLASSIFICATION (BiLSTM)
# ============================================================
#
# DESIGN PHILOSOPHY:
#   Ground truth is derived from the 4 DAiSEE labels (Boredom, Engagement,
#   Confusion, Frustration) using a fixed weighted formula → binary Attention.
#   Those 4 labels are then DROPPED. The model learns to predict Attention
#   purely from the 10 visual/facial features that a live camera would produce.
#
# FEATURES (10):
#   EAR, MAR, Gaze_H, Gaze_V, BlinkRate, YawnRate,
#   Yaw, Pitch, Roll, YawVelocity
#
# NOT USED AS FEATURES:
#   Boredom, Engagement, Confusion, Frustration  → ground truth only
#   AttentionScore                                → geometric proxy, dropped
#
# ============================================================

import numpy as np
import pandas as pd
import os
import sys
import json
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve
)

import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers
import tensorflow.keras.backend as K

# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR  = "results_attention"
TRAIN_DIR   = os.path.join(OUTPUT_DIR, "train")
VAL_DIR     = os.path.join(OUTPUT_DIR, "val")
TEST_DIR    = os.path.join(OUTPUT_DIR, "test")
LOG_FILE    = os.path.join(OUTPUT_DIR, "console_output.log")

for d in [OUTPUT_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# LOGGING — mirrors everything to both console and log file
# ============================================================

class TeeLogger:
    """Writes simultaneously to stdout and a log file."""
    def __init__(self, filepath):
        self.terminal = sys.__stdout__
        self.log      = open(filepath, "w", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = TeeLogger(LOG_FILE)
sys.stderr = sys.stdout          # capture warnings / TF messages too

# ============================================================
# CONFIG
# ============================================================

TRAIN_FILE = "daisee_features_train.parquet"
VAL_FILE   = "daisee_features_validation.parquet"
TEST_FILE  = "daisee_features_test.parquet"

FPS         = 30
WINDOW_SIZE = 10       # seconds; one step = 1 second of frames averaged

# 10 visual features — exactly what a live camera pipeline would produce
FEATURE_COLUMNS = [
    "EAR", "MAR", "Gaze_H", "Gaze_V",
    "BlinkRate", "YawnRate",
    "Yaw", "Pitch", "Roll", "YawVelocity"
]

# ============================================================
# GROUND TRUTH FORMULA
#   score ∈ [0, 3].  Threshold 1.8 → binary Attention label.
#   Tweak LABEL_THRESHOLD to adjust class balance.
# ============================================================

LABEL_THRESHOLD = 1.8

def compute_attention_label(row):
    score = (
        0.40 * row["Engagement"]          +
        0.30 * (3 - row["Boredom"])       +
        0.15 * (3 - row["Confusion"])     +
        0.15 * (3 - row["Frustration"])
    )
    return 1 if score >= LABEL_THRESHOLD else 0

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train_df = pd.read_parquet(TRAIN_FILE)
val_df   = pd.read_parquet(VAL_FILE)
test_df  = pd.read_parquet(TEST_FILE)

print(f"  Train rows : {len(train_df):,}")
print(f"  Val rows   : {len(val_df):,}")
print(f"  Test rows  : {len(test_df):,}")

# ============================================================
# GROUND TRUTH + DERIVED RATES
# ============================================================

print("\nComputing ground-truth labels …")

for df in [train_df, val_df, test_df]:
    df["Attention"] = df.apply(compute_attention_label, axis=1)
    df["TimeSec"]   = df["frame"] / FPS
    df["BlinkRate"] = df["BlinkCount"] / (df["TimeSec"] + 1e-6)
    df["YawnRate"]  = df["YawnCount"]  / (df["TimeSec"] + 1e-6)

for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    pos = df["Attention"].mean()
    print(f"  {name}: {pos*100:.1f}% attentive (label=1)")

# ============================================================
# DROP LABEL COLUMNS — model never sees them
# ============================================================

DROP_COLS = ["Boredom", "Engagement", "Confusion", "Frustration", "AttentionScore"]

for df in [train_df, val_df, test_df]:
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

print("\nDropped ground-truth + geometric proxy columns.")
print("Model features:", FEATURE_COLUMNS)

# ============================================================
# SMOOTHING (reduce high-frequency frame noise)
# ============================================================

SMOOTH_COLS = ["EAR", "MAR", "Gaze_H", "Gaze_V",
               "Yaw", "Pitch", "Roll", "YawVelocity"]

def smooth(df):
    for c in SMOOTH_COLS:
        if c in df.columns:
            df[c] = df.groupby("ClipID")[c].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
            )
    return df

print("\nSmoothing features …")
train_df = smooth(train_df)
val_df   = smooth(val_df)
test_df  = smooth(test_df)

# ============================================================
# SEQUENCE BUILDING
#   One sample per clip = WINDOW_SIZE steps.
#   Each step = mean of all frames in that 1-second interval.
#   Label = clip-level majority vote (or first frame — consistent either way).
# ============================================================

def build_sequences(df):
    X, y, clip_ids = [], [], []

    for clip_id, g in df.groupby("ClipID"):
        g = g.sort_values("frame")

        seq = []
        for i in range(WINDOW_SIZE):
            window = g.iloc[i * FPS : (i + 1) * FPS]
            feat   = (window[FEATURE_COLUMNS].mean().fillna(0).tolist()
                      if len(window) > 0 else [0.0] * len(FEATURE_COLUMNS))
            seq.append(feat)

        X.append(seq)
        # Majority-vote label across the clip
        y.append(int(g["Attention"].mode()[0]))
        clip_ids.append(clip_id)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), clip_ids

print("\nBuilding sequences …")
X_train, y_train, ids_train = build_sequences(train_df)
X_val,   y_val,   ids_val   = build_sequences(val_df)
X_test,  y_test,  ids_test  = build_sequences(test_df)

T, F = X_train.shape[1], X_train.shape[2]   # T=timesteps, F=features

print(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
print(f"  X_val   : {X_val.shape}   y_val   : {y_val.shape}")
print(f"  X_test  : {X_test.shape}   y_test  : {y_test.shape}")

# ============================================================
# NORMALIZATION
# ============================================================

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(-1, T, F)
X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(-1, T, F)
X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(-1, T, F)

# ============================================================
# CLASS WEIGHTS
# ============================================================

cw = compute_class_weight(class_weight="balanced",
                          classes=np.array([0, 1]), y=y_train)
class_weights = {0: float(cw[0]), 1: float(cw[1])}
print(f"\nClass weights: {class_weights}")

# ============================================================
# MODEL — Bidirectional LSTM
#
# Why BiLSTM?
#   Temporal facial data benefits from both forward and backward
#   context within a clip window. BiLSTM captures both directions
#   with manageable parameter count, outperforming vanilla LSTM
#   and pure Transformer on short (10-step) sequences.
#   A Transformer would be preferred for longer sequences (>50 steps).
# ============================================================

print("\n" + "=" * 60)
print("BUILDING MODEL")
print("=" * 60)

inputs = layers.Input(shape=(T, F), name="input")

# ── Projection ──────────────────────────────────────────────
x = layers.Dense(32, activation="relu", name="proj")(inputs)
x = layers.LayerNormalization()(x)

# ── Bidirectional LSTM stack ─────────────────────────────────
x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4)),
        name="bilstm_1")(x)
x = layers.Dropout(0.3)(x)

x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=False,
                    kernel_regularizer=regularizers.l2(1e-4)),
        name="bilstm_2")(x)
x = layers.Dropout(0.3)(x)

# ── Classifier head ──────────────────────────────────────────
x = layers.Dense(32, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

model = Model(inputs, outputs, name="BiLSTM_Attention")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss="binary_crossentropy",
    metrics=["accuracy",
             tf.keras.metrics.AUC(name="auc"),
             tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall")]
)
model.summary()

# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 60)
print("TRAINING")
print("=" * 60)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", patience=8,
        restore_best_weights=True, mode="max"),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "best_model.keras"),
        monitor="val_auc", save_best_only=True, mode="max")
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ── Training curves ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"],     label="train")
axes[0].plot(history.history["val_loss"], label="val")
axes[0].set_title("Loss"); axes[0].legend()

axes[1].plot(history.history["auc"],     label="train")
axes[1].plot(history.history["val_auc"], label="val")
axes[1].set_title("AUC"); axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()

# ============================================================
# THRESHOLD TUNING (Youden's J on validation set)
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD TUNING")
print("=" * 60)

val_probs  = model.predict(X_val, verbose=0).flatten()
fpr, tpr, thresholds = roc_curve(y_val, val_probs)
j_scores   = tpr - fpr
best_idx   = int(np.argmax(j_scores))
best_t     = float(thresholds[best_idx])
val_auc    = auc(fpr, tpr)

print(f"  Best threshold (Youden's J) : {best_t:.4f}")
print(f"  Validation ROC-AUC          : {val_auc:.4f}")

# ── ROC curve ────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {val_auc:.3f}")
plt.scatter(fpr[best_idx], tpr[best_idx],
            color="red", zorder=5, label=f"Threshold = {best_t:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Validation ROC Curve")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
plt.close()

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(X, y, clip_ids, name, out_dir):
    print(f"\n{'='*60}")
    print(f"EVALUATION — {name.upper()}")
    print(f"{'='*60}")

    probs = model.predict(X, verbose=0).flatten()
    preds = (probs > best_t).astype(int)

    acc  = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec  = recall_score(y, preds,    zero_division=0)
    f1   = f1_score(y, preds,        zero_division=0)
    cm   = confusion_matrix(y, preds)

    # ROC-AUC for this split
    if len(np.unique(y)) > 1:
        fpr_s, tpr_s, _ = roc_curve(y, probs)
        split_auc = auc(fpr_s, tpr_s)
    else:
        split_auc = float("nan")

    print(f"  Samples    : {len(y)}")
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}")
    print(f"  F1         : {f1:.4f}")
    print(f"  ROC-AUC    : {split_auc:.4f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n{classification_report(y, preds, target_names=['Not Attentive','Attentive'])}")

    # ── Per-clip predictions CSV ──────────────────────────────
    pd.DataFrame({
        "ClipID": clip_ids,
        "y_true": y,
        "y_pred": preds,
        "prob":   probs
    }).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    # ── Metrics JSON ─────────────────────────────────────────
    metrics = {
        "split":      name,
        "n_samples":  int(len(y)),
        "threshold":  float(best_t),
        "accuracy":   float(acc),
        "precision":  float(prec),
        "recall":     float(rec),
        "f1":         float(f1),
        "roc_auc":    float(split_auc),
        "confusion_matrix": cm.tolist()
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=4)

    # ── Confusion matrix plot ─────────────────────────────────
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Attentive", "Attentive"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ── Precision-Recall curve ────────────────────────────────
    if len(np.unique(y)) > 1:
        p_curve, r_curve, _ = precision_recall_curve(y, probs)
        plt.figure(figsize=(6, 5))
        plt.plot(r_curve, p_curve)
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"PR Curve — {name}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=150)
        plt.close()

    return metrics

# ============================================================
# RUN EVALUATION ON ALL THREE SPLITS
# ============================================================

metrics_train = evaluate(X_train, y_train, ids_train, "Train", TRAIN_DIR)
metrics_val   = evaluate(X_val,   y_val,   ids_val,   "Val",   VAL_DIR)
metrics_test  = evaluate(X_test,  y_test,  ids_test,  "Test",  TEST_DIR)

# ── Combined summary ─────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
summary_rows = []
for m in [metrics_train, metrics_val, metrics_test]:
    summary_rows.append({
        "Split":     m["split"],
        "Accuracy":  f"{m['accuracy']:.4f}",
        "Precision": f"{m['precision']:.4f}",
        "Recall":    f"{m['recall']:.4f}",
        "F1":        f"{m['f1']:.4f}",
        "ROC-AUC":   f"{m['roc_auc']:.4f}",
    })
summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)

# ============================================================
# SAVE MODEL + SCALER CONFIG
# ============================================================

model_path = os.path.join(OUTPUT_DIR, "bilstm_attention.keras")
model.save(model_path)
print(f"\nModel saved → {model_path}")

# Save scaler params for live inference
scaler_params = {
    "mean":  scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "feature_columns": FEATURE_COLUMNS,
    "window_size": WINDOW_SIZE,
    "fps": FPS,
    "label_threshold": LABEL_THRESHOLD,
    "decision_threshold": float(best_t)
}
with open(os.path.join(OUTPUT_DIR, "scaler_params.json"), "w") as fp:
    json.dump(scaler_params, fp, indent=4)

print(f"Scaler params → {OUTPUT_DIR}/scaler_params.json")
print("\nDONE")