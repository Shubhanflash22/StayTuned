# ============================================================
# STEP 5 — DRIVER ATTENTION ESTIMATION (BiLSTM REGRESSION)
# ============================================================
#
# ARCHITECTURE CHANGE (v5)
# ------------------------
# REMOVED: score → binary label threshold → classification
# ADDED:   continuous attention score regression
#
# Pipeline is now:
#   DAiSEE labels → weighted formula → CONTINUOUS SCORE
#                                   ↓
#                           BiLSTM REGRESSION MODEL
#                                   ↓
#                        predicted attention score
#                                   ↓
#            threshold applied ONLY at inference time
#
# Benefits:
#   ✔ No class imbalance — regression has no concept of classes
#   ✔ No train/val label-distribution mismatch
#   ✔ No arbitrary fixed threshold baked into training
#   ✔ Threshold is now tunable / per-user adaptable at inference
#   ✔ Model learns smooth attention dynamics instead of hard binary jumps
#
# KEPT UNCHANGED
#   • Kalman filter smoothing for Yaw/Pitch/Roll/YawVelocity
#   • Δ-features (dEAR, dMAR, dYaw, dPitch, dRoll)
#   • Sliding-window sequence construction (mean+std per step → 30 features)
#   • BiLSTM architecture
#   • StandardScaler normalisation
#   • Clip-level aggregation (applied on predicted scores, not probabilities)
#
# CHANGED
#   • compute_attention_score() returns float ∈ [0, 3]  (no threshold)
#   • Output layer: linear activation (no sigmoid)
#   • Loss: Huber loss  (robust to annotation noise; falls back to MSE near 0)
#   • Metrics: MAE, Pearson correlation
#   • Early stopping monitors val_mae
#   • Inference: score > INFERENCE_THRESHOLD → attentive (default tunable)
# ============================================================

import math
import numpy as np
import pandas as pd
import os
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, mean_absolute_error, mean_squared_error
)
from scipy.stats import pearsonr

import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers
import tensorflow.keras.backend as K

# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR = "results_attention_v3"
TRAIN_DIR  = os.path.join(OUTPUT_DIR, "train")
VAL_DIR    = os.path.join(OUTPUT_DIR, "val")
TEST_DIR   = os.path.join(OUTPUT_DIR, "test")
LOG_FILE   = os.path.join(OUTPUT_DIR, "console_output.log")

for d in [OUTPUT_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# TEE LOGGER
# ============================================================

class TeeLogger:
    def __init__(self, filepath):
        self.terminal = sys.__stdout__
        self.log      = open(filepath, "w", buffering=1)

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = TeeLogger(LOG_FILE)
sys.stderr = sys.stdout

# ============================================================
# CONFIG
# ============================================================

TRAIN_FILE = "daisee_features_train.parquet"
VAL_FILE   = "daisee_features_validation.parquet"
TEST_FILE  = "daisee_features_test.parquet"

FPS = 30

# ── Sequence parameters (unchanged) ─────────────────────────
WINDOW_FRAMES  = 10 * FPS          # 300 frames
STEP_FRAMES    = FPS               # 1-frame averaged per timestep
N_TIMESTEPS    = WINDOW_FRAMES // STEP_FRAMES   # 10

TRAIN_STRIDE   = 5
EVAL_STRIDE    = 15

# ── Feature columns (unchanged) ──────────────────────────────
BASE_FEATURES = [
    "EAR", "MAR", "Gaze_H", "Gaze_V",
    "BlinkRate", "YawnRate",
    "Yaw", "Pitch", "Roll", "YawVelocity"
]
DELTA_FEATURES  = ["dEAR", "dMAR", "dYaw", "dPitch", "dRoll"]
FEATURE_COLUMNS = BASE_FEATURES + DELTA_FEATURES   # 15 cols
N_FEATURES      = len(FEATURE_COLUMNS) * 2         # 30 (mean + std per timestep)

# ── Regression target range ───────────────────────────────────
#   Engagement ∈ [0,3],  Boredom ∈ [0,3]
#   score = Engagement + (3 - Boredom)  →  ∈ [0, 6]
#
#   (Same formula already used; just DO NOT threshold it.)
SCORE_MIN = 0.0
SCORE_MAX = 6.0

# ── Inference threshold — applied ONLY at evaluation/deployment ─
#   Default is the midpoint of the score range; tune per-user post-training.
INFERENCE_THRESHOLD = 3.0   # score > 3.0 → attentive

# ── Training hyperparameters ──────────────────────────────────
HUBER_DELTA   = 0.5         # Huber loss transition point
EPOCHS        = 80
BATCH_SIZE    = 64
LEARNING_RATE = 3e-4

# ============================================================
# EULER KALMAN FILTER  (unchanged from v4)
# ============================================================

from collections import deque

class EulerKalman:
    def __init__(self, process_noise: float = 1e-3, measure_noise: float = 0.1):
        dt = 1.0
        self.F = np.array([
            [1, 0, 0, dt,  0,  0],
            [0, 1, 0,  0, dt,  0],
            [0, 0, 1,  0,  0, dt],
            [0, 0, 0,  1,  0,  0],
            [0, 0, 0,  0,  1,  0],
            [0, 0, 0,  0,  0,  1],
        ], dtype=np.float64)
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.Q = np.eye(6, dtype=np.float64) * process_noise
        self.R = np.eye(3, dtype=np.float64) * measure_noise
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self._initialised = False

    def update(self, yaw: float, pitch: float, roll: float):
        z = np.array([[yaw], [pitch], [roll]], dtype=np.float64)
        if not self._initialised:
            self.x[:3] = z
            self._initialised = True
            return yaw, pitch, roll, 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return (
            float(self.x[0]),
            float(self.x[1]),
            float(self.x[2]),
            float(self.x[3]),
        )


KALMAN_PROCESS_NOISE  = 1e-3
KALMAN_MEASURE_NOISE  = 0.1
KALMAN_VELOCITY_WINDOW = 5


def apply_kalman_to_clip(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("frame").copy()
    kf    = EulerKalman(
        process_noise=KALMAN_PROCESS_NOISE,
        measure_noise=KALMAN_MEASURE_NOISE,
    )
    yaws, pitches, rolls, yaw_vels = [], [], [], []
    vel_buf = deque(maxlen=KALMAN_VELOCITY_WINDOW)
    for _, row in group.iterrows():
        y_s, p_s, r_s, dy = kf.update(
            float(row["Yaw"]), float(row["Pitch"]), float(row["Roll"]),
        )
        delta = abs(dy)
        if delta > 180.0:
            delta = 360.0 - delta
        vel_buf.append(delta)
        yaws.append(y_s); pitches.append(p_s)
        rolls.append(r_s); yaw_vels.append(float(np.mean(vel_buf)))
    group["Yaw"]         = yaws
    group["Pitch"]       = pitches
    group["Roll"]        = rolls
    group["YawVelocity"] = yaw_vels
    return group


# ============================================================
# PEARSON CORRELATION — Keras metric
# ============================================================

class PearsonR(tf.keras.metrics.Metric):
    """Pearson correlation between predicted scores and true scores."""
    def __init__(self, name="pearson_r", **kw):
        super().__init__(name=name, **kw)
        self._sum_xy  = self.add_weight(name="sum_xy",  initializer="zeros")
        self._sum_x   = self.add_weight(name="sum_x",   initializer="zeros")
        self._sum_y   = self.add_weight(name="sum_y",   initializer="zeros")
        self._sum_x2  = self.add_weight(name="sum_x2",  initializer="zeros")
        self._sum_y2  = self.add_weight(name="sum_y2",  initializer="zeros")
        self._count   = self.add_weight(name="count",   initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
        y_pred = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
        n      = tf.cast(tf.size(y_true), tf.float32)
        self._sum_xy.assign_add(tf.reduce_sum(y_true * y_pred))
        self._sum_x.assign_add(tf.reduce_sum(y_true))
        self._sum_y.assign_add(tf.reduce_sum(y_pred))
        self._sum_x2.assign_add(tf.reduce_sum(tf.square(y_true)))
        self._sum_y2.assign_add(tf.reduce_sum(tf.square(y_pred)))
        self._count.assign_add(n)

    def result(self):
        n   = self._count
        num = n * self._sum_xy - self._sum_x * self._sum_y
        den = tf.sqrt(
            (n * self._sum_x2 - tf.square(self._sum_x)) *
            (n * self._sum_y2 - tf.square(self._sum_y))
        )
        return num / (den + 1e-7)

    def reset_state(self):
        for w in self.variables:
            w.assign(tf.zeros_like(w))


# ============================================================
# GROUND TRUTH — CONTINUOUS SCORE  (no threshold)
# ============================================================

def compute_attention_score(row) -> float:
    """
    Composite attention score ∈ [0, 6]:
      Engagement  ∈ [0, 3]  (higher = more attentive)
      Boredom     ∈ [0, 3]  (higher = less attentive → inverted)

    Returns the RAW score; thresholding happens only at inference time.
    """
    score = (
        1.0 * row["Engagement"] +
        1.0 * (3.0 - row["Boredom"])
    )
    return float(score)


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
# CONTINUOUS GROUND TRUTH + DERIVED RATES
# ============================================================

print(f"\nComputing continuous attention scores (no threshold) …")

for df in [train_df, val_df, test_df]:
    df["AttScore"] = df.apply(compute_attention_score, axis=1)
    df["TimeSec"]  = df["frame"] / FPS
    df["BlinkRate"] = df["BlinkCount"] / (df["TimeSec"] + 1e-6)
    df["YawnRate"]  = df["YawnCount"]  / (df["TimeSec"] + 1e-6)

for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    print(f"  {name}: score mean={df['AttScore'].mean():.3f}  "
          f"std={df['AttScore'].std():.3f}  "
          f"range=[{df['AttScore'].min():.1f}, {df['AttScore'].max():.1f}]")

# ============================================================
# DROP LABEL COLUMNS — model never sees them
# ============================================================

DROP_COLS = ["Boredom", "Engagement", "Confusion", "Frustration", "AttentionScore"]

for df in [train_df, val_df, test_df]:
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

print(f"\nDropped: {DROP_COLS}")
print(f"Model features ({N_FEATURES}): {FEATURE_COLUMNS}")

# ============================================================
# SMOOTHING  (unchanged)
# ============================================================

SMOOTH_COLS = ["EAR", "MAR", "Gaze_H", "Gaze_V"]

def smooth(df: pd.DataFrame) -> pd.DataFrame:
    for c in SMOOTH_COLS:
        if c in df.columns:
            df[c] = df.groupby("ClipID")[c].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
            )
    if all(c in df.columns for c in ["Yaw", "Pitch", "Roll"]):
        df = (
            df.groupby("ClipID", group_keys=False)
              .apply(apply_kalman_to_clip)
        )
    return df

print("\nSmoothing features (rolling mean + Kalman for head pose) …")
train_df = smooth(train_df)
val_df   = smooth(val_df)
test_df  = smooth(test_df)

# ============================================================
# TEMPORAL DERIVATIVES  (unchanged)
# ============================================================

_DELTA_SRC = ["EAR", "MAR", "Yaw", "Pitch", "Roll"]

def add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    for src, dst in zip(_DELTA_SRC, DELTA_FEATURES):
        df[dst] = (
            df.groupby("ClipID")[src]
              .transform(lambda x: x.diff().fillna(0))
        )
    return df

print("Computing Δ-features (dEAR, dMAR, dYaw, dPitch, dRoll) …")
train_df = add_deltas(train_df)
val_df   = add_deltas(val_df)
test_df  = add_deltas(test_df)

# ============================================================
# SEQUENCE BUILDING
#
# CHANGED: y target is now the mean continuous AttScore for the window.
#   Window score ∈ [0, 6]; model regresses to this directly.
#   y_hard (int round of score) is kept only for inference-time evaluation
#   when we apply the threshold to convert to binary for reporting.
# ============================================================

def _step_feat(step_frames: pd.DataFrame) -> list:
    feat = []
    sub  = step_frames[FEATURE_COLUMNS].fillna(0)
    m    = sub.mean()
    s    = sub.std(ddof=0).fillna(0)
    for col in FEATURE_COLUMNS:
        feat.append(float(m[col]))
        feat.append(float(s[col]))
    return feat   # length 30


def _pad_step_feat() -> list:
    return [0.0] * N_FEATURES


def build_sequences(df: pd.DataFrame, stride: int):
    X, y_score, clip_ids = [], [], []

    for clip_id, g in df.groupby("ClipID"):
        g = g.sort_values("frame").reset_index(drop=True)
        n = len(g)

        if n < WINDOW_FRAMES:
            seq   = []
            avail = n
            for i in range(N_TIMESTEPS):
                start = i * STEP_FRAMES
                end   = min(start + STEP_FRAMES, avail)
                seq.append(_step_feat(g.iloc[start:end]) if start < avail
                           else _pad_step_feat())
            X.append(seq)
            y_score.append(float(g["AttScore"].mean()))
            clip_ids.append(clip_id)
            continue

        for start in range(0, n - WINDOW_FRAMES + 1, stride):
            window = g.iloc[start : start + WINDOW_FRAMES]
            seq    = []
            for i in range(N_TIMESTEPS):
                step = window.iloc[i * STEP_FRAMES : (i + 1) * STEP_FRAMES]
                seq.append(_step_feat(step))
            X.append(seq)
            y_score.append(float(window["AttScore"].mean()))
            clip_ids.append(clip_id)

    return (
        np.array(X,       dtype=np.float32),
        np.array(y_score, dtype=np.float32),   # continuous, fed to model.fit()
        clip_ids,
    )

print("\nBuilding sequences …")
print(f"  Train stride = {TRAIN_STRIDE} frames  |  Eval stride = {EVAL_STRIDE} frames")
print(f"  Features per timestep: {N_FEATURES}  ({len(FEATURE_COLUMNS)} cols × 2 [mean+std])")

X_train, y_train, ids_train = build_sequences(train_df, stride=TRAIN_STRIDE)
X_val,   y_val,   ids_val   = build_sequences(val_df,   stride=EVAL_STRIDE)
X_test,  y_test,  ids_test  = build_sequences(test_df,  stride=EVAL_STRIDE)

T = N_TIMESTEPS
F = N_FEATURES

print(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
print(f"  X_val   : {X_val.shape}   y_val   : {y_val.shape}")
print(f"  X_test  : {X_test.shape}   y_test  : {y_test.shape}")

for name, yy in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"  {name} score: mean={yy.mean():.3f}  std={yy.std():.3f}  "
          f"range=[{yy.min():.2f}, {yy.max():.2f}]")

# ============================================================
# NORMALIZATION  (input features only — do NOT normalise target scores;
#                 they are already on a natural [0,6] scale)
# ============================================================

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(-1, T, F)
X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(-1, T, F)
X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(-1, T, F)

# ============================================================
# MODEL — BiLSTM Regression
#
# CHANGED from v4
# ---------------
#   • Output activation: sigmoid → linear  (unbounded regression)
#   • Loss: focal_loss → Huber(delta=0.5)
#     Huber is quadratic near 0, linear for large errors → robust to
#     annotation outliers without fully ignoring them.
#   • Metrics: AUC, MacroF1 removed → MAE, PearsonR added
#   • class_weight removed (not meaningful for regression)
#   • Focal Loss function removed
#   • MacroF1 metric removed
#
# UNCHANGED
# ---------
#   • Input BN, projection Dense, BiLSTM ×2, dropout, L2 regularisation
# ============================================================

print("\n" + "=" * 60)
print("BUILDING REGRESSION MODEL")
print("=" * 60)

inputs = layers.Input(shape=(T, F), name="input")

x = layers.BatchNormalization(name="input_bn")(inputs)

x = layers.Dense(64, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="proj")(x)
x = layers.LayerNormalization(name="proj_ln")(x)

x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4),
                    recurrent_regularizer=regularizers.l2(1e-5)),
        name="bilstm_1")(x)
x = layers.Dropout(0.3, name="drop_1")(x)

x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False,
                    kernel_regularizer=regularizers.l2(1e-4),
                    recurrent_regularizer=regularizers.l2(1e-5)),
        name="bilstm_2")(x)
x = layers.Dropout(0.3, name="drop_2")(x)

x = layers.Dense(64, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="fc_1")(x)
x = layers.BatchNormalization(name="fc_bn")(x)
x = layers.Dropout(0.2, name="drop_3")(x)
x = layers.Dense(32, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="fc_2")(x)

# ── Regression output — linear activation, no sigmoid ────────
outputs = layers.Dense(1, activation="linear", name="output")(x)

model = Model(inputs, outputs, name="BiLSTM_Attention_v5_Regression")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE,
                                       clipnorm=1.0),
    loss=tf.keras.losses.Huber(delta=HUBER_DELTA),
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(name="mae"),
        PearsonR(name="pearson_r"),
    ]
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
        monitor="val_mae",
        patience=10,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "best_model.keras"),
        monitor="val_mae",
        save_best_only=True,
        mode="min",
        verbose=0
    ),
]

# NOTE: class_weight removed — not applicable to regression
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ── Training curves ──────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (train_key, val_key, title) in zip(
    axes.flat,
    [
        ("loss",      "val_loss",      "Huber Loss"),
        ("mae",       "val_mae",       "MAE"),
        ("pearson_r", "val_pearson_r", "Pearson r"),
    ]
):
    ax.plot(history.history[train_key], label="train")
    ax.plot(history.history[val_key],   label="val")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)

plt.suptitle("Training History — Regression", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()

# ============================================================
# INFERENCE THRESHOLD TUNING
#
# Youden's J on validation set:
#   Convert continuous predicted scores to binary using a sweep of
#   thresholds; pick the one maximising TPR − FPR on the validation set.
#   This keeps the threshold entirely OUT of training.
# ============================================================

print("\n" + "=" * 60)
print("INFERENCE THRESHOLD TUNING  (Youden's J on validation scores)")
print("=" * 60)

val_scores      = model.predict(X_val, verbose=0).flatten()
val_hard_labels = (y_val > INFERENCE_THRESHOLD).astype(int)   # reference binary from true scores

# Only compute ROC if both classes are represented
if len(np.unique(val_hard_labels)) > 1:
    fpr, tpr, thresholds_roc = roc_curve(val_hard_labels, val_scores)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    best_t   = float(thresholds_roc[best_idx])
    val_auc  = auc(fpr, tpr)
else:
    best_t   = INFERENCE_THRESHOLD
    val_auc  = float("nan")
    fpr, tpr = np.array([0., 1.]), np.array([0., 1.])
    best_idx = 1

print(f"  Best threshold (Youden's J) : {best_t:.4f}")
print(f"  Validation ROC-AUC          : {val_auc:.4f}")
print(f"  (default INFERENCE_THRESHOLD was {INFERENCE_THRESHOLD:.1f})")

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, lw=2, label=f"AUC = {val_auc:.3f}")
plt.scatter(fpr[best_idx], tpr[best_idx], color="red", zorder=5,
            label=f"Best threshold = {best_t:.3f}")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("Validation ROC — Predicted Score vs True Label")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
plt.close()

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def _clip_level_metrics(clip_ids: list, pred_scores: np.ndarray,
                         true_scores: np.ndarray, threshold: float) -> dict:
    """
    Aggregate per-window predicted scores to one score per clip,
    apply threshold once, and compute metrics.
    """
    df_w = pd.DataFrame({
        "ClipID":       clip_ids,
        "pred_score":   pred_scores,
        "true_score":   true_scores,
    })
    clip_df = (
        df_w.groupby("ClipID")
            .agg(
                pred_mean=("pred_score", "mean"),
                true_mean=("true_score", "mean"),
            )
            .reset_index()
    )
    c_preds  = (clip_df["pred_mean"] > threshold).astype(int).values
    c_true   = (clip_df["true_mean"] > threshold).astype(int).values

    if len(np.unique(c_true)) > 1:
        c_fpr, c_tpr, _ = roc_curve(c_true, clip_df["pred_mean"].values)
        c_auc = auc(c_fpr, c_tpr)
    else:
        c_auc = float("nan")

    # Regression metrics at clip level
    mae  = float(mean_absolute_error(clip_df["true_mean"], clip_df["pred_mean"]))
    rmse = float(np.sqrt(mean_squared_error(clip_df["true_mean"], clip_df["pred_mean"])))
    if len(clip_df) > 2:
        r, _ = pearsonr(clip_df["true_mean"], clip_df["pred_mean"])
    else:
        r = float("nan")

    return {
        "n_clips":        len(clip_df),
        "mae":            mae,
        "rmse":           rmse,
        "pearson_r":      float(r),
        "binary_accuracy": float(accuracy_score(c_true, c_preds)),
        "binary_macro_f1": float(f1_score(c_true, c_preds, average="macro", zero_division=0)),
        "roc_auc":        float(c_auc),
    }


def evaluate(X: np.ndarray, y_score: np.ndarray, clip_ids: list,
             name: str, out_dir: str) -> dict:

    print(f"\n{'='*60}")
    print(f"EVALUATION — {name.upper()}")
    print(f"{'='*60}")

    pred_scores = model.predict(X, verbose=0).flatten()
    true_labels = (y_score > best_t).astype(int)   # binary from true scores
    pred_labels = (pred_scores > best_t).astype(int)

    # ── Regression metrics ────────────────────────────────────
    mae  = float(mean_absolute_error(y_score, pred_scores))
    rmse = float(np.sqrt(mean_squared_error(y_score, pred_scores)))
    if len(y_score) > 2:
        r, p_val = pearsonr(y_score, pred_scores)
    else:
        r, p_val = float("nan"), float("nan")

    # ── Binary classification metrics (from thresholded scores) ─
    acc  = accuracy_score(true_labels, pred_labels)
    prec = precision_score(true_labels, pred_labels, zero_division=0)
    rec  = recall_score(true_labels, pred_labels, zero_division=0)
    f1   = f1_score(true_labels, pred_labels, zero_division=0)
    mf1  = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    cm   = confusion_matrix(true_labels, pred_labels)

    if len(np.unique(true_labels)) > 1:
        fpr_s, tpr_s, _ = roc_curve(true_labels, pred_scores)
        split_auc = auc(fpr_s, tpr_s)
    else:
        split_auc = float("nan")

    print(f"  Samples       : {len(y_score)}")
    print(f"\n  ── Regression Metrics ──────────────────────────────")
    print(f"  MAE           : {mae:.4f}  (score units ∈ [0,6])")
    print(f"  RMSE          : {rmse:.4f}")
    print(f"  Pearson r     : {r:.4f}  (p={p_val:.2e})")
    print(f"\n  ── Binary Metrics (threshold = {best_t:.4f}) ──────────")
    print(f"  Accuracy      : {acc:.4f}")
    print(f"  Precision     : {prec:.4f}  (class 1 / Attentive)")
    print(f"  Recall        : {rec:.4f}   (class 1 / Attentive)")
    print(f"  F1            : {f1:.4f}   (class 1 / Attentive)")
    print(f"  Macro F1      : {mf1:.4f}")
    print(f"  ROC-AUC       : {split_auc:.4f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n{classification_report(true_labels, pred_labels, target_names=['Not Attentive','Attentive'])}")

    # ── Clip-level aggregation ────────────────────────────────
    clip_m = _clip_level_metrics(clip_ids, pred_scores, y_score, best_t)
    print(f"  ── Clip-level (n={clip_m['n_clips']}) ──────────────────")
    print(f"  Clip MAE       : {clip_m['mae']:.4f}")
    print(f"  Clip RMSE      : {clip_m['rmse']:.4f}")
    print(f"  Clip Pearson r : {clip_m['pearson_r']:.4f}")
    print(f"  Clip Accuracy  : {clip_m['binary_accuracy']:.4f}")
    print(f"  Clip Macro F1  : {clip_m['binary_macro_f1']:.4f}")
    print(f"  Clip ROC-AUC   : {clip_m['roc_auc']:.4f}")

    # ── Predictions CSV ───────────────────────────────────────
    pd.DataFrame({
        "ClipID":      clip_ids,
        "true_score":  y_score,
        "pred_score":  pred_scores,
        "true_label":  true_labels,
        "pred_label":  pred_labels,
    }).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    # ── Metrics JSON ─────────────────────────────────────────
    metrics = {
        "split":               name,
        "n_samples":           int(len(y_score)),
        "inference_threshold": float(best_t),
        "mae":                 float(mae),
        "rmse":                float(rmse),
        "pearson_r":           float(r),
        "accuracy":            float(acc),
        "precision":           float(prec),
        "recall":              float(rec),
        "f1":                  float(f1),
        "macro_f1":            float(mf1),
        "roc_auc":             float(split_auc),
        "confusion_matrix":    cm.tolist(),
        "clip_level":          clip_m,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=4)

    # ── Confusion matrix ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Attentive", "Attentive"])
    disp.plot(cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ── Predicted vs True score scatter ──────────────────────
    plt.figure(figsize=(6, 5))
    plt.scatter(y_score, pred_scores, alpha=0.3, s=8, color="steelblue")
    lo = min(y_score.min(), pred_scores.min())
    hi = max(y_score.max(), pred_scores.max())
    plt.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect prediction")
    plt.axvline(best_t, color="gray", linestyle=":", alpha=0.7, label=f"Threshold={best_t:.2f}")
    plt.axhline(best_t, color="gray", linestyle=":", alpha=0.7)
    plt.xlabel("True Attention Score"); plt.ylabel("Predicted Attention Score")
    plt.title(f"Score Regression — {name}  (r={r:.3f})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "score_scatter.png"), dpi=150)
    plt.close()

    # ── Score distribution ────────────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.hist(pred_scores[true_labels == 0], bins=50, alpha=0.6,
             label="Not Attentive (true)", color="tomato")
    plt.hist(pred_scores[true_labels == 1], bins=50, alpha=0.6,
             label="Attentive (true)",     color="steelblue")
    plt.axvline(best_t, color="black", linestyle="--",
                label=f"Threshold = {best_t:.3f}")
    plt.xlabel("Predicted Score"); plt.ylabel("Count")
    plt.title(f"Predicted Score Distribution — {name}")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "score_distribution.png"), dpi=150)
    plt.close()

    return metrics

# ============================================================
# EVALUATE ALL THREE SPLITS
# ============================================================

metrics_train = evaluate(X_train, y_train, ids_train, "Train", TRAIN_DIR)
metrics_val   = evaluate(X_val,   y_val,   ids_val,   "Val",   VAL_DIR)
metrics_test  = evaluate(X_test,  y_test,  ids_test,  "Test",  TEST_DIR)

# ── Summary table ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

summary_rows = []
for m in [metrics_train, metrics_val, metrics_test]:
    summary_rows.append({
        "Split":     m["split"],
        "Samples":   m["n_samples"],
        "MAE":       f"{m['mae']:.4f}",
        "RMSE":      f"{m['rmse']:.4f}",
        "PearsonR":  f"{m['pearson_r']:.4f}",
        "Accuracy":  f"{m['accuracy']:.4f}",
        "Macro F1":  f"{m['macro_f1']:.4f}",
        "ROC-AUC":   f"{m['roc_auc']:.4f}",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)

# ============================================================
# SAVE MODEL + INFERENCE CONFIG
# ============================================================

model_path = os.path.join(OUTPUT_DIR, "bilstm_attention_regression.keras")
model.save(model_path)
print(f"\nModel saved          → {model_path}")

inference_config = {
    "architecture":       "BiLSTM regression — continuous attention score",
    "base_features":      BASE_FEATURES,
    "delta_features":     DELTA_FEATURES,
    "feature_columns":    FEATURE_COLUMNS,
    "n_features_per_ts":  N_FEATURES,
    "n_timesteps":        N_TIMESTEPS,
    "step_frames":        STEP_FRAMES,
    "window_frames":      WINDOW_FRAMES,
    "fps":                FPS,
    "score_range":        [SCORE_MIN, SCORE_MAX],
    "inference_threshold": float(best_t),   # tuned on val set; adjust per-user post-training
    "huber_delta":        HUBER_DELTA,
    "aggregation":        "mean+std per 30-frame step; clip-level score averaging",
    "scaler_mean":        scaler.mean_.tolist(),
    "scaler_scale":       scaler.scale_.tolist(),
    "note": (
        "Model outputs a continuous attention score. "
        "Apply inference_threshold at deployment time to get binary attentive/not-attentive. "
        "Threshold can be adjusted per-user without retraining."
    ),
}
config_path = os.path.join(OUTPUT_DIR, "inference_config.json")
with open(config_path, "w") as fp:
    json.dump(inference_config, fp, indent=4)

print(f"Inference config     → {config_path}")
print(f"Console log          → {LOG_FILE}")
print("\nDONE")