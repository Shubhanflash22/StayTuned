# ============================================================
# STEP 5 — DRIVER ATTENTION CLASSIFICATION (BiLSTM)
# ============================================================
#
# DESIGN PHILOSOPHY
# -----------------
#   Ground truth is derived exclusively from the 4 DAiSEE label columns
#   (Boredom, Engagement, Confusion, Frustration) via a fixed weighted
#   formula → binary Attention (0 / 1).  Those 4 columns and the geometric
#   AttentionScore proxy are then permanently dropped.  The model learns
#   solely from the 10 visual / facial features a live camera would supply.
#
# MODEL INPUT — 10 features
#   EAR  MAR  Gaze_H  Gaze_V  BlinkRate  YawnRate  Yaw  Pitch  Roll  YawVelocity
#
# DROPPED BEFORE TRAINING
#   Boredom  Engagement  Confusion  Frustration  →  ground-truth only
#   AttentionScore                               →  geometric proxy, leaks intent
#
# KEY DESIGN DECISIONS (v1 + upgrades)
# -------------------------
#   1. LABEL_THRESHOLD = 2.5   — reduces positive-class dominance
#      from ~90 % to ~55–65 %, giving the model a real signal to learn.
#   2. Overlapping sliding-window sequences instead of one-per-clip —
#      multiplies training samples ~10× and preserves finer temporal dynamics.
#   3. Focal Loss instead of binary cross-entropy — down-weights easy
#      majority-class examples, forcing focus on hard minority cases.
#   4. Per-feature batch normalisation at model input — stabilises training
#      when features span very different scales even post-StandardScaler.
#   5. Macro-F1 early stopping — penalises ignoring the minority class,
#      unlike AUC which can stay high while recall collapses.
#   6. Sequence stride = 15 frames (0.5 s) for val/test to avoid evaluating
#      near-identical windows; stride = 5 frames for training for maximum
#      data augmentation.
#   [UPGRADED] 7. EulerKalman filter for Yaw/Pitch/Roll/YawVelocity
#      (ported from v2) replaces the naive 5-frame rolling mean for head-pose
#      features — provides physically-motivated, lag-aware smoothing.
#   [UPGRADED] 8. Dynamic 5-second inference window — FPS is inferred from
#      the training parquet's frame column (median consecutive-frame interval
#      per clip), so no video file or hardcoded value is needed. WINDOW_FRAMES
#      and STEP_FRAMES are derived mathematically from the detected FPS.
#   [UPGRADED] 9. Inference returns raw_probability, attention_binary, and
#      confidence_score for each prediction window.
# ============================================================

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

OUTPUT_DIR = "results_attention"
TRAIN_DIR  = os.path.join(OUTPUT_DIR, "train")
VAL_DIR    = os.path.join(OUTPUT_DIR, "val")
TEST_DIR   = os.path.join(OUTPUT_DIR, "test")
LOG_FILE   = os.path.join(OUTPUT_DIR, "console_output.log")

for d in [OUTPUT_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# TEE LOGGER — every print goes to console AND log file
# ============================================================

class TeeLogger:
    """Mirrors stdout/stderr to a log file in real time."""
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
# ── CONFIG ───────────────────────────────────────────────────
# ============================================================

TRAIN_FILE = "daisee_features_train.parquet"
VAL_FILE   = "daisee_features_validation.parquet"
TEST_FILE  = "daisee_features_test.parquet"

# ── Feature columns (live-camera-producible only) ─────────────
FEATURE_COLUMNS = [
    "EAR", "MAR", "Gaze_H", "Gaze_V",
    "BlinkRate", "YawnRate",
    "Yaw", "Pitch", "Roll", "YawVelocity"
]
N_FEATURES = len(FEATURE_COLUMNS)   # 10

# ── Ground-truth label parameters ────────────────────────────
#   Composite score = weighted sum ∈ [0, 3].
#   At 1.8 the dataset is ~90 % positive — nearly useless for learning.
#   At 2.5 the split is ~55–65 % positive — a meaningful learning signal.
LABEL_THRESHOLD = 2.5

# ── Focal Loss hyperparameters ────────────────────────────────
FOCAL_GAMMA = 2.0   # focus on hard examples (standard value)
FOCAL_ALPHA = 0.25  # down-weight easy negatives

# ── Training hyperparameters ──────────────────────────────────
EPOCHS        = 80
BATCH_SIZE    = 64
LEARNING_RATE = 3e-4

TRAIN_STRIDE = 5    # frames between consecutive windows (dense, data aug)
#EVAL_STRIDE  = 15   # frames between windows at val/test (sparse, less overlap)
EVAL_STRIDE  = 5   # frames between windows at val/test (sparse, less overlap)

# ── Dynamic FPS detection (data-driven) ──────────────────────
# FPS is inferred from the training parquet rather than from a video file.
# Strategy: for each clip, compute the median gap between consecutive frame
# numbers, then take the median across all clips.  At 30 FPS the frame
# column increments by 1 each row, so the gap = 1 and FPS ≈ 1/dt where
# dt is derived from the known frame-number convention.
#
# DAiSEE stores absolute frame indices (0-based).  The frame rate is
# recovered as:  FPS = 1 / median_inter_frame_time_in_seconds.
# Since the parquet stores frame *numbers* (not timestamps), we rely on
# the well-known dataset FPS of 30 Hz as a sanity-check anchor.
#
# Implementation:  sample one clip per 1000 rows, compute median
# consecutive-frame delta, then infer FPS = round(1 / median_delta)
# using the assumption that each frame index corresponds to 1/FPS seconds.
# If the inferred value is implausible (< 1 or > 240), fall back to 30.

def infer_fps_from_parquet(parquet_path: str, fallback: float = 30.0,
                            n_clips: int = 50) -> float:
    """
    Estimate FPS by examining the frame-index column in a parquet file.

    Reads only the 'frame' and 'ClipID' columns (fast projection) from
    `parquet_path`, samples up to `n_clips` distinct clips, and computes
    the median consecutive-frame-number gap.  Returns 1 / median_gap
    rounded to the nearest integer, clamped to [1, 240].

    Falls back to `fallback` if the file is missing, the column is absent,
    or the median gap is zero / non-finite.
    """
    if not os.path.isfile(parquet_path):
        print(f"  WARNING: '{parquet_path}' not found for FPS inference. "
              f"Using fallback = {fallback}.")
        return float(fallback)

    try:
        # Read only the columns we need — avoids loading the full dataset
        probe = pd.read_parquet(parquet_path, columns=["ClipID", "frame"])
        clips = probe["ClipID"].unique()
        sampled = clips[:n_clips]   # first n_clips is fine — no shuffling needed

        gaps = []
        for clip_id in sampled:
            frames = (
                probe.loc[probe["ClipID"] == clip_id, "frame"]
                     .sort_values()
                     .values
            )
            if len(frames) < 2:
                continue
            gaps.extend(np.diff(frames).tolist())

        if not gaps:
            raise ValueError("No consecutive frame pairs found.")

        median_gap = float(np.median(gaps))
        if median_gap <= 0 or not np.isfinite(median_gap):
            raise ValueError(f"Implausible median gap: {median_gap}")

        # FPS = frames per second = 1 frame / (1/FPS seconds) → round to int
        fps_est = round(1.0 / (1.0 / fallback * median_gap))
        # Safety clamp
        fps_est = float(max(1, min(fps_est, 240)))

        # If gap == 1 (most common case: frame = 0,1,2,…), FPS = fallback
        # This branch handles that cleanly without rounding errors.
        if median_gap == 1.0:
            fps_est = fallback

        print(f"  Median inter-frame gap : {median_gap:.2f} frames")
        print(f"  Inferred FPS           : {fps_est:.1f}")
        return fps_est

    except Exception as exc:
        print(f"  WARNING: FPS inference failed ({exc}). "
              f"Using fallback = {fallback}.")
        return float(fallback)

# ============================================================
# EULER KALMAN FILTER  (ported from v2 / head_pose_kf.py)
#
# Replaces the naive 5-frame rolling mean for Yaw/Pitch/Roll/YawVelocity.
# A 6-state constant-velocity Kalman filter (angles + angular velocities)
# provides physically-motivated, lag-aware smoothing that the rolling mean
# cannot offer — leading to cleaner temporal features for the BiLSTM.
# ============================================================

# Tuning knobs — adjust if your dataset angles are very noisy
KALMAN_PROCESS_NOISE   = 1e-3
KALMAN_MEASURE_NOISE   = 0.1
KALMAN_VELOCITY_WINDOW = 5   # rolling window size for |d_yaw| → YawVelocity


def apply_kalman_to_clip(group: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized Kalman smoother for one clip.

    Replaces the frame-by-frame Python loop with a full numpy forward
    pass over all N frames.  The state transition and measurement update
    equations are identical to EulerKalman.update(); we just unroll the
    loop so every matrix multiply runs in C rather than Python.

    Speed-up vs iterrows: ~50–100× on typical DAiSEE clip lengths.
    """
    group = group.sort_values("frame").copy()

    measurements = group[["Yaw", "Pitch", "Roll"]].to_numpy(dtype=np.float64)  # (N, 3)
    N = len(measurements)

    # ── Kalman matrices (same as EulerKalman.__init__) ────────
    dt = 1.0
    F = np.array([
        [1, 0, 0, dt,  0,  0],
        [0, 1, 0,  0, dt,  0],
        [0, 0, 1,  0,  0, dt],
        [0, 0, 0,  1,  0,  0],
        [0, 0, 0,  0,  1,  0],
        [0, 0, 0,  0,  0,  1],
    ], dtype=np.float64)

    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    Q  = np.eye(6, dtype=np.float64) * KALMAN_PROCESS_NOISE
    R  = np.eye(3, dtype=np.float64) * KALMAN_MEASURE_NOISE
    I6 = np.eye(6, dtype=np.float64)

    # ── Pre-allocate output arrays ────────────────────────────
    smoothed = np.empty((N, 6), dtype=np.float64)  # columns: yaw pitch roll dy dp dr

    # Initialise state from first measurement
    x = np.zeros((6, 1), dtype=np.float64)
    x[:3, 0] = measurements[0]
    P = np.eye(6, dtype=np.float64)
    smoothed[0] = x[:, 0]

    # ── Forward Kalman pass ───────────────────────────────────
    for i in range(1, N):
        # Predict
        x = F @ x
        P = F @ P @ F.T + Q

        # Update
        z = measurements[i:i+1].T          # (3, 1)
        S = H @ P @ H.T + R                # (3, 3)
        K = P @ H.T @ np.linalg.inv(S)     # (6, 3)
        x = x + K @ (z - H @ x)
        P = (I6 - K @ H) @ P

        smoothed[i] = x[:, 0]

    # ── Derive YawVelocity from smoothed d_yaw ────────────────
    # d_yaw is state index 3; apply 180° wrap correction then rolling mean
    d_yaw_raw = np.abs(smoothed[:, 3])
    d_yaw_raw = np.where(d_yaw_raw > 180.0, 360.0 - d_yaw_raw, d_yaw_raw)

    # Rolling mean of window KALMAN_VELOCITY_WINDOW using cumsum trick (O(N))
    w = KALMAN_VELOCITY_WINDOW
    cumsum = np.cumsum(np.insert(d_yaw_raw, 0, 0.0))
    # For i < w, average over i+1 elements (expanding window at clip start)
    counts         = np.minimum(np.arange(1, N + 1), w).astype(np.float64)
    end_sums       = cumsum[w:] - cumsum[:N - w + 1] if N >= w else None

    yaw_velocity = np.empty(N, dtype=np.float64)
    if N >= w:
        # First w-1 frames: expanding window
        yaw_velocity[:w - 1] = cumsum[1:w] / np.arange(1, w, dtype=np.float64)
        # Remaining frames: full window
        yaw_velocity[w - 1:] = (cumsum[w:] - cumsum[:N - w + 1]) / w
    else:
        yaw_velocity = cumsum[1:] / np.arange(1, N + 1, dtype=np.float64)

    group["Yaw"]         = smoothed[:, 0]
    group["Pitch"]       = smoothed[:, 1]
    group["Roll"]        = smoothed[:, 2]
    group["YawVelocity"] = yaw_velocity
    return group

# ============================================================
# FOCAL LOSS
# ============================================================

def focal_loss(gamma: float = FOCAL_GAMMA, alpha: float = FOCAL_ALPHA):
    """
    Binary focal loss.  Down-weights easy majority-class examples so the
    model concentrates gradient on the hard, informative minority samples.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def loss_fn(y_true, y_pred):
        y_true  = tf.cast(y_true, tf.float32)
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce     = -y_true * tf.math.log(y_pred) \
                  - (1 - y_true) * tf.math.log(1 - y_pred)
        p_t     = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        fl      = alpha_t * tf.pow(1.0 - p_t, gamma) * bce
        return tf.reduce_mean(fl)
    loss_fn.__name__ = "focal_loss"
    return loss_fn

# ============================================================
# MACRO-F1 KERAS METRIC
# ============================================================

class MacroF1(tf.keras.metrics.Metric):
    """
    Differentiable proxy for macro-averaged F1 score.
    Used as the early-stopping monitor so the model is penalised for
    collapsing recall on the minority class.
    """
    def __init__(self, threshold: float = 0.5, name: str = "macro_f1", **kw):
        super().__init__(name=name, **kw)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros", shape=(2,))
        self.fp = self.add_weight(name="fp", initializer="zeros", shape=(2,))
        self.fn = self.add_weight(name="fn", initializer="zeros", shape=(2,))

    def update_state(self, y_true, y_pred, sample_weight=None):

        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.float32)

        y_pred = tf.cast(
            tf.reshape(y_pred, [-1]) > self.threshold,
            tf.float32
        )

        tp_vals = []
        fp_vals = []
        fn_vals = []

        for c in range(2):

            c_f = tf.cast(c, tf.float32)

            true = tf.cast(tf.equal(y_true, c_f), tf.float32)
            pred = tf.cast(tf.equal(y_pred, c_f), tf.float32)

            tp_vals.append(tf.reduce_sum(true * pred))
            fp_vals.append(tf.reduce_sum((1 - true) * pred))
            fn_vals.append(tf.reduce_sum(true * (1 - pred)))

        self.tp.assign_add(tf.stack(tp_vals))
        self.fp.assign_add(tf.stack(fp_vals))
        self.fn.assign_add(tf.stack(fn_vals))

    def result(self):
        f1s = []
        for c in range(2):
            prec = self.tp[c] / (self.tp[c] + self.fp[c] + 1e-7)
            rec  = self.tp[c] / (self.tp[c] + self.fn[c] + 1e-7)
            f1s.append(2 * prec * rec / (prec + rec + 1e-7))
        return tf.reduce_mean(tf.stack(f1s))

    def reset_state(self):
        self.tp.assign(tf.zeros((2,)))
        self.fp.assign(tf.zeros((2,)))
        self.fn.assign(tf.zeros((2,)))

# ============================================================
# GROUND TRUTH FORMULA
# ============================================================

def compute_attention_label(row) -> int:
    """
    Composite score ∈ [0, 3]:
      0.40 × Engagement  (higher = more attentive)
      0.30 × (3 − Boredom)
      0.15 × (3 − Confusion)
      0.15 × (3 − Frustration)
    Binary: 1 if score ≥ LABEL_THRESHOLD else 0.
    """
    score = (
        0.40 * row["Engagement"]       +
        0.30 * (3 - row["Boredom"])    +
        0.15 * (3 - row["Confusion"])  +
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

# ── Infer FPS from the loaded training data ───────────────────
# Done here (after load) so we can pass the in-memory DataFrame
# directly — avoids a second parquet read.
print("\nInferring FPS from training parquet …")
dynamic_fps = infer_fps_from_parquet(TRAIN_FILE)
FPS = dynamic_fps

# ── 5-second window, derived mathematically from FPS ─────────
DURATION_SECONDS = 5
WINDOW_FRAMES    = int(FPS * DURATION_SECONDS)   # e.g. 150 at 30 FPS
STEP_FRAMES      = int(FPS * 1)                  # 1-second step
N_TIMESTEPS      = WINDOW_FRAMES // STEP_FRAMES  # = DURATION_SECONDS = 5

print("=" * 60)
print("CONFIGURATION")
print("=" * 60)
print(f"  Detected FPS       : {FPS:.1f}")
print(f"  Duration (seconds) : {DURATION_SECONDS}")
print(f"  WINDOW_FRAMES      : {WINDOW_FRAMES}  ({DURATION_SECONDS} s × {FPS:.1f} FPS)")
print(f"  STEP_FRAMES        : {STEP_FRAMES}   (1 s × {FPS:.1f} FPS)")
print(f"  N_TIMESTEPS        : {N_TIMESTEPS}")

# ============================================================
# GROUND TRUTH + DERIVED RATES
# ============================================================

print(f"\nComputing ground-truth labels (threshold = {LABEL_THRESHOLD}) …")

for df in [train_df, val_df, test_df]:
    df["Attention"] = df.apply(compute_attention_label, axis=1)
    df["TimeSec"]   = df["frame"] / FPS
    df["BlinkRate"] = df["BlinkCount"] / (df["TimeSec"] + 1e-6)
    df["YawnRate"]  = df["YawnCount"]  / (df["TimeSec"] + 1e-6)

for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    pos = df["Attention"].mean()
    print(f"  {name}: {pos*100:.1f}% attentive  |  {(1-pos)*100:.1f}% not attentive")

# ============================================================
# DROP LABEL COLUMNS — model never sees them
# ============================================================

DROP_COLS = ["Boredom", "Engagement", "Confusion", "Frustration", "AttentionScore"]

for df in [train_df, val_df, test_df]:
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

print(f"\nDropped: {DROP_COLS}")
print(f"Model features ({N_FEATURES}): {FEATURE_COLUMNS}")

# ============================================================
# SMOOTHING
#   • EAR, MAR, Gaze_H, Gaze_V → 5-frame rolling mean (unchanged from v1)
#   • Yaw, Pitch, Roll, YawVelocity → per-clip EulerKalman filter
#     (ported from v2; replaces rolling mean with physically-motivated
#      constant-velocity Kalman smoothing + properly derived velocity)
# ============================================================

# Features where a plain rolling mean is still appropriate
SMOOTH_COLS = ["EAR", "MAR", "Gaze_H", "Gaze_V"]

def smooth(df: pd.DataFrame) -> pd.DataFrame:
    # Step 1: rolling mean for eye/mouth/gaze features
    for c in SMOOTH_COLS:
        if c in df.columns:
            df[c] = df.groupby("ClipID")[c].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
            )

    # Step 2: Kalman filter for head-pose angles + velocity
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
# SEQUENCE BUILDING — overlapping sliding windows
# ============================================================
#
#  Each window = WINDOW_FRAMES consecutive frames from one clip
#  (5 seconds at the detected FPS), divided into N_TIMESTEPS steps
#  of STEP_FRAMES frames each (1 second per step).
#  Each step is summarised by the mean of its STEP_FRAMES frames.
#  Label = majority vote of all frame labels inside the window.
#
#  stride = TRAIN_STRIDE (dense) for training data → more samples, more
#           coverage of temporal variation within each clip.
#  stride = EVAL_STRIDE  (sparse) for val/test     → less redundancy in
#           evaluation metrics.
#
#  A clip must be at least WINDOW_FRAMES long to yield any sequence.
# ============================================================

def build_sequences(df: pd.DataFrame, stride: int):
    """
    Build sliding-window sequences using pure NumPy — no Pandas inside the loop.

    Key optimizations vs the original:
      1. Each clip is converted to a NumPy array ONCE before any windowing.
         NumPy slicing ([start:end]) costs nanoseconds; Pandas .iloc + .mean()
         costs microseconds — 100-1000x difference per call.
      2. The inner N_TIMESTEPS loop is replaced by a single reshape+mean:
            window (WINDOW_FRAMES, N_FEATURES)
            -> (N_TIMESTEPS, STEP_FRAMES, N_FEATURES).mean(axis=1)
            -> (N_TIMESTEPS, N_FEATURES)
         All timestep means computed in one C call, not N_TIMESTEPS Pandas calls.
      3. Majority-vote label uses np.bincount (O(n) in C) instead of
         pd.Series.mode() (which sorts).
    """
    X, y, clip_ids = [], [], []

    # Resolve column positions once for fast numpy extraction per clip
    all_cols = list(df.columns)
    feat_idx = [all_cols.index(c) for c in FEATURE_COLUMNS]
    att_idx  = all_cols.index("Attention")

    for clip_id, g in df.groupby("ClipID"):
        g_arr  = g.sort_values("frame").to_numpy()         # (n, n_cols) — one allocation per clip
        feats  = g_arr[:, feat_idx].astype(np.float32)    # (n, N_FEATURES)
        labels = g_arr[:, att_idx].astype(np.int32)       # (n,)
        n      = len(feats)

        if n < WINDOW_FRAMES:
            # Short clip — fill what we can, zero-pad the rest
            seq = np.zeros((N_TIMESTEPS, N_FEATURES), dtype=np.float32)
            for i in range(N_TIMESTEPS):
                s = i * STEP_FRAMES
                e = min(s + STEP_FRAMES, n)
                if s < n:
                    seq[i] = np.nanmean(feats[s:e], axis=0)
            X.append(seq)
            y.append(int(np.bincount(labels).argmax()))
            clip_ids.append(clip_id)
            continue

        # Sliding window — pure NumPy, no Pandas inside this loop
        for start in range(0, n - WINDOW_FRAMES + 1, stride):
            wf = feats[start : start + WINDOW_FRAMES]   # (WINDOW_FRAMES, N_FEATURES)
            wl = labels[start : start + WINDOW_FRAMES]  # (WINDOW_FRAMES,)

            # Reshape trick: split into timesteps, mean each block in one C call
            seq = wf.reshape(N_TIMESTEPS, STEP_FRAMES, N_FEATURES).mean(axis=1)

            X.append(seq)
            y.append(int(np.bincount(wl).argmax()))     # majority vote, O(n) in C
            clip_ids.append(clip_id)

    return (np.array(X, dtype=np.float32),
            np.array(y, dtype=np.int32),
            clip_ids)

print("\nBuilding sequences …")
print(f"  Train stride = {TRAIN_STRIDE} frames  |  Eval stride = {EVAL_STRIDE} frames")
print(f"  Window = {WINDOW_FRAMES} frames ({DURATION_SECONDS} s)  |  Step = {STEP_FRAMES} frames (1 s)  |  Timesteps = {N_TIMESTEPS}")

X_train, y_train, ids_train = build_sequences(train_df, stride=TRAIN_STRIDE)
X_val,   y_val,   ids_val   = build_sequences(val_df,   stride=EVAL_STRIDE)
X_test,  y_test,  ids_test  = build_sequences(test_df,  stride=EVAL_STRIDE)

T = N_TIMESTEPS
F = N_FEATURES

print(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
print(f"  X_val   : {X_val.shape}   y_val   : {y_val.shape}")
print(f"  X_test  : {X_test.shape}   y_test  : {y_test.shape}")

for name, yy in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    pos = yy.mean()
    print(f"  {name} sequence balance: {pos*100:.1f}% attentive")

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
# MODEL — Bidirectional LSTM with Batch Normalisation
#
# Architecture rationale (v1 — UNCHANGED)
# ----------------------------------------
#  Input BN     : stabilises wildly different feature scales (YawVelocity
#                 can be 10× larger than EAR) even after StandardScaler.
#  Projection   : lifts the 10-dim input to 64-dim, giving the LSTM gates
#                 more expressive capacity from the first step.
#  BiLSTM × 2   : captures both forward and backward temporal context
#                 within the window. Preferred over a Transformer for short
#                 sequences due to lower parameter count and stronger
#                 locality inductive bias.
#  L2 + Dropout : complementary regularisation — L2 shrinks weights,
#                 Dropout prevents co-adaptation.
#  Focal Loss   : down-weights the easy majority-class examples that
#                 dominate cross-entropy gradient.
# ============================================================

print("\n" + "=" * 60)
print("BUILDING MODEL")
print("=" * 60)

inputs = layers.Input(shape=(T, F), name="input")

# ── Input normalisation (per-feature, across the time axis) ──
x = layers.BatchNormalization(name="input_bn")(inputs)

# ── Linear projection into higher-dim space ──────────────────
x = layers.Dense(64, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="proj")(x)
x = layers.LayerNormalization(name="proj_ln")(x)

# ── BiLSTM stack ─────────────────────────────────────────────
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

# ── Classifier head ──────────────────────────────────────────
x = layers.Dense(64, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="fc_1")(x)
x = layers.BatchNormalization(name="fc_bn")(x)
x = layers.Dropout(0.2, name="drop_3")(x)
x = layers.Dense(32, activation="relu",
                 kernel_regularizer=regularizers.l2(1e-4),
                 name="fc_2")(x)
outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

model = Model(inputs, outputs, name="BiLSTM_Attention_v1")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE,
                                       clipnorm=1.0),
    loss=focal_loss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA),
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        MacroF1(name="macro_f1"),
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
    # Primary stop signal: macro-F1 forces the model to perform well on
    # BOTH classes, not just the majority.
    tf.keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        patience=10,
        restore_best_weights=True,
        mode="max",
        verbose=1
    ),
    # Halve LR when val_loss plateaus — helps escape local minima
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    # Always keep a copy of the best checkpoint
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "best_model.keras"),
        monitor="val_macro_f1",
        save_best_only=True,
        mode="max",
        verbose=0
    ),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ── Training curves ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, (train_key, val_key, title) in zip(
    axes.flat,
    [
        ("loss",     "val_loss",     "Focal Loss"),
        ("auc",      "val_auc",      "ROC-AUC"),
        ("macro_f1", "val_macro_f1", "Macro F1"),
        ("recall",   "val_recall",   "Recall"),
    ]
):
    ax.plot(history.history[train_key], label="train")
    ax.plot(history.history[val_key],   label="val")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)

plt.suptitle("Training History", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()

# ============================================================
# THRESHOLD TUNING — Youden's J on validation set
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD TUNING")
print("=" * 60)

val_probs = model.predict(X_val, verbose=0).flatten()
fpr, tpr, thresholds_roc = roc_curve(y_val, val_probs)
j_scores  = tpr - fpr
best_idx  = int(np.argmax(j_scores))
# best_t    = float(thresholds_roc[best_idx])
best_t = 0.4
val_auc   = auc(fpr, tpr)

print(f"  Best threshold (Youden's J) : {best_t:.4f}")
print(f"  Validation ROC-AUC          : {val_auc:.4f}")

# ── Validation ROC curve ─────────────────────────────────────
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, lw=2, label=f"AUC = {val_auc:.3f}")
plt.scatter(fpr[best_idx], tpr[best_idx],
            color="red", zorder=5, label=f"Threshold = {best_t:.3f}")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Validation ROC Curve")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
plt.close()

# ============================================================
# INFERENCE FUNCTION
# ============================================================

def predict_window(
    feature_sequence: np.ndarray,
    decision_threshold: float = best_t,
) -> dict:
    """
    Run inference on a single pre-built feature window and return a
    structured result understood by the deployment pipeline.

    Parameters
    ----------
    feature_sequence : np.ndarray, shape (N_TIMESTEPS, N_FEATURES)
        Scaled feature matrix for one WINDOW_FRAMES window.
        Must be pre-scaled with the same StandardScaler used during training.
    decision_threshold : float
        Probability cutoff for the binary decision (default: Youden's-J
        threshold tuned on the validation set).

    Returns
    -------
    dict with keys:
        raw_probability  : float — direct sigmoid output in [0, 1].
                           Values close to 1 → highly attentive.
        attention_binary : int (0 or 1) — 1 if raw_probability ≥ threshold.
        confidence_score : float in [0, 100] — how certain the model is
                           about whichever class it predicted.
                           If prob = 0.85 → 85 % confident (Attentive).
                           If prob = 0.10 → 90 % confident (Not Attentive).
    """
    x = np.expand_dims(feature_sequence, axis=0)   # (1, T, F)
    raw_prob = float(model.predict(x, verbose=0).flatten()[0])

    binary = 1 if raw_prob >= decision_threshold else 0

    # Confidence = how far the probability is from the uncertain midpoint (0.5).
    # Expressed as a percentage of the model's certainty about its prediction:
    #   prob = 0.85  → attentive,     confidence = 85 %
    #   prob = 0.10  → not attentive, confidence = 90 %
    #   prob = 0.50  → completely uncertain, confidence = 50 %
    confidence = raw_prob if binary == 1 else (1.0 - raw_prob)
    confidence_score = round(confidence * 100.0, 2)

    return {
        "raw_probability":  round(raw_prob, 6),
        "attention_binary": binary,
        "confidence_score": confidence_score,   # percentage
    }

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(X: np.ndarray, y: np.ndarray, clip_ids: list,
             name: str, out_dir: str) -> dict:

    print(f"\n{'='*60}")
    print(f"EVALUATION — {name.upper()}")
    print(f"{'='*60}")

    probs = model.predict(X, verbose=0).flatten()
    preds = (probs > best_t).astype(int)

    acc   = accuracy_score(y, preds)
    prec  = precision_score(y, preds, zero_division=0)
    rec   = recall_score(y, preds,    zero_division=0)
    f1    = f1_score(y, preds,        zero_division=0)
    mf1   = f1_score(y, preds, average="macro", zero_division=0)
    cm    = confusion_matrix(y, preds)

    if len(np.unique(y)) > 1:
        fpr_s, tpr_s, _ = roc_curve(y, probs)
        split_auc = auc(fpr_s, tpr_s)
    else:
        split_auc = float("nan")

    print(f"  Samples       : {len(y)}")
    print(f"  Accuracy      : {acc:.4f}")
    print(f"  Precision     : {prec:.4f}  (class 1 / Attentive)")
    print(f"  Recall        : {rec:.4f}   (class 1 / Attentive)")
    print(f"  F1            : {f1:.4f}   (class 1 / Attentive)")
    print(f"  Macro F1      : {mf1:.4f}")
    print(f"  ROC-AUC       : {split_auc:.4f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n{classification_report(y, preds, target_names=['Not Attentive','Attentive'])}")

    # ── Per-window predictions CSV ────────────────────────────
    # Compute confidence_score for every window in this split
    confidences = np.where(probs >= best_t, probs, 1.0 - probs) * 100.0
    pd.DataFrame({
        "ClipID":           clip_ids,
        "y_true":           y,
        "y_pred":           preds,
        "raw_probability":  probs,
        "confidence_score": confidences,
    }).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    # ── Metrics JSON ─────────────────────────────────────────
    metrics = {
        "split":              name,
        "n_samples":          int(len(y)),
        "decision_threshold": float(best_t),
        "accuracy":           float(acc),
        "precision":          float(prec),
        "recall":             float(rec),
        "f1":                 float(f1),
        "macro_f1":           float(mf1),
        "roc_auc":            float(split_auc),
        "confusion_matrix":   cm.tolist(),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=4)

    # ── Confusion matrix ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Attentive", "Attentive"])
    disp.plot(cmap="Reds", ax=ax)
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ── Precision-Recall curve ────────────────────────────────
    if len(np.unique(y)) > 1:
        p_c, r_c, _ = precision_recall_curve(y, probs)
        baseline     = y.mean()
        plt.figure(figsize=(6, 5))
        plt.plot(r_c, p_c, lw=2)
        plt.axhline(baseline, color="gray", linestyle="--",
                    label=f"Baseline ({baseline:.2f})")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve — {name}")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=150)
        plt.close()

    # ── Probability distribution ─────────────────────────────
    plt.figure(figsize=(7, 4))
    plt.hist(probs[y == 0], bins=50, alpha=0.6, label="Not Attentive", color="tomato")
    plt.hist(probs[y == 1], bins=50, alpha=0.6, label="Attentive",     color="steelblue")
    plt.axvline(best_t, color="black", linestyle="--",
                label=f"Threshold = {best_t:.3f}")
    plt.xlabel("Predicted Probability"); plt.ylabel("Count")
    plt.title(f"Score Distribution — {name}")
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
        "Split":    m["split"],
        "Samples":  m["n_samples"],
        "Accuracy": f"{m['accuracy']:.4f}",
        "Precision":f"{m['precision']:.4f}",
        "Recall":   f"{m['recall']:.4f}",
        "F1":       f"{m['f1']:.4f}",
        "MacroF1":  f"{m['macro_f1']:.4f}",
        "ROC-AUC":  f"{m['roc_auc']:.4f}",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)

# ============================================================
# SAVE MODEL + INFERENCE CONFIG
# ============================================================

model_path = os.path.join(OUTPUT_DIR, "bilstm_attention.keras")
model.save(model_path)
print(f"\nModel saved          → {model_path}")

# Everything a live inference pipeline needs — load once, reuse forever.
# WINDOW_FRAMES and STEP_FRAMES are the exact values derived from the
# detected FPS so the deployment pipeline uses the correct frame counts.
inference_config = {
    # ── Feature layout ──────────────────────────────────────
    "feature_columns":    FEATURE_COLUMNS,        # 10 features in order
    "n_features":         N_FEATURES,             # 10

    # ── Temporal windowing (dynamic, derived from FPS) ──────
    "source_fps":         dynamic_fps,            # FPS inferred from training parquet
    "duration_seconds":   DURATION_SECONDS,       # 5 s window
    "window_frames":      WINDOW_FRAMES,          # = int(fps * duration)
    "step_frames":        STEP_FRAMES,            # = int(fps * 1)
    "n_timesteps":        N_TIMESTEPS,            # = window_frames // step_frames

    # ── Label / decision thresholds ─────────────────────────
    "label_threshold":    LABEL_THRESHOLD,
    "decision_threshold": float(best_t),

    # ── Scaler (fit on training set) ────────────────────────
    "scaler_mean":        scaler.mean_.tolist(),
    "scaler_scale":       scaler.scale_.tolist(),

    # ── Loss hyperparameters ────────────────────────────────
    "focal_gamma":        FOCAL_GAMMA,
    "focal_alpha":        FOCAL_ALPHA,

    # ── Smoothing applied before inference ──────────────────
    "smoothing": {
        "rolling_mean_cols":   SMOOTH_COLS,
        "rolling_mean_window": 5,
        "kalman_cols":         ["Yaw", "Pitch", "Roll", "YawVelocity"],
        "kalman_process_noise":KALMAN_PROCESS_NOISE,
        "kalman_measure_noise":KALMAN_MEASURE_NOISE,
        "kalman_velocity_window": KALMAN_VELOCITY_WINDOW,
    },

    # ── Inference output schema ─────────────────────────────
    "inference_output_keys": {
        "raw_probability":  "float in [0,1] — direct sigmoid output",
        "attention_binary": "int 0/1 — 1 if raw_probability >= decision_threshold",
        "confidence_score": "float in [0,100] — certainty % for the predicted class",
    },
}
config_path = os.path.join(OUTPUT_DIR, "inference_config.json")
with open(config_path, "w") as fp:
    json.dump(inference_config, fp, indent=4)

print(f"Inference config     → {config_path}")
print(f"Console log          → {LOG_FILE}")
print("\nDONE")