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
# KEY DESIGN DECISIONS (v2)
# -------------------------
#   1. LABEL_THRESHOLD = 2.4   (was 1.8) — reduces positive-class dominance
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

FPS = 30

# ── Sequence parameters ──────────────────────────────────────
WINDOW_FRAMES  = 10 * FPS   # 10-second window = 300 frames
STEP_FRAMES    = FPS        # 1 frame averaged per timestep → 10 timesteps
N_TIMESTEPS    = WINDOW_FRAMES // STEP_FRAMES   # = 10

TRAIN_STRIDE   = 5          # frames between consecutive windows (dense, data aug)
EVAL_STRIDE    = 15         # frames between windows at val/test (sparse, less overlap)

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
#   At 2.4 the split is ~55–65 % positive — a meaningful learning signal.
LABEL_THRESHOLD = 2.5

# ── Focal Loss hyperparameters ────────────────────────────────
FOCAL_GAMMA = 2.0   # focus on hard examples (standard value)
FOCAL_ALPHA = 0.25  # down-weight easy negatives

# ── Training hyperparameters ──────────────────────────────────
EPOCHS        = 80
BATCH_SIZE    = 64
LEARNING_RATE = 3e-4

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
# SMOOTHING — 5-frame rolling mean per clip
# ============================================================

SMOOTH_COLS = ["EAR", "MAR", "Gaze_H", "Gaze_V",
               "Yaw", "Pitch", "Roll", "YawVelocity"]

def smooth(df: pd.DataFrame) -> pd.DataFrame:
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
# SEQUENCE BUILDING — overlapping sliding windows
# ============================================================
#
#  Each window = WINDOW_FRAMES consecutive frames from one clip,
#  divided into N_TIMESTEPS steps of STEP_FRAMES frames each.
#  Each step is summarised by the mean of its STEP_FRAMES frames.
#  Label = majority vote of all frame labels inside the window.
#
#  stride = TRAIN_STRIDE (dense) for training data → more samples, more
#           coverage of temporal variation within each clip.
#  stride = EVAL_STRIDE (sparse) for val/test     → less redundancy in
#           evaluation metrics.
#
#  A clip must be at least WINDOW_FRAMES long to yield any sequence.
# ============================================================

def build_sequences(df: pd.DataFrame, stride: int):
    X, y, clip_ids = [], [], []

    for clip_id, g in df.groupby("ClipID"):
        g = g.sort_values("frame").reset_index(drop=True)
        n = len(g)

        if n < WINDOW_FRAMES:
            # Clip too short — pad with zeros and use what we have
            seq   = []
            avail = n
            for i in range(N_TIMESTEPS):
                start = i * STEP_FRAMES
                end   = min(start + STEP_FRAMES, avail)
                if start >= avail:
                    feat = [0.0] * N_FEATURES
                else:
                    feat = g.iloc[start:end][FEATURE_COLUMNS].mean().fillna(0).tolist()
                seq.append(feat)
            X.append(seq)
            y.append(int(g["Attention"].mode()[0]))
            clip_ids.append(clip_id)
            continue

        # Sliding window over the clip
        for start in range(0, n - WINDOW_FRAMES + 1, stride):
            window_frames = g.iloc[start : start + WINDOW_FRAMES]
            seq = []
            for i in range(N_TIMESTEPS):
                step_frames = window_frames.iloc[i * STEP_FRAMES : (i + 1) * STEP_FRAMES]
                feat = step_frames[FEATURE_COLUMNS].mean().fillna(0).tolist()
                seq.append(feat)
            X.append(seq)
            y.append(int(window_frames["Attention"].mode()[0]))
            clip_ids.append(clip_id)

    return (np.array(X, dtype=np.float32),
            np.array(y, dtype=np.int32),
            clip_ids)

print("\nBuilding sequences …")
print(f"  Train stride = {TRAIN_STRIDE} frames  |  Eval stride = {EVAL_STRIDE} frames")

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
# Architecture rationale
# ----------------------
#  Input BN     : stabilises wildly different feature scales (YawVelocity
#                 can be 10× larger than EAR) even after StandardScaler.
#  Projection   : lifts the 10-dim input to 64-dim, giving the LSTM gates
#                 more expressive capacity from the first step.
#  BiLSTM × 2   : captures both forward and backward temporal context
#                 within the 10-step window. Preferred over a Transformer
#                 for short sequences (T = 10) due to lower parameter count
#                 and stronger locality inductive bias.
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

model = Model(inputs, outputs, name="BiLSTM_Attention_v2")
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
best_t    = float(thresholds_roc[best_idx])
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
    pd.DataFrame({
        "ClipID": clip_ids,
        "y_true": y,
        "y_pred": preds,
        "prob":   probs,
    }).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    # ── Metrics JSON ─────────────────────────────────────────
    metrics = {
        "split":            name,
        "n_samples":        int(len(y)),
        "decision_threshold": float(best_t),
        "accuracy":         float(acc),
        "precision":        float(prec),
        "recall":           float(rec),
        "f1":               float(f1),
        "macro_f1":         float(mf1),
        "roc_auc":          float(split_auc),
        "confusion_matrix": cm.tolist(),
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

# Everything a live inference pipeline needs — load once, reuse forever
inference_config = {
    "feature_columns":    FEATURE_COLUMNS,
    "n_timesteps":        N_TIMESTEPS,
    "step_frames":        STEP_FRAMES,
    "window_frames":      WINDOW_FRAMES,
    "fps":                FPS,
    "label_threshold":    LABEL_THRESHOLD,
    "decision_threshold": float(best_t),
    "scaler_mean":        scaler.mean_.tolist(),
    "scaler_scale":       scaler.scale_.tolist(),
    "focal_gamma":        FOCAL_GAMMA,
    "focal_alpha":        FOCAL_ALPHA,
}
config_path = os.path.join(OUTPUT_DIR, "inference_config.json")
with open(config_path, "w") as fp:
    json.dump(inference_config, fp, indent=4)

print(f"Inference config     → {config_path}")
print(f"Console log          → {LOG_FILE}")
print("\nDONE")