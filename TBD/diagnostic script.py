# ============================================================
# STEP 5 — DIAGNOSTIC BASELINE  (XGBoost + RandomForest)
# ============================================================
#
# PURPOSE
# -------
#   Answer one question before touching the BiLSTM again:
#
#     "Do the features contain enough signal to predict attention
#      at all — or is the ~0.55 ROC-AUC a ceiling imposed by the
#      features rather than a modelling deficiency?"
#
# METHOD
# ------
#   Replicate the EXACT same data pipeline as Step_5_ML_Model_v4.py
#   (same labels, same smoothing, same Kalman, same delta features,
#   same window definition, same mean+std aggregation).
#
#   Then instead of a BiLSTM, flatten every window into one row and
#   fit two shallow baselines:
#     • XGBoostClassifier
#     • RandomForestClassifier
#
#   Neither model can use temporal ordering — they see only the
#   per-window aggregate statistics as a flat vector.
#
# HOW TO READ THE RESULTS
# -----------------------
#   Baseline val ROC-AUC ≈ 0.50–0.54
#     → Features carry almost no signal. The label/feature mapping
#       is too weak. Invest in better features or reconsider labels
#       before further BiLSTM tuning.
#
#   Baseline val ROC-AUC ≈ 0.60–0.65
#     → Meaningful signal exists. The BiLSTM should be able to match
#       or beat this once properly tuned. Focus on architecture /
#       training improvements.
#
#   Baseline val ROC-AUC > BiLSTM val ROC-AUC
#     → The sequence model is under-performing relative to a flat
#       model. Something is wrong in training (data leakage, extreme
#       class imbalance, overfitting). Investigate before retraining.
#
# ALSO PRINTS
#   • Feature importances (XGBoost gain, RF mean-decrease-impurity)
#     so you know WHICH features matter most.
#   • Per-feature Spearman correlation with the soft attention label
#     so you can sanity-check individual columns.
#
# ============================================================

import math
import warnings
import os
import sys
import json
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from sklearn.preprocessing   import StandardScaler
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (
    roc_auc_score, accuracy_score, f1_score,
    classification_report, roc_curve, auc,
)
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] xgboost not installed — skipping XGBoost. pip install xgboost")

# ============================================================
# ── MIRROR CONFIG FROM v4 (keep in sync) ─────────────────────
# ============================================================

TRAIN_FILE = "daisee_features_train.parquet"
VAL_FILE   = "daisee_features_validation.parquet"
TEST_FILE  = "daisee_features_test.parquet"

FPS            = 30
WINDOW_FRAMES  = 10 * FPS   # 300 frames
STEP_FRAMES    = FPS        # 30 frames per timestep
N_TIMESTEPS    = WINDOW_FRAMES // STEP_FRAMES   # 10

# Use a wider stride here — we're not data-hungry for shallow models
# and highly overlapping windows would inflate apparent performance.
TRAIN_STRIDE   = 60    # ~2 s between windows (non-overlapping is fine too)
EVAL_STRIDE    = 60    # same for val/test

LABEL_THRESHOLD = 2.5

BASE_FEATURES  = [
    "EAR", "MAR", "Gaze_H", "Gaze_V",
    "BlinkRate", "YawnRate",
    "Yaw", "Pitch", "Roll", "YawVelocity"
]
DELTA_FEATURES = ["dEAR", "dMAR", "dYaw", "dPitch", "dRoll"]
FEATURE_COLUMNS = BASE_FEATURES + DELTA_FEATURES   # 15

# Output directory
OUT_DIR = "results_diagnostic"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Tee logger ────────────────────────────────────────────────
LOG_FILE = os.path.join(OUT_DIR, "diagnostic_output.log")

class TeeLogger:
    def __init__(self, path):
        self.terminal = sys.__stdout__
        self.log      = open(path, "w", buffering=1)
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = TeeLogger(LOG_FILE)
sys.stderr = sys.stdout

# ============================================================
# EULER KALMAN — exact copy from v4
# ============================================================

class EulerKalman:
    def __init__(self, process_noise=1e-3, measure_noise=0.1):
        dt = 1.0
        self.F = np.array([
            [1,0,0,dt, 0, 0],
            [0,1,0, 0,dt, 0],
            [0,0,1, 0, 0,dt],
            [0,0,0, 1, 0, 0],
            [0,0,0, 0, 1, 0],
            [0,0,0, 0, 0, 1],
        ], dtype=np.float64)
        self.H = np.zeros((3,6), dtype=np.float64)
        self.H[0,0] = self.H[1,1] = self.H[2,2] = 1.0
        self.Q = np.eye(6, dtype=np.float64) * process_noise
        self.R = np.eye(3, dtype=np.float64) * measure_noise
        self.x = np.zeros((6,1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self._initialised = False

    def update(self, yaw, pitch, roll):
        z = np.array([[yaw],[pitch],[roll]], dtype=np.float64)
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
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])


def apply_kalman_to_clip(group):
    group = group.sort_values("frame").copy()
    kf    = EulerKalman()
    yaws, pitches, rolls, yaw_vels = [], [], [], []
    vel_buf = deque(maxlen=5)
    for _, row in group.iterrows():
        y_s, p_s, r_s, dy = kf.update(
            float(row["Yaw"]), float(row["Pitch"]), float(row["Roll"]))
        delta = abs(dy)
        if delta > 180.0: delta = 360.0 - delta
        vel_buf.append(delta)
        yaws.append(y_s); pitches.append(p_s)
        rolls.append(r_s); yaw_vels.append(float(np.mean(vel_buf)))
    group["Yaw"]         = yaws
    group["Pitch"]       = pitches
    group["Roll"]        = rolls
    group["YawVelocity"] = yaw_vels
    return group

# ============================================================
# GROUND TRUTH FORMULA — exact copy from v4
# ============================================================

def compute_attention_label(row):
    score = (
        0.40 * row["Engagement"]      +
        0.30 * (3 - row["Boredom"])   +
        0.15 * (3 - row["Confusion"]) +
        0.15 * (3 - row["Frustration"])
    )
    return 1 if score >= LABEL_THRESHOLD else 0

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("DIAGNOSTIC BASELINE — XGBoost + RandomForest")
print("=" * 60)
print("\nLoading data …")

train_df = pd.read_parquet(TRAIN_FILE)
val_df   = pd.read_parquet(VAL_FILE)
test_df  = pd.read_parquet(TEST_FILE)

print(f"  Train: {len(train_df):,} rows   Val: {len(val_df):,}   Test: {len(test_df):,}")

# ── Labels + derived rates ────────────────────────────────────
for df in [train_df, val_df, test_df]:
    df["Attention"]  = df.apply(compute_attention_label, axis=1)
    df["TimeSec"]    = df["frame"] / FPS
    df["BlinkRate"]  = df["BlinkCount"] / (df["TimeSec"] + 1e-6)
    df["YawnRate"]   = df["YawnCount"]  / (df["TimeSec"] + 1e-6)

DROP_COLS = ["Boredom", "Engagement", "Confusion", "Frustration", "AttentionScore"]
for df in [train_df, val_df, test_df]:
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    pos = df["Attention"].mean()
    print(f"  {name}: {pos*100:.1f}% attentive")

# ── Smoothing ─────────────────────────────────────────────────
SMOOTH_COLS = ["EAR", "MAR", "Gaze_H", "Gaze_V"]

def smooth(df):
    for c in SMOOTH_COLS:
        if c in df.columns:
            df[c] = df.groupby("ClipID")[c].transform(
                lambda x: x.rolling(5, min_periods=1).mean())
    if all(c in df.columns for c in ["Yaw", "Pitch", "Roll"]):
        df = df.groupby("ClipID", group_keys=False).apply(apply_kalman_to_clip)
    return df

print("\nSmoothing …")
train_df = smooth(train_df)
val_df   = smooth(val_df)
test_df  = smooth(test_df)

# ── Delta features ────────────────────────────────────────────
_DELTA_SRC = ["EAR", "MAR", "Yaw", "Pitch", "Roll"]

def add_deltas(df):
    for src, dst in zip(_DELTA_SRC, DELTA_FEATURES):
        df[dst] = df.groupby("ClipID")[src].transform(
            lambda x: x.diff().fillna(0))
    return df

print("Adding Δ-features …")
train_df = add_deltas(train_df)
val_df   = add_deltas(val_df)
test_df  = add_deltas(test_df)

# ============================================================
# WINDOW AGGREGATION → flat feature vector
# ============================================================
#
#  For each window we compute, per feature column:
#    mean, std, min, max
#  across all WINDOW_FRAMES raw frames (no timestep splitting).
#
#  This gives 15 × 4 = 60 features per window.
#  Richer than the BiLSTM's per-timestep mean+std because we also
#  include min/max — fine for a flat model, and informative for
#  the feature importance output.
#
# ============================================================

AGG_STATS  = ["mean", "std", "min", "max"]
FLAT_COLS  = [f"{c}_{s}" for c in FEATURE_COLUMNS for s in AGG_STATS]  # 60 features

def build_flat(df: pd.DataFrame, stride: int):
    """Return X (n_windows, 60), y_hard (int), y_soft (float), clip_ids."""
    X, y_soft, y_hard, clip_ids = [], [], [], []

    for clip_id, g in df.groupby("ClipID"):
        g = g.sort_values("frame").reset_index(drop=True)
        n = len(g)

        windows = (
            [(0, min(WINDOW_FRAMES, n))]        # short clip: one padded window
            if n < WINDOW_FRAMES
            else [(s, s + WINDOW_FRAMES)
                  for s in range(0, n - WINDOW_FRAMES + 1, stride)]
        )

        for s, e in windows:
            wf  = g.iloc[s:e][FEATURE_COLUMNS].fillna(0)
            row = []
            for col in FEATURE_COLUMNS:
                v = wf[col]
                row += [v.mean(), v.std(ddof=0), v.min(), v.max()]
            soft = float(g.iloc[s:e]["Attention"].mean())
            X.append(row)
            y_soft.append(soft)
            y_hard.append(int(round(soft)))
            clip_ids.append(clip_id)

    return (np.array(X, dtype=np.float32),
            np.array(y_soft, dtype=np.float32),
            np.array(y_hard, dtype=np.int32),
            clip_ids)

print(f"\nBuilding flat windows (stride={TRAIN_STRIDE} train, {EVAL_STRIDE} eval) …")

X_train, y_train_soft, y_train, ids_train = build_flat(train_df, TRAIN_STRIDE)
X_val,   y_val_soft,   y_val,   ids_val   = build_flat(val_df,   EVAL_STRIDE)
X_test,  y_test_soft,  y_test,  ids_test  = build_flat(test_df,  EVAL_STRIDE)

print(f"  X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")
for name, yy in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"  {name} balance: {yy.mean()*100:.1f}% attentive")

# ── Normalise ─────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# ── Sample weights (mirrors class_weight="balanced") ──────────
sw_train = compute_sample_weight("balanced", y_train)

# ============================================================
# SPEARMAN CORRELATION  (per raw feature vs soft label)
# ============================================================
#   Run BEFORE normalisation (on raw window means).
#   Tells you which individual features correlate with attention,
#   independent of any model.
# ============================================================

print("\n" + "=" * 60)
print("SPEARMAN CORRELATION — window-mean features vs soft label")
print("=" * 60)

# Re-derive raw means for the correlation check (pre-scaled X_train)
X_train_raw, *_ = build_flat(train_df, TRAIN_STRIDE)   # unscaled
mean_cols = [f"{c}_mean" for c in FEATURE_COLUMNS]     # first stat of each feature
mean_idxs = [FLAT_COLS.index(c) for c in mean_cols]

corr_rows = []
for i, col in zip(mean_idxs, FEATURE_COLUMNS):
    r, p = spearmanr(X_train_raw[:, i], y_train_soft)
    corr_rows.append({"Feature": col, "Spearman_r": round(r, 4), "p_value": round(p, 4)})

corr_df = (pd.DataFrame(corr_rows)
             .sort_values("Spearman_r", key=abs, ascending=False)
             .reset_index(drop=True))
print(corr_df.to_string(index=False))
corr_df.to_csv(os.path.join(OUT_DIR, "spearman_correlation.csv"), index=False)

# ============================================================
# CLIP-LEVEL AGGREGATION HELPER
# ============================================================

def clip_metrics(clip_ids, probs, y_hard):
    df_w = pd.DataFrame({"ClipID": clip_ids, "prob": probs, "y": y_hard})
    cdf  = (df_w.groupby("ClipID")
                .agg(prob_mean=("prob","mean"),
                     y_true=("y", lambda x: int(round(x.mean()))))
                .reset_index())
    best_t = 0.5
    c_pred = (cdf["prob_mean"] > best_t).astype(int).values
    c_true = cdf["y_true"].values
    auc_s  = (roc_auc_score(c_true, cdf["prob_mean"])
              if len(np.unique(c_true)) > 1 else float("nan"))
    return {
        "n_clips":   len(cdf),
        "accuracy":  float(accuracy_score(c_true, c_pred)),
        "macro_f1":  float(f1_score(c_true, c_pred, average="macro", zero_division=0)),
        "roc_auc":   float(auc_s),
    }

# ============================================================
# EVALUATION HELPER
# ============================================================

def evaluate_model(name, model, X_tr, y_tr, X_v, y_v, X_te, y_te,
                   ids_tr, ids_v, ids_te):
    print(f"\n{'='*60}")
    print(f"MODEL: {name}")
    print(f"{'='*60}")

    results = {}
    for split, X, y, ids in [
        ("Train", X_tr, y_tr, ids_tr),
        ("Val",   X_v,  y_v,  ids_v),
        ("Test",  X_te, y_te, ids_te),
    ]:
        probs = model.predict_proba(X)[:, 1]
        preds = (probs > 0.5).astype(int)

        auc_s  = (roc_auc_score(y, probs)
                  if len(np.unique(y)) > 1 else float("nan"))
        acc    = accuracy_score(y, preds)
        mf1    = f1_score(y, preds, average="macro", zero_division=0)
        clip_m = clip_metrics(ids, probs, y)

        print(f"\n  [{split}]")
        print(f"    Windows : {len(y):,}")
        print(f"    ROC-AUC : {auc_s:.4f}")
        print(f"    Accuracy: {acc:.4f}")
        print(f"    Macro F1: {mf1:.4f}")
        print(f"    ── Clip-level (n={clip_m['n_clips']}) ──")
        print(f"    Clip AUC: {clip_m['roc_auc']:.4f}")
        print(f"    Clip Acc: {clip_m['accuracy']:.4f}")
        print(f"    Clip MF1: {clip_m['macro_f1']:.4f}")
        print(f"\n{classification_report(y, preds, target_names=['Not Attentive','Attentive'], digits=3)}")

        results[split] = {
            "roc_auc": auc_s, "accuracy": acc, "macro_f1": mf1,
            "clip": clip_m,
        }
    return results

# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("FITTING RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators   = 400,
    max_depth      = 8,        # shallow → less overfit on small dataset
    min_samples_leaf = 10,
    class_weight   = "balanced",
    n_jobs         = -1,
    random_state   = 42,
)
rf.fit(X_train, y_train)

rf_results = evaluate_model(
    "RandomForest",
    rf,
    X_train, y_train, X_val, y_val, X_test, y_test,
    ids_train, ids_val, ids_test,
)

# ── RF feature importances ────────────────────────────────────
rf_imp = pd.DataFrame({
    "Feature":    FLAT_COLS,
    "Importance": rf.feature_importances_,
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print("\nTop 20 RF feature importances:")
print(rf_imp.head(20).to_string(index=False))
rf_imp.to_csv(os.path.join(OUT_DIR, "rf_feature_importance.csv"), index=False)

# ============================================================
# XGBOOST
# ============================================================

xgb_results = {}

if HAS_XGB:
    print("\n" + "=" * 60)
    print("FITTING XGBOOST")
    print("=" * 60)

    pos_frac   = y_train.mean()
    scale_pos  = (1 - pos_frac) / (pos_frac + 1e-9)   # handles imbalance

    xgb = XGBClassifier(
        n_estimators      = 500,
        max_depth         = 5,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = scale_pos,
        eval_metric       = "auc",
        early_stopping_rounds = 30,
        random_state      = 42,
        verbosity         = 0,
        n_jobs            = -1,
    )
    xgb.fit(
        X_train, y_train,
        eval_set   = [(X_val, y_val)],
        verbose    = False,
    )
    print(f"  Best iteration: {xgb.best_iteration}")

    xgb_results = evaluate_model(
        "XGBoost",
        xgb,
        X_train, y_train, X_val, y_val, X_test, y_test,
        ids_train, ids_val, ids_test,
    )

    # ── XGB feature importances ───────────────────────────────
    xgb_imp = pd.DataFrame({
        "Feature":    FLAT_COLS,
        "Importance": xgb.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    print("\nTop 20 XGB feature importances (gain):")
    print(xgb_imp.head(20).to_string(index=False))
    xgb_imp.to_csv(os.path.join(OUT_DIR, "xgb_feature_importance.csv"), index=False)

# ============================================================
# SUMMARY — side-by-side comparison
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

rows = []
for split in ["Train", "Val", "Test"]:
    row = {"Split": split}
    if split in rf_results:
        row["RF_AUC"]      = f"{rf_results[split]['roc_auc']:.4f}"
        row["RF_ClipAUC"]  = f"{rf_results[split]['clip']['roc_auc']:.4f}"
        row["RF_Acc"]      = f"{rf_results[split]['accuracy']:.4f}"
        row["RF_MacroF1"]  = f"{rf_results[split]['macro_f1']:.4f}"
    if split in xgb_results:
        row["XGB_AUC"]     = f"{xgb_results[split]['roc_auc']:.4f}"
        row["XGB_ClipAUC"] = f"{xgb_results[split]['clip']['roc_auc']:.4f}"
        row["XGB_Acc"]     = f"{xgb_results[split]['accuracy']:.4f}"
        row["XGB_MacroF1"] = f"{xgb_results[split]['macro_f1']:.4f}"
    rows.append(row)

summary_df = pd.DataFrame(rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

# ============================================================
# DIAGNOSIS
# ============================================================

print("\n" + "=" * 60)
print("DIAGNOSIS")
print("=" * 60)

val_auc = rf_results.get("Val", {}).get("roc_auc", float("nan"))
if HAS_XGB and "Val" in xgb_results:
    val_auc = max(val_auc, xgb_results["Val"]["roc_auc"])

if val_auc < 0.56:
    print("""
  ⚠  Val ROC-AUC < 0.56 for BOTH flat baselines.
     The features contain very little signal for predicting
     attention as labelled.  Architecture changes to the BiLSTM
     are unlikely to help.  Consider:
       1. Revisiting the label formula / threshold.
       2. Adding richer features (pupil dilation, PERCLOS, etc.).
       3. Using raw DAiSEE labels directly as multi-class target.
""")
elif val_auc < 0.64:
    print("""
  ℹ  Val ROC-AUC 0.56–0.64.
     Weak but real signal in the features.  The BiLSTM should be
     able to reach or exceed this with good temporal modelling.
     If BiLSTM is stuck at ~0.55, investigate training dynamics
     (LR, focal loss tuning, gradient flow) before adding features.
""")
else:
    print("""
  ✓  Val ROC-AUC ≥ 0.64.
     Clear signal in the features.  If the BiLSTM is underperforming
     a flat model, something is wrong in training (data leakage,
     sequence construction, normalisation).  Debug the BiLSTM pipeline.
""")

print(f"\nOutputs saved to: {OUT_DIR}/")
print(f"  spearman_correlation.csv")
print(f"  rf_feature_importance.csv")
if HAS_XGB:
    print(f"  xgb_feature_importance.csv")
print(f"  summary.csv")
print(f"  diagnostic_output.log")
print("\nDONE")