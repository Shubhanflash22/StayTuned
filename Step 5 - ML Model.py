# ============================================================
# STEP 5 — VIDEO ATTENTION CLASSIFICATION (TRANSFORMER)
# ============================================================

import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hides TF logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # disables oneDNN message


from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve, roc_curve
)

import tensorflow as tf
from tensorflow.keras import layers, Model

# ============================================================
# OUTPUT DIR
# ============================================================

OUTPUT_DIR = "results_attention_transformer"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# CONFIG
# ============================================================

TRAIN_FILE = "daisee_features_train.parquet"
VAL_FILE   = "daisee_features_validation.parquet"
TEST_FILE  = "daisee_features_test.parquet"

FPS = 30
WINDOW_SIZE = 10

FEATURE_COLUMNS = [
    "EAR", "MAR", "Gaze_H", "Gaze_V",
    "BlinkRate", "YawnRate",
    "Yaw", "Pitch", "Roll", "YawVelocity", "AttentionScore"
]

# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_parquet(TRAIN_FILE)
val_df   = pd.read_parquet(VAL_FILE)
test_df  = pd.read_parquet(TEST_FILE)
print("Data Loaded")

# ============================================================
# FEATURE SMOOTHING (IMPORTANT)
# ============================================================

def smooth(df):
    for c in ["EAR", "MAR", "Gaze_H", "Gaze_V", "Yaw", "Pitch", "Roll", "YawVelocity", "AttentionScore"]:
        df[c] = df.groupby("ClipID")[c].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
    return df

train_df = smooth(train_df)
val_df   = smooth(val_df)
test_df  = smooth(test_df)
print("Data Smoothed")

# ============================================================
# IMPROVED LABEL (ALL 4 DIMENSIONS)
# ============================================================

def label(row):
    score = (
        0.4 * row["Engagement"] +
        0.3 * (3 - row["Boredom"]) +
        0.15 * (3 - row["Confusion"]) +
        0.15 * (3 - row["Frustration"])
    )
    return 1 if score >= 1.8 else 0
# even 2.6 is good

for df in [train_df, val_df, test_df]:
    df["Attention"] = df.apply(label, axis=1)

    df["TimeSec"] = df["frame"] / FPS
    df["BlinkRate"] = df["BlinkCount"] / (df["TimeSec"] + 1e-6)
    df["YawnRate"]  = df["YawnCount"] / (df["TimeSec"] + 1e-6)

# ============================================================
# SEQUENCE CREATION (WINDOW = 10 STEPS)
# ============================================================

def build_sequences(df):
    X, y = [], []

    for clip_id, g in df.groupby("ClipID"):
        g = g.sort_values("frame")

        seq = []
        for i in range(WINDOW_SIZE):
            window = g.iloc[i*FPS:(i+1)*FPS]

            if len(window) == 0:
                feat = [0]*len(FEATURE_COLUMNS)
            else:
                feat = [window[c].mean() for c in FEATURE_COLUMNS]

            seq.append(feat)

        X.append(seq)
        y.append(g["Attention"].iloc[0])

    return np.array(X), np.array(y)

X_train, y_train = build_sequences(train_df)
X_val, y_val     = build_sequences(val_df)
X_test, y_test   = build_sequences(test_df)

print(X_train.shape, X_val.shape, X_test.shape)

# ============================================================
# NORMALIZATION
# ============================================================

T, F = X_train.shape[1], X_train.shape[2]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(-1, T, F)
X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(-1, T, F)
X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(-1, T, F)

# ============================================================
# CLASS WEIGHTS
# ============================================================

cw = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0,1]),
    y=y_train
)

class_weights = {0: cw[0], 1: cw[1]}
print("Class weights:", class_weights)

# ============================================================
# MODEL (Bidirectional LSTM)
# ============================================================

inputs = layers.Input(shape=(T, F))

# LSTM Architecture
x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(inputs)
x = layers.Dropout(0.3)(x)
x = layers.Bidirectional(layers.LSTM(32))(x)

x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============================================================
# TRAINING
# ============================================================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stop]
)

# ============================================================
# THRESHOLD TUNING
# ============================================================

val_probs = model.predict(X_val).flatten()

# Use ROC curve to find the optimal threshold (Youden's J statistic)
fpr, tpr, thresholds = roc_curve(y_val, val_probs)
j_scores = tpr - fpr
best_t = thresholds[np.argmax(j_scores)]
print("Best threshold (Youden's J):", best_t)

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(X, y, name):

    probs = model.predict(X).flatten()
    preds = (probs > best_t).astype(int)

    cm = confusion_matrix(y, preds)

    print("\n", "="*60)
    print(name)
    print("="*60)

    print("Accuracy:", accuracy_score(y, preds))
    print("Precision:", precision_score(y, preds))
    print("Recall:", recall_score(y, preds))
    print("F1:", f1_score(y, preds))
    print("\nConfusion Matrix:\n", cm)

    # SAVE
    pd.DataFrame({
        "y_true": y,
        "y_pred": preds,
        "prob": probs
    }).to_csv(f"{OUTPUT_DIR}/{name}_preds.csv", index=False)

    json.dump({
        "cm": cm.tolist()
    }, open(f"{OUTPUT_DIR}/{name}_metrics.json","w"), indent=4)

    # PLOT
    ConfusionMatrixDisplay(cm).plot()
    plt.title(name)
    plt.savefig(f"{OUTPUT_DIR}/{name}_cm.png")
    plt.close()

# ============================================================
# RUN
# ============================================================

evaluate(X_val, y_val, "VAL")
evaluate(X_test, y_test, "TEST")

# ============================================================
# SAVE MODEL
# ============================================================

model.save(f"{OUTPUT_DIR}/transformer_attention.keras")

print("DONE")