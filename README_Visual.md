# Facial Feature & Head Pose Extraction Pipeline for Attention Analysis

This repository contains a comprehensive 5-step pipeline for extracting geometric facial features, 3D head pose estimation, and sequential attention classification. The end goal is **real-time driver/student distraction detection**: a live webcam feeds the same features the model was trained on, and an alert fires when predicted attention drops to 0.

---

## Pipeline Overview

### Step 1: Raw Landmark Extraction (`Step 1 - Point detection for images.py`)
- **Focus:** Static images — initial face alignment.
- **Action:** Uses **MediaPipe Face Landmarker** to identify 3D coordinates for eyes, mouth, and iris centres.
- **Landmarks tracked:** 21 specific keypoints per face.
- **Output:** `train_landmarks.csv`, `test_landmarks.csv`.

### Step 2: Feature Engineering (`Step 2 - EAR MAR Gaze ratios for images.py`)
- **Focus:** Static images — post-processing.
- **Calculations:**
  - **EAR (Eye Aspect Ratio):** Quantifies eye closure to detect blinking.
  - **MAR (Mouth Aspect Ratio):** Quantifies mouth openness to detect yawning.
  - **Gaze Offset:** Normalises iris centre within the eye bounding box (0.0–1.0).
- **Output:** `ear_mar_dataset.csv`.

### Step 3: Video Feature Extraction (`Step 3 - Feature extraction for videos.py`)
- **Focus:** Video datasets (e.g. DAiSEE).
- **Optimisations:** Parallelises across CPU cores with optional frame skipping.
- **Event detection:** State-machine logic for cumulative blink / yawn counts.
- **Output:** Raw feature parquets mapping frames to target labels.

### Step 4: Complete Visual Data Extraction (`Step 4 - Complete Visual data.py`)
- **Focus:** Large-scale video datasets with 3D head pose.
- **Action:** Integrates standard landmark features with a stateful PnP-based head-pose solver:
  - **Yaw / Pitch / Roll** via `cv2.solvePnP` against a 6-point 3D face model.
  - **Yaw Velocity:** Rolling mean absolute change in yaw.
  - **AttentionScore:** Geometric proxy (head pointing toward camera). Stored in parquet for reference but **excluded from model training** — see Step 5.
- **Also stores:** DAiSEE label columns (Boredom, Engagement, Confusion, Frustration) alongside every frame row. These are used in Step 5 solely to generate the binary training target and are never passed to the model.
- **Output:** `daisee_features_train.parquet`, `daisee_features_validation.parquet`, `daisee_features_test.parquet`.

### Step 5: Machine Learning Model (`Step 5 - ML Model.py`)
- **Focus:** Binary attention classification using a Bidirectional LSTM.

---

## Step 5 — Detailed Design

### Ground Truth Design

The pipeline maintains a clean separation between *what we observe* (camera features) and *what we predict* (attention state):

**1. Ground truth generation**

The 4 DAiSEE label columns are combined via a fixed weighted formula into a single composite score ∈ [0, 3], then binarised:

```
score = 0.40 × Engagement
      + 0.30 × (3 − Boredom)
      + 0.15 × (3 − Confusion)
      + 0.15 × (3 − Frustration)

Attention = 1  if score ≥ 2.4  else  0
```

The threshold of **2.4** is critical. At the naive threshold of 1.8, roughly 90% of clips are labelled attentive — the class is so dominant the model can achieve high accuracy by predicting 1 almost always. At 2.4, the split is approximately 55–65% attentive, producing a genuinely informative learning signal.

**2. Label leakage prevention**

After computing `Attention`, the 4 DAiSEE columns and the geometric `AttentionScore` proxy are permanently dropped. The model never sees them during training or evaluation.

**3. Model inputs — 10 visual features only**

| Feature | Description |
| :--- | :--- |
| **EAR** | Eye Aspect Ratio — eye closure / drowsiness |
| **MAR** | Mouth Aspect Ratio — mouth openness / yawning |
| **Gaze_H** | Horizontal iris offset (0.0–1.0) |
| **Gaze_V** | Vertical iris offset (0.0–1.0) |
| **BlinkRate** | Cumulative blinks per second |
| **YawnRate** | Cumulative yawns per second |
| **Yaw** | Head yaw angle (degrees) |
| **Pitch** | Head pitch angle (degrees) |
| **Roll** | Head roll angle (degrees) |
| **YawVelocity** | Rolling mean absolute change in yaw |

These are exactly the features a live camera pipeline produces — no labels required.

---

### Sequence Building — Overlapping Sliding Windows

Rather than one fixed sequence per clip (which wasted most temporal variation), v2 uses a sliding window approach:

- **Window:** 300 frames (10 seconds) divided into 10 timesteps of 30 frames each. Each timestep is summarised by the feature-column means of its 30 frames.
- **Training stride:** 5 frames — dense overlap maximises sample count and temporal coverage (~10× more samples than v1).
- **Val / Test stride:** 15 frames — sparser overlap reduces redundancy in evaluation metrics.
- **Label per window:** Majority vote of all frame-level `Attention` labels inside the window.
- **Short clips:** Padded with zeros and used as a single sequence.

---

### Model Architecture — BiLSTM v2

```
Input (10 × 10)
  └─ BatchNormalization          ← stabilises inter-feature scale differences
  └─ Dense(64, relu) + LayerNorm ← projects to richer representation
  └─ BiLSTM(128, return_seq=True) + Dropout(0.3)
  └─ BiLSTM(64,  return_seq=False) + Dropout(0.3)
  └─ Dense(64, relu) + BatchNorm + Dropout(0.2)
  └─ Dense(32, relu)
  └─ Dense(1, sigmoid)           ← P(Attentive)
```

**Why BiLSTM over Transformer?**
For short sequences (T = 10 timesteps), Transformers have a higher parameter count with little benefit — BiLSTM's temporal locality inductive bias is a better fit and trains faster with less data.

---

### Training Improvements (v2 vs v1)

| Component | v1 | v2 | Reason |
| :--- | :--- | :--- | :--- |
| Label threshold | 1.8 (90% positive) | **2.4 (~60% positive)** | Removes class dominance |
| Sequences | 1 per clip (5,481 train) | **Sliding window (~50k+ train)** | More data, richer temporal coverage |
| Loss | Binary cross-entropy | **Focal Loss (γ=2, α=0.25)** | Down-weights easy majority examples |
| Input normalisation | None inside model | **BatchNorm on input layer** | Handles feature scale mismatch |
| Early stopping monitor | val_auc | **val_macro_f1** | Penalises ignoring minority class |
| Optimiser | Adam 5e-4 | **Adam 3e-4 + gradient clipping** | More stable convergence |
| Architecture | 2× BiLSTM, no input proj | **Input BN + projection + 2× BiLSTM + BN head** | Better gradient flow |

---

### Two Thresholds — Do Not Confuse

**Labelling threshold (T_label = 2.4)**
Converts the composite DAiSEE score to the binary training target. Changing this re-labels the entire dataset and shifts class balance. Applied once, before any model code runs.

**Decision threshold (T_decision)**
Converts the model's sigmoid output probability to a final binary prediction. Optimised at inference time on the validation ROC curve using Youden's J statistic (maximises TPR − FPR). Changing this adjusts the precision/recall trade-off without touching the training data.

---

### Output Structure

```
results_attention/
├── train/
│   ├── predictions.csv        ← ClipID, y_true, y_pred, prob (per window)
│   ├── metrics.json
│   ├── confusion_matrix.png
│   ├── pr_curve.png
│   └── score_distribution.png
├── val/
│   └── (same files)
├── test/
│   └── (same files)
├── bilstm_attention.keras     ← Saved model
├── inference_config.json      ← Scaler params + all config for live inference
├── best_model.keras           ← Best checkpoint (by val_macro_f1)
├── training_curves.png        ← Loss, AUC, Macro F1, Recall across epochs
├── roc_curve.png
├── summary.csv                ← Accuracy / F1 / AUC across all splits
└── console_output.log         ← Full console output saved to file
```

---

### Live Deployment

This model is designed to generalise to real-time webcam inference:

1. Load `bilstm_attention.keras` and `inference_config.json` once at startup.
2. Apply the Step 4 MediaPipe pipeline to each incoming frame → 10 feature values.
3. Maintain a rolling buffer of the last `window_frames` (300) frames.
4. Every `step_frames` (30) new frames, compute the 10-timestep sequence, apply the saved scaler, and run a forward pass.
5. If `sigmoid output > decision_threshold` → Attentive; otherwise → trigger alert.

The 4 DAiSEE label columns are absent in production — which is precisely why they are excluded from model inputs during training.

---

## Requirements

- Python 3.10+
- `mediapipe` (Vision Task API)
- `opencv-python`
- `pandas`, `numpy`, `tqdm`, `pyarrow`
- `tensorflow` / `keras` ≥ 2.11
- `scikit-learn`, `matplotlib`

---

## Usage

1. Place `face_landmarker.task` in your environment and update dataset paths.
2. Run **Step 4** to generate the three feature parquet files.
3. Run **Step 5** — training, evaluation, and all outputs are fully automated.
4. Full console output is saved automatically to `results_attention/console_output.log`.