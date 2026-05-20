# Facial Feature & Head Pose Extraction Pipeline for Attention Analysis

This repository contains a comprehensive 5-step pipeline for extracting geometric facial features, 3D head pose estimation, and sequential attention classification. The system transforms raw visual data into behavioral and physical metrics suitable for machine learning — specifically for **driver/student distraction detection** from live video.

---

## Pipeline Overview

### 1. Step 1: Raw Landmark Extraction (`Step 1 - Point detection for images.py`)
- **Focus:** Static Images (Initial face alignment).
- **Action:** Uses **MediaPipe Face Landmarker** to identify 3D coordinates for eyes, mouth, and iris centers.
- **Landmarks Tracked:** 21 specific keypoints per face.
- **Output:** `train_landmarks.csv` and `test_landmarks.csv` containing raw (x, y, z) data.

### 2. Step 2: Feature Engineering (`Step 2 - EAR MAR Gaze ratios for images.py`)
- **Focus:** Static Images (Post-processing).
- **Calculations:**
  - **EAR (Eye Aspect Ratio):** Quantifies eye closure to detect blinking.
  - **MAR (Mouth Aspect Ratio):** Quantifies mouth openness to detect yawning.
  - **Gaze Offset:** Normalizes the iris center position within the eye bounding box (0.0 to 1.0) for gaze direction.
- **Output:** `ear_mar_dataset.csv`.

### 3. Step 3: Video Feature Extraction (`Step 3 - Feature extraction for videos.py`)
- **Focus:** Video Datasets (e.g., **DAiSEE**).
- **Optimizations:** Parallelizes processing across multiple CPU cores with optional frame skipping.
- **Event Detection:** State-machine logic for cumulative blink and yawn counts.
- **Output:** Raw feature parquets mapping frames to target labels.

### 4. Step 4: Complete Visual Data Extraction (`Step 4 - Complete Visual data.py`)
- **Focus:** Large-scale Video Datasets (e.g., **DAiSEE**) with Head Pose.
- **Action:** Integrates standard landmark features with **3D Head Pose Estimation** using a stateful PnP-based solver:
  - **Head Pose (Yaw, Pitch, Roll):** Solved via `cv2.solvePnP` using 6 stable 3D face points mapped to a generic 3D model.
  - **Yaw Velocity:** Rolling average change in yaw over time.
  - **AttentionScore:** A geometric proxy metric (head pointing toward camera). Retained in parquet output but excluded from model training — see Step 5 note.
- **Also stores:** DAiSEE ground-truth label columns (Boredom, Engagement, Confusion, Frustration) alongside each frame row, used exclusively in Step 5 to generate the binary training target.
- **Output:** `daisee_features_train.parquet`, `daisee_features_validation.parquet`, `daisee_features_test.parquet`.

### 5. Step 5: Machine Learning Model (`Step 5 - ML Model.py`)
- **Focus:** Driver attention classification using a Bidirectional LSTM.

#### Ground Truth Design (Critical)
The pipeline makes a clean separation between *what we observe* and *what we predict*:

1. **Ground truth generation:** The 4 DAiSEE label columns (Boredom, Engagement, Confusion, Frustration) are combined via a fixed weighted formula into a single binary `Attention` label (0 = not attentive, 1 = attentive). This is the training target.

2. **Label leakage prevention:** The 4 DAiSEE label columns and the geometric `AttentionScore` proxy are **dropped** before any model training. The model never sees them.

3. **Model inputs (10 visual features only):**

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
| **YawVelocity** | Rolling mean of absolute yaw change |

These 10 features are exactly what a live camera pipeline would produce in deployment — no labels required.

#### Pipeline Steps
- **Smoothing:** Rolling average (window=5 frames) on EAR, MAR, Gaze, and Head Pose features to reduce high-frequency noise.
- **Sequence Building:** Each clip becomes a (10 × 10) array — 10 timesteps, each averaging 1 second (30 frames) of facial data. The clip-level label is derived by majority vote.
- **Normalization:** StandardScaler fitted on training data only, applied to val/test.
- **Architecture:** Bidirectional LSTM (BiLSTM) — two stacked BiLSTM layers with L2 regularization, layer normalization, and dropout. BiLSTM is preferred over a pure Transformer for short (10-step) sequences due to lower parameter count and stronger inductive bias on temporal locality.
- **Class Balancing:** `compute_class_weight("balanced")` applied during training.
- **Threshold Tuning:** Decision threshold optimized on the validation ROC curve using Youden's J statistic (maximizes TPR − FPR).

#### Output Structure
```
results_attention/
├── train/
│   ├── predictions.csv        # ClipID, y_true, y_pred, prob
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── pr_curve.png
├── val/
│   ├── predictions.csv
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── pr_curve.png
├── test/
│   ├── predictions.csv
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── pr_curve.png
├── bilstm_attention.keras     # Saved model
├── scaler_params.json         # Scaler + config for live inference
├── training_curves.png
├── roc_curve.png
├── summary.csv                # Accuracy / F1 / AUC across all splits
└── console_output.log         # Full console output captured to file
```

---

## Technical Details

### Key Metrics Defined

| Metric | Purpose | Threshold Logic |
| :--- | :--- | :--- |
| **EAR** | Drowsiness / Blinking | Blink detected if EAR < 0.2 |
| **MAR** | Fatigue / Yawning | Yawn detected if MAR > 0.5 |
| **Gaze_H / Gaze_V** | Attention direction | 0.0–1.0 normalized iris position |
| **Yaw / Pitch / Roll** | 3D Head Orientation | Via PnP-based 3D alignment |
| **YawVelocity** | Head movement speed | Rolling mean absolute Δyaw |

### Threshold Clarification

The pipeline uses two distinct thresholds that must not be confused:

1. **Labeling Threshold (T_label):**
   - Used in Step 5 to binarize the composite DAiSEE score into ground truth.
   - Composite score range: [0.0, 3.0]. Default threshold: **1.8**.
   - Higher T_label → more conservative positive class (fewer clips labeled attentive).
   - Changing this re-labels the entire dataset and shifts class balance.

2. **Decision Threshold (T_decision):**
   - Used at inference time to convert the model's sigmoid output to a binary prediction.
   - Optimized dynamically on the validation ROC curve using **Youden's J statistic**.
   - Changing this shifts the precision/recall trade-off without relabeling data.

### Live Deployment Context

This model is designed to generalize to **live video inference**. In deployment:
- Step 4's MediaPipe pipeline runs on each webcam frame in real time.
- A sliding window accumulates features over the last 10 seconds.
- The trained BiLSTM (loaded from `bilstm_attention.keras`) predicts every second.
- The scaler parameters (`scaler_params.json`) are loaded once and applied to each window.
- If `Attention = 0`, an alert is triggered.

The 4 DAiSEE label columns will not exist in production — which is precisely why they are excluded from model inputs during training.

---

## Requirements

- Python 3.10+
- `mediapipe` (Vision Task API)
- `opencv-python`
- `pandas`, `numpy`, `tqdm`, `pyarrow`
- `tensorflow` / `keras` >= 2.11
- `scikit-learn`, `matplotlib`

---

## Usage Instructions

1. Ensure `face_landmarker.task` is in your environment path.
2. Update dataset directory paths at the top of each script.
3. Run **Step 4** to generate the three feature parquet files.
4. Run **Step 5** to train the BiLSTM classifier and save all evaluation outputs.
5. All console output from Step 5 is automatically saved to `results_attention/console_output.log`.