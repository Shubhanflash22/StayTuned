# Facial Feature & Head Pose Extraction Pipeline for Attention Analysis

This repository contains a comprehensive 5-step pipeline for extracting geometric facial features, 3D head pose estimation, and sequential attention classification. The system transforms raw visual data into behavioral and physical metrics suitable for machine learning models (e.g., distraction detection, engagement analysis).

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
  - **Attention Score:** A geometric metric indicating whether the subject is looking directly at the camera/screen.
- **Output:** `daisee_features_train.parquet`, `daisee_features_validation.parquet`, and `daisee_features_test.parquet` (No intermediate CSVs required).

### 5. Step 5: Machine Learning Model (`Step 5 - ML Model.py`)
- **Focus:** Video Attention Classification using Recurrent Neural Networks.
- **Input:** Parquet files generated in Step 4.
- **Features Used:** 11 sequential features: EAR, MAR, Gaze_H, Gaze_V, BlinkRate, YawnRate, Yaw, Pitch, Roll, YawVelocity, and AttentionScore.
- **Feature Engineering:**
  - **Smoothing:** Rolling average (window=5) for EAR, MAR, Gaze, and Head Pose to reduce high-frequency frame noise.
  - **Attention Label Generation:** Combines DAiSEE labels (Engagement, Boredom, Confusion, Frustration) into a single composite binary `Attention` label based on a tunable labeling threshold.
- **Sequence Modeling:** Groups data into 10-step sequences (e.g. averaging features across 1-second/30-frame intervals) to capture temporal dynamics.
- **Architecture:** A Bidirectional LSTM (BiLSTM) network optimized for sequential tabular features.
- **Optimization:** Dynamic decision threshold tuning using Youden's J statistic on the validation ROC curve (optimizes for balanced class representation).
- **Output:** Performance metrics, confusion matrices, prediction outputs, and the trained model (`transformer_attention.keras`).

---

## Technical Details

### Key Metrics Defined:
| Metric | Purpose | Threshold Logic / Calculation |
| :--- | :--- | :--- |
| **EAR** | Drowsiness / Blinking | Blink detected if EAR < 0.2 |
| **MAR** | Fatigue / Yawning | Yawn detected if MAR > 0.5 |
| **Gaze_H / Gaze_V** | Attention direction | 0.0 to 1.0 normalized position of iris |
| **Yaw / Pitch / Roll** | 3D Head Orientation | Calculated via PnP-based 3D alignment |
| **Attention Score** | Geometric line-of-sight | Product of Yaw and Pitch alignment scores |

### Threshold Clarification:
The pipeline utilizes two distinct thresholds, which must not be confused:
1. **Labeling Threshold ($T_{label}$)**:
   - **Where:** Used in `Step 5` during preprocessing (`label()` function).
   - **Purpose:** Converts the multi-dimensional DAiSEE labels (Engagement, Boredom, Confusion, Frustration) into a single composite score ($[0.0, 3.0]$) and binarizes it.
   - **Impact:** Changing $T_{label}$ (e.g. from 1.8 to 2.6) **re-labels the dataset**, altering the ground-truth class distribution and dataset balance (e.g., higher thresholds create a more conservative positive class).
2. **Decision Threshold ($T_{decision}$)**:
   - **Where:** Used in `Step 5` during model evaluation.
   - **Purpose:** Binarizes the model's sigmoid output probability ($[0.0, 1.0]$) to generate final predictions (`y_pred`).
   - **Impact:** Optimized dynamically using **Youden's J statistic** on the validation ROC curve. Changing $T_{decision}$ manages the operating point trade-off between **Precision** and **Recall** for a fixed dataset labeling.

### Requirements:
- Python 3.10+
- `mediapipe` (Vision Task API)
- `opencv-python`
- `pandas`, `numpy`, `tqdm`, `pyarrow`
- `tensorflow` / `keras` (version >= 2.11)
- `scikit-learn`, `matplotlib`

## Usage Instructions:
1. Ensure the `face_landmarker.task` model file is located in your environment.
2. Update the dataset directory paths at the top of the scripts.
3. Run **Step 4** to generate the final train, test, and validation feature sets.
4. Run **Step 5** to train the BiLSTM classifier and save the evaluation metrics.
