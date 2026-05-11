# Facial Feature Extraction Pipeline for Fatigue Analysis

This repository contains a comprehensive 3-step pipeline for extracting geometric facial features (EAR, MAR, Gaze) from images and videos. The system is designed to transform raw visual data into behavioral metrics suitable for machine learning models (e.g., drowsiness detection, engagement analysis).

## Pipeline Overview

### 1. Step 1: Raw Landmark Extraction (`Step 1 - Point detection for images.py`)
- **Focus:** Static Images.
- **Action:** Uses **MediaPipe Face Landmarker** to identify 3D coordinates for eyes, mouth, and iris centers.
- **Landmarks Tracked:** 21 specific points per face.
- **Output:** `train_landmarks.csv` and `test_landmarks.csv` containing raw (x, y, z) data.

### 2. Step 2: Feature Engineering (`Step 2 - EAR MAR Gaze ratios for images.py`)
- **Focus:** Static Images (Post-processing).
- **Calculations:**
  - **EAR (Eye Aspect Ratio):** `(||p1-p5|| + ||p2-p4||) / (2 * ||p0-p3||)`. Detects eye closure.
  - **MAR (Mouth Aspect Ratio):** Normalized vertical/horizontal mouth distance. Detects yawning.
  - **Gaze Offset:** Normalizes the iris center position within the eye bounding box (0.0 to 1.0).
- **Output:** `ear_mar_dataset.csv`.

### 3. Step 3: High-Performance Video Analytics (`Step 3 - Feature extraction for videos.py`)
- **Focus:** Large-scale Video Datasets (e.g., **DAiSEE**).
- **Optimizations:**
  - **Multiprocessing:** Parallelizes processing across all available CPU cores.
  - **Frame Skipping:** Configurable skip rate (e.g., every 2nd frame) for 2x-5x speedup.
- **Event Detection:**
  - **Blink Counter:** Increments when EAR drops below 0.2 and recovers.
  - **Yawn Counter:** Increments when MAR exceeds 0.5.
- **Data Integration:** Merges per-frame features directly with labels from `AllLabels.csv` (Boredom, Engagement, Confusion, Frustration).
- **Output:** `daisee_features.csv` (No intermediate raw files needed).

---

## Technical Details

### Key Metrics Defined:
| Metric | Purpose | Threshold Logic |
| :--- | :--- | :--- |
| **EAR** | Drowsiness / Blinking | Blink detected if EAR < 0.2 |
| **MAR** | Fatigue / Yawning | Yawn detected if MAR > 0.5 |
| **Gaze_H** | Attention (Left/Right) | 0.0 (Left) to 1.0 (Right) |
| **Gaze_V** | Attention (Up/Down) | 0.0 (Up) to 1.0 (Down) |

### Requirements:
- Python 3.10+
- `mediapipe` (Vision Task API)
- `opencv-python`
- `pandas`, `numpy`, `tqdm`

## Usage Instructions:
1. Ensure the `face_landmarker.task` model file is located in your environment.
2. Update the directory paths at the top of each script to point to your local dataset.
3. For large video datasets, run **Step 3** directly to generate a final feature CSV ready for training.
