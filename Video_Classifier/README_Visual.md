# Facial Feature & Head Pose Extraction Pipeline for Attention Analysis

**StayTuned visual subsystem** · ECE 228 · Team 18 · UCSD

This folder contains the primary 5-step pipeline for extracting geometric facial features, 3D head pose estimation, and sequential attention classification. The trained BiLSTM is consumed by `Combined/multimodal_attention_detector.py` for offline video analysis and live webcam fusion with the audio classifier.

See also: [`../README.md`](../README.md) · [`../Combined/README_combined.md`](../Combined/README_combined.md)

---

## 📊 Pipeline Overview & Flow

```mermaid
graph TD
    A[Raw Video / Live Webcam] --> B[MediaPipe Face Landmarker]
    B --> C[Extract 478 3D Landmarks]
    
    subgraph Step 4: Complete Feature Extraction
        C --> D1[Facial Geometry Module]
        C --> D2[PnP Head Pose Solver]
        
        D1 --> E1["EAR (Eye Aspect Ratio)"]
        D1 --> E2["MAR (Mouth Aspect Ratio)"]
        D1 --> E3["Gaze (H/V Iris Offsets)"]
        D1 --> E4["Blink & Yawn State Machines"]
        
        D2 --> E5["6 Stable 3D Face Model Points"]
        D2 --> E6["cv2.solvePnP Solver"]
        E6 --> E7["Euler Angles (Yaw, Pitch, Roll)"]
        E6 --> E8["Geometric Attention Score Proxy"]
    end
    
    subgraph Step 5: Preprocessing & Modeling
        E1 & E2 & E3 & E4 --> F1[5-Frame Rolling Mean]
        E7 --> F2[6-State Euler Kalman Filter]
        F2 --> F3[Smoothed Angles & Derived Yaw Velocity]
        
        F1 & F3 --> G[Drop AttentionScore to prevent leakage]
        G --> H[Convert to rate metrics: BlinkRate, YawnRate]
        H --> I[Dynamic FPS Detection from Parquet]
        I --> J[5-Second sliding windows with 5-frame stride]
        J --> K[StandardScaler normalization]
        K --> L[Bidirectional LSTM model]
    end
    
    subgraph Training & Optimization
        L --> M[Focal Loss gamma=2.0, alpha=0.25]
        L --> N[Early stopping on Macro F1]
        L --> O[Validation Youden's J Threshold Tuning]
    end
    
    subgraph Outputs
        O --> P["results_attention/bilstm_attention.keras"]
        O --> Q["results_attention/inference_config.json"]
    end
```

### Step 1: Raw Landmark Extraction (`Step 1 - Point detection for images.py`)
- **Focus:** Static images — initial face alignment.
- **Action:** Uses **MediaPipe Face Landmarker** to identify 3D coordinates for eyes, mouth, and iris centers.
- **Landmarks tracked:** 21 specific keypoints per face.
- **Output:** `train_landmarks.csv`, `test_landmarks.csv`.

### Step 2: Feature Engineering (`Step 2 - EAR MAR Gaze ratios for images.py`)
- **Focus:** Static images — post-processing.
- **Calculations:**
  - **EAR (Eye Aspect Ratio):** Quantifies eye closure to detect blinking.
  - **MAR (Mouth Aspect Ratio):** Quantifies mouth openness to detect yawning.
  - **Gaze Offset:** Normalizes iris center within the eye bounding box (0.0–1.0).
- **Output:** `ear_mar_dataset.csv`.

### Step 3: Video Feature Extraction (`Step 3 - Feature extraction for videos.py`)
- **Focus:** Video datasets (e.g., DAiSEE).
- **Optimizations:** Parallelizes across CPU cores with optional frame skipping.
- **Event detection:** State-machine logic for cumulative blink / yawn counts.
- **Output:** Raw feature parquets mapping frames to target labels.

### Step 4: Complete Visual Data Extraction (`Step 4 - Complete Visual data.py`)
- **Focus:** Large-scale video datasets with 3D head pose estimation.
- **Action:** Integrates standard landmark features with a stateful PnP-based head-pose solver:
  - **Yaw / Pitch / Roll** via `cv2.solvePnP` against a 6-point 3D face model.
  - **Yaw Velocity:** Rolling mean absolute change in yaw.
  - **AttentionScore:** Geometric proxy (head pointing toward camera). Stored in parquet for reference but **excluded from model training** to prevent target leakage.
- **Label Alignment:** Merges per-frame features with DAiSEE label columns (Boredom, Engagement, Confusion, Frustration) to generate the training target in Step 5.
- **Output:** `daisee_features_train.parquet`, `daisee_features_validation.parquet`, `daisee_features_test.parquet`.

### Step 5: Machine Learning Model (`Step 5 - ML Model.py`)
- **Focus:** Binary attention classification using a Bidirectional LSTM (BiLSTM) with 10 visual features.

---

## 📐 Step 4 — Head Pose & Geometric Metrics

To capture facial orientation, the pipeline implements a 3D Perspective-n-Point (PnP) solver mapping 2D landmarks back to a rigid 3D face template.

### 1. 3D reference face points (`MODEL_3D`)
We track 6 stable 3D landmarks (in mm) with the coordinate origin $(0, 0, 0)$ set at the **nose tip**:
- **Nose tip:** $(0.0, 0.0, 0.0)$ (MediaPipe Landmark 1)
- **Chin:** $(0.0, -330.0, -65.0)$ (MediaPipe Landmark 152)
- **Left eye corner:** $(-225.0, 170.0, -135.0)$ (MediaPipe Landmark 263)
- **Right eye corner:** $(225.0, 170.0, -135.0)$ (MediaPipe Landmark 33)
- **Left mouth corner:** $(-150.0, -150.0, -125.0)$ (MediaPipe Landmark 287)
- **Right mouth corner:** $(150.0, -150.0, -125.0)$ (MediaPipe Landmark 57)

### 2. Camera Intrinsics
Since exact camera parameters vary per clip, we approximate the camera matrix $K$ using frame dimensions:
- **Focal Length ($f$):** Approximated as the frame width in pixels.
- **Principal Point ($c_x, c_y$):** Center of the frame.
$$K = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

Using `cv2.solvePnP` with `SOLVEPNP_ITERATIVE` and extrinsic tracking, we obtain the rotation vector $\mathbf{rvec}$ and translate it using Rodrigues' formula to obtain Euler angles: **Yaw**, **Pitch**, and **Roll**.

### 3. Geometric Attention Score
An empirical score in $[0.0, 1.0]$ representing how closely the user's head points to the camera.
$$\text{AttentionScore} = \sqrt{\text{score}_{\text{yaw}} \times \text{score}_{\text{pitch}}}$$
where for axis angle $\theta$ and threshold $T = 20.0^\circ$:
$$\text{score}_{\theta} = \begin{cases} 1.0 & \text{if } |\theta| \le T \\ 0.0 & \text{if } |\theta| \ge 2T \\ 1.0 - \frac{|\theta| - T}{T} & \text{otherwise} \end{cases}$$
> [!NOTE]
> The `AttentionScore` is stored in the parquets but **dropped before model training** because it acts as a direct heuristic proxy, which would cause label leakage.

---

## 🧠 Step 5 — Detailed Model Design

### Ground Truth Design

**1. Ground truth generation**
The 4 DAiSEE label columns are combined via a fixed weighted formula into a single composite score $\in [0, 3]$, then binarized:
$$\text{score} = 0.40 \times \text{Engagement} + 0.30 \times (3 - \text{Boredom}) + 0.15 \times (3 - \text{Confusion}) + 0.15 \times (3 - \text{Frustration})$$
$$\text{Attention} = \begin{cases} 1 & \text{if } \text{score} \ge 2.5 \\ 0 & \text{otherwise} \end{cases}$$
The threshold of **2.5** is critical. At the naive threshold of 1.8, roughly 90% of clips are labeled attentive — the class is so dominant the model can achieve high accuracy by predicting 1 almost always. At 2.5, the split is approximately 55–65% attentive, producing a genuinely informative learning signal.

**2. Label leakage prevention**
After computing `Attention`, the 4 DAiSEE columns and the geometric `AttentionScore` proxy are permanently dropped. The model never sees them during training or evaluation.

**3. Model inputs — 10 visual features only**
These are exactly the features a live camera pipeline produces — no labels or heuristic attention scores required:
1. **EAR:** Eye Aspect Ratio — eye closure / drowsiness
2. **MAR:** Mouth Aspect Ratio — mouth openness / yawning
3. **Gaze_H:** Horizontal iris offset (0.0–1.0)
4. **Gaze_V:** Vertical iris offset (0.0–1.0)
5. **BlinkRate:** Cumulative blinks per second
6. **YawnRate:** Cumulative yawns per second
7. **Yaw:** Head yaw angle (degrees)
8. **Pitch:** Head pitch angle (degrees)
9. **Roll:** Head roll angle (degrees)
10. **YawVelocity:** Rolling mean absolute change in yaw

---

### Preprocessing & Sequence Building

#### 1. Euler Kalman Filter for Pose Smoothing
Instead of a simple rolling mean, a 6-state constant-velocity Kalman filter (tracking yaw, pitch, roll, and their first-order derivatives) is applied per clip to smooth the angles and compute a lag-aware `YawVelocity`:
- **State Vector:** $x = [y, p, r, \dot{y}, \dot{p}, \dot{r}]^T$
- **Process Noise:** $Q = 10^{-3} \cdot I_6$
- **Measurement Noise:** $R = 0.1 \cdot I_3$
- **Speed:** Vectorized NumPy implementation delivers a $\sim50\text{--}100\times$ speedup compared to row-by-row iteration.

#### 2. Dynamic Window Parameters
- **Dynamic FPS Detection:** Inferred from the training parquet's frame indices (median consecutive frame delta).
- **Sequence Duration:** 5.0 seconds. At 30 FPS, this translates to $WINDOW\_FRAMES = 150$.
- **Sequence Steps:** 1.0 second intervals. At 30 FPS, $STEP\_FRAMES = 30$.
- **Timesteps ($T$):** $WINDOW\_FRAMES \div STEP\_FRAMES = 5$ timesteps.
- **Sequence Summary:** Each timestep is summarized by the mean values of the 30 frames within its 1-second block.
- **Stride:** 5 frames for training (dense overlap for data augmentation), and 5 frames for validation/testing.
- **Labeling:** Majority vote of all frame-level `Attention` labels inside the window.

---

### Model Architecture — BiLSTM

The input shape is $(5 \times 10)$, containing 5 timesteps of 10 features.

```
Input (5 × 10)
  └─ BatchNormalization          ← stabilizes inter-feature scale differences (e.g. Yaw vs EAR)
  └─ Dense(64, relu) + LayerNorm ← projects to a richer representation (64 dimensions)
  └─ BiLSTM(128, return_seq=True) + Dropout(0.3)
  └─ BiLSTM(64,  return_seq=False) + Dropout(0.3)
  └─ Dense(64, relu) + BatchNorm + Dropout(0.2)
  └─ Dense(32, relu)
  └─ Dense(1, sigmoid)           ← P(Attentive)
```

**Why BiLSTM?**
For short sequences ($T = 5$), Transformers introduce excessive parameter counts with high risk of overfitting. BiLSTM's temporal locality inductive bias is a perfect fit, training faster and generalizing better on smaller sequence lengths.

---

### Training Configurations

| Component | Setting | Rationale |
| :--- | :--- | :--- |
| **Label threshold ($T_{label}$)** | `2.5` | Balances class distribution (~60% positive) |
| **Loss Function** | **Focal Loss** ($\gamma=2.0, \alpha=0.25$) | Down-weights easy majority examples, focusing gradients on hard boundary cases |
| **Input Normalization** | **Batch Normalization (Input)** | Handles scale mismatches between geometric angles and aspect ratios |
| **Early Stopping Monitor** | `val_macro_f1` (patience=10) | Prevents recall collapse on the minority class |
| **Learning Rate Schedule** | ReduceLROnPlateau (factor=0.5, patience=5) | Drops learning rate dynamically when validation loss plateaus |
| **Optimizer** | Adam ($3 \times 10^{-4}$ + `clipnorm=1.0`) | Prevents exploding gradients during training |

---

### Output Structure

```
results_attention/
├── train/
│   ├── predictions.csv        ← ClipID, y_true, y_pred, raw_probability, confidence_score
│   ├── metrics.json           ← Precision, recall, accuracy, confusion matrix
│   ├── confusion_matrix.png
│   ├── pr_curve.png
│   └── score_distribution.png
├── val/
│   └── (same files)
├── test/
│   └── (same files)
├── bilstm_attention.keras     ← Trained Keras model
├── best_model.keras           ← Best checkpoint (by val_macro_f1)
├── inference_config.json      ← Fitted scaler mean/scale, smoothing thresholds, and model metadata
├── training_curves.png        ← Loss, AUC, Macro F1, Recall across epochs
├── roc_curve.png              ← ROC curve showing Youden's J decision threshold
├── summary.csv                ← Collation of accuracy/precision/recall/macro-F1/AUC across all splits
└── console_output.log         ← TeeLogger output mirror
```

---

### Live Deployment

The trained model is fully equipped for live production webcam inference using `inference_config.json`:
1. **Load once:** Load `bilstm_attention.keras` and `inference_config.json` at startup.
2. **Smooth & Preprocess:**
   - Extract raw eye landmarks (for EAR/MAR/Gaze) and 6 head landmarks (for Yaw/Pitch/Roll) on incoming frames.
   - Smooth the facial metrics with a 5-frame rolling mean.
   - Smooth the head-pose angles and derive velocities using the Kalman Filter parameters stored in `inference_config.json`.
3. **Temporal Buffer:** Maintain a rolling buffer of 150 frames. Every 30 frames (1 second), divide the buffer into 5 blocks of 30 frames, average each block, scale using `scaler_mean` and `scaler_scale`, and shape into a $(1, 5, 10)$ sequence.
4. **Predict:** Run a forward pass. 
   - `raw_probability` = Sigmoid output.
   - `attention_binary` = `1` if `raw_probability >= decision_threshold` else `0`.
   - `confidence_score` = certainty percentage.
5. **Alert:** If predicted attention is 0, trigger warning/alert.

---

## 🛠️ Requirements & Usage

- Python 3.10+
- `mediapipe` (Vision Task API)
- `opencv-python`
- `pandas`, `numpy`, `tqdm`, `pyarrow`
- `tensorflow` / `keras` ≥ 2.11
- `scikit-learn`, `matplotlib`

### Running the pipeline
1. Ensure the `face_landmarker.task` file is in place and update paths in the config.
2. Run **Step 4** to build the Parquet files:
   ```bash
   python "Step 4 - Complete Visual data.py"
   ```
3. Run **Step 5** to train, validate, and evaluate the model:
   ```bash
   python "Step 5 - ML Model.py"
   ```

---

## 🔗 Integration with Multimodal Fusion

For production use and multimodal evaluation, the trained visual classifier is loaded by the `Combined/multimodal_attention_detector.py` script:
- It loads `results_attention/bilstm_attention.keras` (with `compile=False`) and the scaling/smoothing parameters from `results_attention/inference_config.json`.
- It processes real-time webcam streams or offline video files in 5-second intervals.
- The visual attention probability ($s_{video}$) is fused with the audio probability ($s_{audio}$) using the weighted equation:
  $$s_{fused} = 0.85 \times s_{video} + 0.15 \times s_{audio}$$
- The decision threshold for fused classification is set to `0.37` (Status: `Yes` if $s_{fused} \ge 0.37$, else `No`).