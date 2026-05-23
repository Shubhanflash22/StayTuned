# StayTuned — Multimodal Attention Detection

**ECE 228 — Machine Learning for Physical Applications**  
**UC San Diego · Team 18 · Spring 2026**  
Shubhan Mital · Shlok Rupesh Bagmar · Shambhavi Singh · Mitali Agrawal

StayTuned estimates whether a student or driver is **attentive** or **distracted** in real time by combining **visual** cues (face geometry, gaze, head pose) and **audio** cues (microphone activity during a lecture). The end goal is a deployable system: a live webcam and microphone feed the same features the models were trained on, and an alert fires when fused attention drops below a threshold.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Repository Structure](#2-repository-structure)
3. [Visual Pipeline (Active Path)](#3-visual-pipeline-active-path)
4. [Audio Pipeline](#4-audio-pipeline)
5. [Alternate Visual Approach (TBD)](#5-alternate-visual-approach-tbd)
6. [Multimodal Fusion (Planned)](#6-multimodal-fusion-planned)
7. [Current Results](#7-current-results)
8. [Requirements & Installation](#8-requirements--installation)
9. [How to Run](#9-how-to-run)
10. [Design Decisions](#10-design-decisions)
11. [Known Limitations & Future Work](#11-known-limitations--future-work)

---

## 1. System Overview

The project is split into independently trainable subsystems that expose continuous scores for a future fusion layer:

```
                    ┌─────────────────────────────────────┐
  microphone  ───►  │  AUDIO COMPONENT                    │
                    │  audio_classifier/                  ├──►  s_audio ∈ [0, 1]
                    │  (Whisper → chunks → ML classifier) │
                    └─────────────────────────────────────┘
                                          │
                                          ▼
                               ┌──────────────────────┐
                               │  Fusion + hysteresis │──►  alert / UI
                               │  (not yet in repo)   │
                               └──────────────────────┘
                                          ▲
                    ┌─────────────────────────────────────┐
  webcam      ───►  │  VIDEO COMPONENT                    │
                    │  Steps 1–5 (MediaPipe + BiLSTM)     ├──►  s_video ∈ [0, 1]
                    │  OR TBD/ CNN ensemble (PyTorch)     │
                    └─────────────────────────────────────┘
```

| Component | Technology | Training data | Output artifact |
| :--- | :--- | :--- | :--- |
| **Video (primary)** | MediaPipe landmarks → 10 geometric features → BiLSTM | DAiSEE video dataset | `results_attention/bilstm_attention.keras`, `inference_config.json` |
| **Video (alternate)** | Dlib HOG crop → ResNet / AlexNet / VGG / FaceNet ensemble | Human Faces images + DAiSEE frames | `models/*.pth` (when trained) |
| **Audio** | Whisper transcripts → 30–60 s chunks → ~75 audio features → LR / RF | Team-recorded lecture audio | `model_output/trained_model.joblib` |
| **Fusion** | Weighted combination + temporal hysteresis | — | Planned: `s_fused ≈ 0.6·s_video + 0.4·s_audio` |

**What is in this repo today:** the full geometric visual pipeline (Steps 1–5), trained BiLSTM weights and evaluation under `results_attention/`, and the complete audio preprocessing + training stack under `audio_classifier/`. Fusion, hardware alerts, and a production UI are described in the project proposal but not implemented here yet.

---

## 2. Repository Structure

```
StayTuned/
│
├── Step 1 - Point detection for images.py      # Landmarks on static images
├── Step 2 - EAR MAR Gaze ratios for images.py    # EAR / MAR / gaze from landmarks
├── Step 3 - Feature extraction for videos.py     # Video features (no head pose)
├── Step 4 - Complete Visual data.py              # Full video features + head pose (DAiSEE)
├── Step 5 - ML Model.py                          # BiLSTM training & evaluation
│
├── results_attention/                            # Step 5 outputs (model + metrics)
│   ├── bilstm_attention.keras
│   ├── inference_config.json
│   ├── best_model.keras
│   ├── summary.csv
│   └── train/ | val/ | test/                     # per-split predictions & plots
│
├── audio_classifier/                               # Audio subsystem (see its README)
│   ├── audioconverter.py                         # 6-stage preprocessing pipeline
│   ├── feature_extractor.py
│   ├── train_model.py
│   ├── temporal_smoothing.py
│   └── README.md                                 # Detailed audio documentation
│
├── TBD/                                          # Alternate CNN-based visual path
│   ├── Facial feature extractor.py               # ResNet + AlexNet + VGG + FaceNet ensemble
│   └── Facial feature extractor README.md
│
├── README.md                                     # This file — full project overview
└── README_Visual.md                              # Visual-only deep dive (Steps 1–5)
```

**External data (not in repo):**

- **DAiSEE** — 10-second `.avi` clips with Boredom, Engagement, Confusion, Frustration labels (0–3). Used for the geometric + BiLSTM path.
- **Human Faces** — six labelled image folders (`Closed`, `Drowsy`, `yawn`, etc.) for Steps 1–2 and the CNN ensemble path.
- **Team audio** — per-person folders under `audio/<Name>/` with filename-encoded labels (`focused`, `talking`, etc.).
- **MediaPipe model** — `face_landmarker.task` (download from MediaPipe; path configured in Step scripts).

---

## 3. Visual Pipeline (Active Path)

The **primary visual approach** does not train end-to-end on pixels. It extracts interpretable geometric features per frame, then trains a **Bidirectional LSTM** on short temporal windows. This matches what a live deployment can compute from a webcam without DAiSEE labels.

### Pipeline steps

| Step | Script | Purpose | Key outputs |
| :--- | :--- | :--- | :--- |
| **1** | `Step 1 - Point detection for images.py` | MediaPipe Face Landmarker on static images; 21 keypoints (eyes, mouth, irises) | `train_landmarks.csv`, `test_landmarks.csv` |
| **2** | `Step 2 - EAR MAR Gaze ratios for images.py` | EAR (blink), MAR (yawn), normalized gaze offsets from landmarks | `ear_mar_dataset.csv` |
| **3** | `Step 3 - Feature extraction for videos.py` | DAiSEE videos: parallel CPU extraction, blink/yawn state machines, optional frame skip | Raw feature parquets per split |
| **4** | `Step 4 - Complete Visual data.py` | Everything in Step 3 **plus** 3D head pose (PnP yaw/pitch/roll, yaw velocity, geometric AttentionScore) | `daisee_features_train.parquet`, `_validation.parquet`, `_test.parquet` |
| **5** | `Step 5 - ML Model.py` | Binary attention classifier: sliding windows → BiLSTM v2 → metrics & live inference config | `results_attention/` |

Steps 1–2 validate feature math on the **Human Faces** image set. Steps 3–4 scale to **DAiSEE**. Step 5 is the production-oriented model.

### Per-frame features (10 model inputs)

After Step 4, each frame has geometric features only — no raw labels in the model:

| Feature | Description |
| :--- | :--- |
| **EAR** | Eye Aspect Ratio — eye closure / drowsiness |
| **MAR** | Mouth Aspect Ratio — yawning |
| **Gaze_H / Gaze_V** | Iris position normalized within eye box (0–1) |
| **BlinkRate / YawnRate** | Cumulative events per second (state-machine counters) |
| **Yaw / Pitch / Roll** | Head pose (degrees) via `cv2.solvePnP` on 6-point 3D face model |
| **YawVelocity** | Rolling mean absolute change in yaw |

`AttentionScore` (geometric proxy for head toward camera) is stored in parquet for analysis but **excluded from training** to avoid label leakage.

### Ground truth (DAiSEE → binary Attention)

The four DAiSEE columns are combined once into a composite score, then binarised. Labels are **never** passed to the model:

```
score = 0.40 × Engagement
      + 0.30 × (3 − Boredom)
      + 0.15 × (3 − Confusion)
      + 0.15 × (3 − Frustration)

Attention = 1  if score ≥ T_label  else  0
```

**Current `T_label = 2.5`** (in `Step 5 - ML Model.py`). At the older threshold 1.8, ~90% of windows were labelled attentive, so the model could cheat by always predicting 1. At 2.5, the split is roughly balanced (~55–65% positive), giving a usable learning signal.

After labelling, these columns are dropped: `Boredom`, `Engagement`, `Confusion`, `Frustration`, `AttentionScore`.

### Sequence building (BiLSTM v2)

- **Window:** 300 frames (~10 s at 30 fps) → 10 timesteps × 30 frames; each timestep = mean of its 30 frames across the 10 features.
- **Training stride:** 5 frames (dense overlap, ~10× more samples than one sequence per clip).
- **Val / test stride:** 15 frames (less redundant evaluation windows).
- **Window label:** majority vote of frame-level `Attention` inside the window.

### Model architecture

```
Input (batch, 10 timesteps, 10 features)
  └─ BatchNormalization
  └─ Dense(64, relu) + LayerNorm
  └─ BiLSTM(128, return_sequences=True) + Dropout(0.3)
  └─ BiLSTM(64) + Dropout(0.3)
  └─ Dense(64, relu) + BatchNorm + Dropout(0.2)
  └─ Dense(32, relu)
  └─ Dense(1, sigmoid)   → P(Attentive)
```

**Training (v2 vs v1):** Focal Loss (γ=2, α=0.25), StandardScaler on features, class weights, early stopping on **val_macro_f1**, Adam 3e-4 with gradient clipping.

### Two thresholds (do not confuse)

| Threshold | Role | Current value |
| :--- | :--- | :--- |
| **T_label** | Binarises DAiSEE composite score for training targets | **2.5** |
| **T_decision** | Converts sigmoid output to prediction; tuned on val ROC (Youden's J) | **~0.421** (in `inference_config.json`) |

Changing `T_label` relabels the dataset. Changing `T_decision` only shifts precision/recall at inference.

### Live deployment (video score)

1. Load `bilstm_attention.keras` and `inference_config.json`.
2. Run the Step 4 MediaPipe + head-pose pipeline on each frame → 10 values.
3. Keep a rolling buffer of 300 frames.
4. Every 30 new frames, build the 10×10 sequence, apply saved scaler, forward pass.
5. `s_video = sigmoid(output)`; alert if `s_video < T_decision` (or map to binary for fusion).

No DAiSEE columns exist at runtime — by design.

For Step-by-step formulas, plots, and file-level detail, see **`README_Visual.md`**.

---

## 4. Audio Pipeline

The **`audio_classifier/`** folder is a self-contained subsystem that turns raw lecture/student microphone recordings into a binary **attentive / distracted** classifier and a deployable **`s_audio`** score.

### What it does

1. **Convert** — any format → 16 kHz mono WAV (ffmpeg, parallel).
2. **Transcribe** — OpenAI Whisper with word-level timestamps.
3. **Chunk** — split at natural pauses (30–60 s segments; cut at silence midpoint).
4. **Filter** — drop too-short, too-silent, or music-like chunks.
5. **Split** — train/test by **person** (never by chunk) to avoid voice leakage.
6. **Verify** — compare Whisper output to ground-truth PDFs (`content_overlap`, not WER alone).
7. **Features** — ~75 features per chunk (energy, spectral/MFCC, voice activity, pitch via Parselmouth).
8. **Train** — Logistic Regression vs Random Forest with **GroupKFold** by person; save `trained_model.joblib`.
9. **Smooth** — optional centred majority-vote over consecutive chunks (mirrors proposal hysteresis).

### Labels from filenames

| Filename contains | Label |
| :--- | :--- |
| `focused`, `brief` | attentive |
| `talking`, `environment`, `passive`, `distract` | distracted |

### Recording protocol (per person, ~42 min)

Five categories: focused (~12 min), talking (8 min), environmental distraction (8 min), passive disengagement (8 min), brief interruptions (6 min). Use the **laptop built-in mic** to match deployment hardware.

### Public API for fusion / live use

```python
from feature_extractor import extract_features
feats = extract_features("path/to/chunk.wav")
# Load joblib model → probability → s_audio
```

**Full documentation:** [`audio_classifier/README.md`](audio_classifier/README.md) (scripts, folder layout, troubleshooting, RAVDESS validation).

---

## 5. Alternate Visual Approach (TBD)

Under **`TBD/`**, an earlier / parallel **deep learning** path trains four CNNs on **face crops** (Dlib HOG detector → 224×224) with an unweighted softmax ensemble:

- ResNet-50, AlexNet, VGG-16 (ImageNet), FaceNet / InceptionResNetV1 (VGGFace2)
- Training data: Human Faces images + DAiSEE frames (every 10th frame cached as JPEG)
- DAiSEE label: **Engagement ≥ 2** → attentive (simpler than the composite formula in Step 5)

This path optimises for **clip/image classification accuracy** on pixels, not the geometric live feature stream. It is kept for ablation and ensemble comparison; **Steps 1–5 are the deployment-aligned visual stack.**

See **`TBD/Facial feature extractor README.md`** for CONFIG reference, runtimes, and CNN design notes.

---

## 6. Multimodal Fusion (Planned)

Per the project proposal (not yet coded in this repository):

```
s_fused = w_v · s_video + w_a · s_audio     (typical weights: w_v ≈ 0.6, w_a ≈ 0.4)
```

Temporal **hysteresis** on `s_fused` reduces alert flicker (audio `temporal_smoothing.py` prototypes this on chunks). The fusion layer should load:

- Video: `results_attention/bilstm_attention.keras` + `inference_config.json`
- Audio: `model_output/trained_model.joblib` + `extract_features()` from `audio_classifier/feature_extractor.py`

---

## 7. Current Results

### Visual — BiLSTM v2 (`results_attention/summary.csv`)

| Split | Samples | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 5667 | 0.674 | 0.701 | 0.630 | 0.664 | 0.673 | 0.739 |
| Val | 1720 | 0.612 | 0.450 | 0.446 | 0.448 | 0.574 | 0.585 |
| Test | 1723 | 0.616 | 0.649 | 0.491 | 0.559 | 0.609 | 0.650 |

Test confusion matrix (rows = actual, cols = predicted): [[641, 227], [435, 420]] — not attentive vs attentive.

Val metrics are weaker than train (expected with person-level DAiSEE splits and overlapping windows). Test macro-F1 ~0.61 shows the model learns beyond majority-class guessing at `T_label = 2.5`.

### Audio

Metrics depend on collected team data and are written to `audio_classifier/model_output/model_results.txt` after `train_model.py`. **Recall on the distracted class** is the headline metric for this subsystem. Run `python ravdness_verify.py` to validate the feature extractor on RAVDESS (pipeline code check, not attention labels).

---

## 8. Requirements & Installation

### Visual (Steps 1–5)

```bash
pip install mediapipe opencv-python pandas numpy tqdm pyarrow \
            tensorflow scikit-learn matplotlib
```

- Python **3.10+**
- Download **`face_landmarker.task`** and set paths in Step 1–4 scripts
- DAiSEE and Human Faces on disk (paths in scripts are machine-specific — update before running)

### Audio

```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib \
            librosa soundfile pydub praat-parselmouth openai-whisper \
            pdfplumber pypdf reportlab
```

- **ffmpeg** on PATH
- See [`audio_classifier/README.md`](audio_classifier/README.md) for RAVDESS layout and folder structure

### TBD CNN path

```bash
pip install torch torchvision facenet-pytorch dlib opencv-python \
            numpy pandas scikit-learn tqdm Pillow
```

---

## 9. How to Run

### Visual — end-to-end (DAiSEE → trained model)

1. Update `DATA_DIRS`, `LABELS_CSV`, and `MODEL_PATH` in **`Step 4 - Complete Visual data.py`**.
2. Run Step 4 → produces `daisee_features_*.parquet`.
3. Run **`Step 5 - ML Model.py`** → trains, evaluates, writes `results_attention/` (log: `console_output.log`).

Optional: run Steps 1–2 on Human Faces to validate EAR/MAR/gaze; Step 3 if you need video features without head pose.

### Audio — happy path

```bash
cd audio_classifier
python test_setup_helper.py setup    # create person folders
# add recordings under audio/<Person>/
python test_setup_helper.py check    # validate naming
python audioconverter.py
python feature_extractor.py
python train_model.py
python temporal_smoothing.py         # optional
python generate_report.py
```

Or: `python run_all_test.py` for an integrated smoke test.

### Quick validation

```bash
cd audio_classifier
python ravdness_verify.py            # feature pipeline vs RAVDESS
```

---

## 10. Design Decisions

**Why geometric features + LSTM instead of CNNs for deployment?**  
Live inference only needs MediaPipe + OpenCV — no GPU-heavy four-model ensemble. Features are interpretable (blink, yawn, head turn) and align with driver-monitoring literature (EAR/MAR).

**Why drop DAiSEE columns from model inputs?**  
At runtime there are no boredom/engagement annotations. Training on them would be label leakage; the composite formula is used only to construct `Attention`.

**Why speaker-aware splits in audio?**  
Without grouping by person, the model memorises voices instead of attention behaviours.

**Why filename-as-label for audio?**  
Recording protocol encodes category in the name; no separate annotation pass.

**Why two visual stacks?**  
CNN ensemble explores transfer learning on face crops; BiLSTM stack is the path tied to real-time geometric features and DAiSEE temporal labels.

**Why focal loss and macro-F1?**  
Class imbalance and overlapping windows make accuracy and AUC misleading; focal loss focuses on hard examples; macro-F1 penalises ignoring the minority class.

---

## 11. Known Limitations & Future Work

| Area | Limitation | Direction |
| :--- | :--- | :--- |
| **Fusion** | Not implemented | Weighted `s_fused`, hysteresis, alert UI |
| **Video val gap** | Val F1 below train | More data, person-aware CV, calibration |
| **Audio** | Small participant pool (4 people) | Collect more; GroupKFold mitigates but does not fix generalisation |
| **Audio blind spots** | Brief talking while still facing screen; passive silence vs focused micro-vocalisations | Video head pose + gaze (this repo's Step 4–5) |
| **DAiSEE labels** | Clip-level scores applied to every frame in a window | Finer temporal labels or weak supervision |
| **Paths** | Hard-coded Windows paths in scripts | Central config or environment variables |
| **Deployment** | BiLSTM + MediaPipe latency on CPU | Quantisation, frame skip, edge device profiling |
| **CNN path** | Heavy; not wired to `s_video` stream | Distillation or abandon in favour of geometric path |

---

## Related documentation

| Document | Contents |
| :--- | :--- |
| [`README_Visual.md`](README_Visual.md) | Deep dive: Steps 1–5, BiLSTM v2, live deployment |
| [`audio_classifier/README.md`](audio_classifier/README.md) | Full audio pipeline, scripts, troubleshooting |
| [`TBD/Facial feature extractor README.md`](TBD/Facial%20feature%20extractor%20README.md) | CNN ensemble visual path |

---

*Last updated to reflect the repository state: geometric visual pipeline (Steps 1–5) with trained weights in `results_attention/`, audio subsystem in `audio_classifier/`, and planned multimodal fusion.*
