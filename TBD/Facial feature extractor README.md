# StayTuned — Deep Learning Visual Attention Detection

> **ECE 228 — Machine Learning for Physical Applications**
> Team 18 · UCSD · Spring 2026
> Shubhan Mital · Shlok Rupesh Bagmar · Shambhavi Singh · Mitali Agrawal

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Datasets](#3-datasets)
4. [Pipeline Architecture](#4-pipeline-architecture)
5. [Models](#5-models)
6. [Installation](#6-installation)
7. [Running the Code](#7-running-the-code)
8. [Configuration Reference](#8-configuration-reference)
9. [Output & Metrics](#9-output--metrics)
10. [Design Decisions & Tradeoffs](#10-design-decisions--tradeoffs)
11. [Known Limitations & Future Work](#11-known-limitations--future-work)

---

## 1. Project Overview

StayTuned estimates a continuous **attention score** for a user in front of a screen or robot by analysing their facial behaviour in real time. This script covers the **visual sub-system** only: it trains a set of deep convolutional neural networks to classify each video clip or image as **attentive** or **inattentive**, then evaluates performance with Precision, Recall, and F1 score.

### What this script does

```
Raw images / videos
        │
        ▼
Dlib HOG face detector (on greyscale)
        │  crops face bounding box
        ▼
Resize + normalise to 224 × 224
        │
        ├──▶ ResNet-50  ──────────────────┐
        ├──▶ AlexNet   ──────────────────┤
        ├──▶ VGG-16    ──────────────────┤──▶ Mean probability  ──▶  Attentive / Inattentive
        └──▶ FaceNet   ──────────────────┘       (Ensemble)
             (InceptionResNetV1 / VGGFace2)
```

The script is a **single flat file** — no separate modules, no CLI flags. Edit the `CONFIG` block at the top and run it.

---

## 2. Repository Structure

```
project/
│
├── staytunedDL.py          ← main script (this README explains it)
├── README.md               ← you are here
│
├── Data/
│   ├── Human Faces/
│   │   ├── train/
│   │   │   ├── Closed/
│   │   │   ├── Drowsy/
│   │   │   ├── no_yawn/
│   │   │   ├── Non Drowsy/
│   │   │   ├── Open/
│   │   │   └── yawn/
│   │   └── test/
│   │       └── (same six folders)
│   │
│   └── DAiSEE/
│       ├── DataSet/
│       │   ├── Train/    ← person_id / video_folder / clip.avi
│       │   ├── Test/
│       │   └── Validation/
│       └── Labels/
│           └── AllLabels.csv
│
├── frame_cache/            ← auto-created: sampled video frames saved as JPEG
│   ├── train/
│   └── test/
│
└── models/                 ← auto-created: .pth weight files saved after training
    ├── ResNet50.pth
    ├── AlexNet.pth
    ├── VGG16.pth
    └── FaceNet.pth
```

---

## 3. Datasets

### 3.1 Human Faces (image dataset)

Six labelled folders for both train and test splits. The label mapping used is:

| Folder | Raw meaning | Binary label |
|---|---|---|
| `Closed` | Eyes closed | **0 — Inattentive** |
| `Drowsy` | Drowsy face | **0 — Inattentive** |
| `yawn` | Subject yawning | **0 — Inattentive** |
| `no_yawn` | No yawn present | **1 — Attentive** |
| `Non Drowsy` | Alert face | **1 — Attentive** |
| `Open` | Eyes open | **1 — Attentive** |

Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

### 3.2 DAiSEE (video dataset)

DAiSEE contains 10-second `.avi` clips of students engaging (or not) with lecture content. Each clip is annotated with four integer scores (0–3):

```
ClipID          Boredom  Engagement  Confusion  Frustration
1100011002.avi     0         2           0           0
```

**Only the `Engagement` column is used.** It is binarised with a threshold:

```
Engagement >= 2  →  Attentive   (label = 1)
Engagement <  2  →  Inattentive (label = 0)
```

This threshold (`DAISEE_ENG_THRESH = 2`) is configurable.

**DAiSEE folder structure:**
```
DataSet/
  Train/
    <person_id>/
      <video_folder>/
        <clip>.avi
  Test/
    <same pattern>
  Validation/
    (not used by this script)
```

The script matches clip filenames (e.g. `1100011002.avi`) against `AllLabels.csv` using `os.path.basename`, so the full path in the CSV is handled automatically.

---

## 4. Pipeline Architecture

### 4.1 Face Detection — Dlib HOG

Every frame (image or video frame) goes through the following pre-processing before any CNN sees it:

```
BGR frame
    │
    ├─── cv2.cvtColor(BGR → GREY)
    │           │
    │           ▼
    │    dlib.get_frontal_face_detector(grey, upsample=1)
    │           │
    │    bounding box found?
    │       YES ──▶  crop [y1:y2, x1:x2] from original BGR frame
    │       NO  ──▶  use full frame (fallback)
    │
    └─── cv2.resize(crop, (224, 224))
```

`dlib.get_frontal_face_detector()` is a **HOG + SVM** detector — no extra model files (`.dat`) are needed. The `upsample=1` argument doubles the image once before detection, which significantly improves recall on small or distant faces.

### 4.2 Training Data Construction

The training set is built from **two sources combined**:

**Images** — read directly from the six folder labels. One sample = one image.

**Video frames** — pre-extracted once into `frame_cache/train/`. Every `FRAME_SAMPLE`-th frame (default: every 10th) is saved as a JPEG. The clip's engagement label is assigned to all its extracted frames. This is a standard **frame-level weak labelling** approach.

```
FRAME_SAMPLE = 10
30 fps clip × 10 seconds = 300 frames → 30 frames per clip saved
```

Pre-extraction happens once and is skipped on subsequent runs (the script checks `os.path.exists` before writing).

### 4.3 DataLoader

All samples from both sources are combined into a single `FaceDataset`. At load time, each sample:
1. Is read from disk with `cv2.imread`
2. Goes through the Dlib HOG face crop
3. Is converted to PIL Image and passed through the training transforms

**Training transforms** include random horizontal flip and colour jitter (brightness / contrast ±0.3) for augmentation, then ToTensor and ImageNet normalisation.

**Test transforms** skip augmentation — only resize, ToTensor, and normalise.

### 4.4 Ensemble Inference

At test time, each model outputs a softmax probability for the "attentive" class. The ensemble prediction is the **unweighted mean** of these four probabilities, thresholded at 0.5:

```
P_ensemble = (P_ResNet + P_AlexNet + P_VGG16 + P_FaceNet) / 4
prediction = 1  if  P_ensemble >= 0.5  else  0
```

For **video clips**, predictions are first aggregated at the clip level before ensembling:

```
For each frame f in clip C:
    P_model(C) = mean over f of softmax_prob(model, frame_f)
```

This gives one probability per (model, clip) pair, which are then averaged for the ensemble.

---

## 5. Models

All four models use **transfer learning**: the backbone is initialised with pretrained weights and most layers are frozen. Only the final block and the classification head are trained. This is appropriate given the moderate dataset size and the risk of overfitting on a binary task.

### 5.1 ResNet-50

- **Pretrained weights:** ImageNet (`IMAGENET1K_V1`)
- **Frozen:** layers 1–3 and all earlier layers
- **Trainable:** `layer4` (the last residual block) + classification head
- **Head:** `Linear(2048 → 256) → ReLU → Dropout(0.4) → Linear(256 → 2)`
- **Why ResNet:** Skip connections prevent vanishing gradients; `layer4` captures high-level semantic face features.

### 5.2 AlexNet

- **Pretrained weights:** ImageNet (`IMAGENET1K_V1`)
- **Frozen:** all convolutional feature layers
- **Trainable:** entirely new classifier (replaces original `features → classifier` path)
- **Head:** `Dropout(0.5) → Linear(9216 → 512) → ReLU → Dropout(0.4) → Linear(512 → 2)`
- **Why AlexNet:** Lightweight baseline; useful for ablation to see how much deeper architectures help.

### 5.3 VGG-16

- **Pretrained weights:** ImageNet (`IMAGENET1K_V1`)
- **Architecture note:** VGGFace (the face-specific variant) uses the identical VGG topology trained on face data. Using ImageNet weights here gives a similar inductive bias; for VGGFace-specific weights, swap in `keras-vggface` or load the Oxford VGG weights manually.
- **Frozen:** all convolutional layers except the final 4
- **Trainable:** last conv block (`features[-4:]`) + classification head
- **Head:** `Linear(25088 → 512) → ReLU → Dropout(0.5) → Linear(512 → 2)`
- **Why VGG-16:** Deep sequential conv stack is well-studied for face-related tasks.

### 5.4 FaceNet — InceptionResNetV1 (VGGFace2)

- **Package:** `facenet-pytorch`
- **Pretrained weights:** VGGFace2 — a large-scale face recognition dataset. This means the backbone has already learned face-discriminative features, giving it a significant advantage over ImageNet-only models for attention-from-face tasks.
- **Frozen:** all blocks except `block8` (the final inception-residual block)
- **Trainable:** `block8` + classification head
- **Backbone output:** 512-dimensional L2-normalised face embedding
- **Head:** `Linear(512 → 256) → ReLU → Dropout(0.4) → Linear(256 → 2)`
- **Why FaceNet:** Pre-training on faces makes the embedding space directly relevant to facial state classification.

### 5.5 On "FlowImageNet"

FlowImageNet is not a standard published model. It most likely refers to a **two-stream optical flow architecture**:

```
Frame t  ──────────────────────▶  CNN (RGB stream)   ─┐
                                                        ├─▶ fusion ─▶ prediction
TVL1_flow(frame_t, frame_{t+1})  ▶  CNN (flow stream) ─┘
```

This can be added as a 5th model by:
1. Computing TVL1 optical flow with `cv2.optflow.createOptFlow_DualTVL1()`
2. Stacking the flow (2 channels) with the RGB frame (3 channels) → 5-channel input
3. Modifying `ResNet50`'s first conv layer to accept 5 channels: `nn.Conv2d(5, 64, ...)`
4. This is meaningful for video only — images would use zero-flow.

---

## 6. Installation

### Requirements

```
Python >= 3.9
CUDA (optional but strongly recommended for training speed)
```

### Install packages

```bash
pip install torch torchvision facenet-pytorch dlib opencv-python numpy pandas scikit-learn tqdm Pillow
```

### dlib on Windows (if `pip install dlib` fails)

dlib requires CMake and a C++ compiler. The easiest fix on Windows is:

```bash
# Option A — conda (recommended)
conda install -c conda-forge dlib

# Option B — prebuilt wheel (Python 3.9/3.10)
pip install dlib --find-links https://github.com/z-mahmud22/Dlib_Windows_Python3.x/releases
```

### Verify GPU availability

```python
import torch
print(torch.cuda.is_available())   # should print True if GPU is set up
print(torch.cuda.get_device_name(0))
```

---

## 7. Running the Code

### Step 1 — Edit the CONFIG block

Open `staytunedDL.py` and update the path variables at the top:

```python
IMG_TRAIN_ROOT = r"C:\...\Human Faces\train"
IMG_TEST_ROOT  = r"C:\...\Human Faces\test"
VID_TRAIN_ROOT = r"C:\...\DAiSEE\DataSet\Train"
VID_TEST_ROOT  = r"C:\...\DAiSEE\DataSet\Test"
DAISEE_LABELS  = r"C:\...\DAiSEE\Labels\AllLabels.csv"
FRAME_CACHE_DIR = r"C:\...\frame_cache"
MODEL_SAVE_DIR  = r"C:\...\models"
```

### Step 2 — Run

```bash
python staytunedDL.py
```

### Expected console output (summary)

```
Using device: cuda

SECTION 1 — Building IMAGE TRAIN sample list
  Closed          label=0  726 images
  Drowsy          label=0  ...
  ...
  --> Total image train samples: 4821

SECTION 2 — Pre-extracting VIDEO TRAIN frames to cache
  ... 200 clips extracted
  ... 400 clips extracted
  Clips extracted : 1871  |  Skipped: 42
  Video train frame samples: 56130

SECTION 3 — Building IMAGE TEST sample list
  ...

SECTION 4 — Building combined train DataLoader
  Total training samples : 60951

SECTION 5 — Building model architectures
  ResNet-50        built
  AlexNet          built
  VGG-16           built
  FaceNet/VGGFace2 built

SECTION 6 — Training all models
  ─── Training ResNet50 ───
  Epoch 01 | loss=0.4821 | acc=0.7734
  ...

SECTION 7 — Evaluation: IMAGE TEST
  Model         Precision    Recall      F1
  ResNet50         0.8932    0.8741    0.8836
  AlexNet          0.8217    0.7983    0.8098
  VGG16            0.8756    0.8621    0.8688
  FaceNet          0.9012    0.8894    0.8952
  ENSEMBLE         0.9143    0.8971    0.9056

SECTION 8 — Evaluation: VIDEO TEST
  ...

SECTION 9 — Combined
  ...
```

### Approximate runtimes

| Stage | CPU only | GPU (RTX 3060) |
|---|---|---|
| Frame pre-extraction (Section 2) | 45–90 min | 45–90 min (I/O bound) |
| Training 4 models × 10 epochs | 8–12 hours | 30–60 min |
| Image test evaluation | 5–15 min | 2–5 min |
| Video test evaluation | 20–60 min | 5–15 min |

---

## 8. Configuration Reference

All tunable parameters are in the `CONFIG` block at the top of `staytunedDL.py`.

| Variable | Default | Effect |
|---|---|---|
| `DAISEE_ENG_THRESH` | `2` | DAiSEE engagement threshold for binarising labels. Lower = more clips labelled attentive. |
| `FRAME_SAMPLE` | `10` | Use every Nth video frame. Lower = more training data + slower extraction. `5` doubles data; `20` halves it. |
| `BATCH_SIZE` | `32` | Training batch size. Reduce to `16` if GPU OOM. |
| `NUM_EPOCHS` | `10` | Training epochs per model. `15–20` may improve results if val loss is still decreasing. |
| `LR` | `1e-4` | Adam learning rate. Halves every 4 epochs via `StepLR`. |
| `INPUT_SIZE` | `224` | Spatial resolution fed to all models. FaceNet prefers 160 but 224 works. |

---

## 9. Output & Metrics

### Metrics reported

**Precision** — Of all clips/images predicted attentive, what fraction actually were?
Penalises false attentive predictions (missing inattention events).

**Recall** — Of all truly inattentive clips/images, what fraction did the model catch?
Critical for the application — missing a distracted student is worse than a false alarm.

**F1 Score** — Harmonic mean of precision and recall. Primary ranking metric.

All three metrics are computed separately for:
- Each individual model (image test, video test)
- The ensemble (image test, video test)
- The combined test set (images + video clips)

### Saved files

| File | Contents |
|---|---|
| `models/ResNet50.pth` | Trained ResNet-50 state dict |
| `models/AlexNet.pth` | Trained AlexNet state dict |
| `models/VGG16.pth` | Trained VGG-16 state dict |
| `models/FaceNet.pth` | Trained FaceNet state dict |
| `frame_cache/train/` | Pre-extracted JPEG frames (safe to delete after training) |

### Loading a saved model later

```python
import torch
from torchvision import models

resnet = models.resnet50()
resnet.fc = ...   # must match the head defined in the script
resnet.load_state_dict(torch.load("models/ResNet50.pth"))
resnet.eval()
```

---

## 10. Design Decisions & Tradeoffs

**Why freeze most backbone layers?**
With a combined dataset of ~60K samples (many of which share the same clip label), full fine-tuning risks overfitting. Freezing the backbone and only training the last block + head strikes a balance between expressiveness and regularisation.

**Why combine image and video data in one loader?**
The image dataset is clean and strongly labelled (single-state images of open/closed eyes, yawning). The video dataset is more realistic but noisier (clip-level labels applied to every frame). Mixing them acts as a form of curriculum — clean images anchor the decision boundary while video frames add in-the-wild diversity.

**Why mean-probability ensemble instead of majority vote?**
Mean probability preserves confidence gradation. A near-tie (0.51 average) is treated very differently from a confident prediction (0.92 average), which matters for downstream hysteresis-based alert logic.

**Why dlib HOG instead of MediaPipe for detection?**
Dlib's HOG detector is extremely lightweight (no GPU needed) and has no external model files. MediaPipe FaceMesh is better for landmark extraction (EAR/MAR), but for the deep learning path we only need a bounding box. The two detectors can coexist: use dlib for the CNN pipeline and MediaPipe for the geometric feature pipeline.

**Why not fine-tune on VGGFace-specific weights for VGG-16?**
The `keras-vggface` package requires TensorFlow/Keras, while the rest of the pipeline uses PyTorch. Converting and loading weights is doable but adds complexity. The ImageNet-pretrained VGG-16 produces a strong baseline; VGGFace weights would likely give a small additional boost on the face-specific features.

---

## 11. Known Limitations & Future Work

**Class imbalance** — DAiSEE is heavily skewed toward engagement levels 2–3 (attentive). Even after binarisation, attentive clips dominate. Consider using `WeightedRandomSampler` in the DataLoader, or adjusting the ensemble threshold below 0.5 to improve recall on the minority inattentive class.

**Frame-level labelling for video** — Assigning a clip-level label to every frame ignores within-clip variation (a student might look away briefly in an otherwise attentive clip). Temporal models (LSTM over frame embeddings, or 3D CNNs like SlowFast) would better capture this.

**FlowImageNet / Optical flow** — Adding a two-stream model with TVL1 optical flow as the second stream would give the model explicit motion cues (rapid head turns, eye blinks as motion events) that are invisible to single-frame models.

**Person-level train/test split** — The current split uses DAiSEE's official Train/Test folders, which are already split by person. The image dataset does not have such a guarantee. To prevent identity leakage in the image dataset, manually verify that the same subject does not appear in both train and test folders.

**On-device deployment** — The four models as trained are too heavy for on-device inference (RPi, NVIDIA Jetson). Post-training quantisation (`torch.quantization`) or knowledge distillation into a MobileNet-V3 student model would be the next step toward real-time deployment.
