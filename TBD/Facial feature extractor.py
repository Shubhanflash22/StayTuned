"""
StayTuned — Deep Learning Attention Detection
==============================================
Face Detection : Dlib HOG on grayscale (built-in, no model file needed)
Models         : ResNet-50 | AlexNet | VGG-16 (VGGFace arch) | FaceNet (InceptionResNetV1/VGGFace2)
Ensemble       : Mean softmax probability across all 4 models
Training data  : Human Faces images  +  DAiSEE video frames  (combined into one loader)
Test           : Human Faces test images  +  DAiSEE test videos
Metrics        : Precision / Recall / F1  —  per model and ensemble

Install
-------
  pip install torch torchvision facenet-pytorch dlib opencv-python numpy pandas scikit-learn tqdm Pillow
  # dlib on Windows: pip install dlib  (requires cmake — use conda if pip fails)
"""

import os, cv2, dlib, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              classification_report, confusion_matrix)
from tqdm import tqdm

# ============================================================
# DEVICE
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {DEVICE}")

# ============================================================
# CONFIG  —  adjust paths to match your machine
# ============================================================

IMG_TRAIN_ROOT = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\Human Faces\train"
IMG_TEST_ROOT  = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\Human Faces\test"
VID_TRAIN_ROOT = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\DataSet\Train"
VID_TEST_ROOT  = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\DataSet\Test"
DAISEE_LABELS  = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\Labels\AllLabels.csv"

# Frames saved here during training pre-extraction (created automatically)
FRAME_CACHE_DIR = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\frame_cache"

# Trained model weights saved here
MODEL_SAVE_DIR = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\models"

# Image folder → binary label
# 1 = attentive,  0 = inattentive
IMG_LABEL_MAP = {
    "Closed":     0,   # eyes closed  → drowsy
    "Drowsy":     0,
    "yawn":       0,   # yawning      → inattentive
    "no_yawn":    1,
    "Non Drowsy": 1,
    "Open":       1,   # eyes open    → attentive
}

DAISEE_ENG_THRESH = 2   # engagement >= 2  → attentive (1)

INPUT_SIZE  = 224        # all four models accept 224 × 224
BATCH_SIZE  = 32
NUM_EPOCHS  = 10
LR          = 1e-4
FRAME_SAMPLE = 10        # use every Nth frame from each video clip
IMAGE_EXTS   = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
NUM_CLASSES  = 2

os.makedirs(FRAME_CACHE_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR,  exist_ok=True)

# ============================================================
# DLIB HOG FACE DETECTOR  (no extra .dat files needed)
# ============================================================
hog_detector = dlib.get_frontal_face_detector()

# ============================================================
# FACE-CROP HELPER
# Converts BGR frame → greyscale for Dlib HOG detection,
# crops the face from the colour frame, resizes to INPUT_SIZE.
# Falls back to full-frame resize if no face detected.
# ============================================================
def crop_face_dlib(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    dets = hog_detector(gray, 1)          # 1 = upsample once for small faces
    if len(dets) > 0:
        d   = dets[0]
        h_f, w_f = frame_bgr.shape[:2]
        x1  = max(0, d.left())
        y1  = max(0, d.top())
        x2  = min(w_f, d.right())
        y2  = min(h_f, d.bottom())
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size > 0:
            return cv2.resize(roi, (INPUT_SIZE, INPUT_SIZE))
    return cv2.resize(frame_bgr, (INPUT_SIZE, INPUT_SIZE))

# ============================================================
# PYTORCH DATASET
# Accepts a list of (image_path, label) pairs.
# Applies dlib HOG crop + transform at load time.
# ============================================================
class FaceDataset(Dataset):
    def __init__(self, samples, tfm):
        self.samples = samples    # [(path_str, label_int), ...]
        self.tfm     = tfm

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        if bgr is None:
            tensor = torch.zeros(3, INPUT_SIZE, INPUT_SIZE)
            return tensor, label
        face_bgr = crop_face_dlib(bgr)
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img  = Image.fromarray(face_rgb)
        tensor   = self.tfm(pil_img)
        return tensor, label

# ============================================================
# TRANSFORMS
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

# ============================================================
# LOAD DAiSEE LABEL CSV
# ============================================================
daisee_df = pd.read_csv(DAISEE_LABELS, sep=None, engine="python")
daisee_df.columns = daisee_df.columns.str.strip()
daisee_df["ClipID"] = daisee_df["ClipID"].apply(lambda x: os.path.basename(str(x).strip()))
clip_label_map = dict(zip(daisee_df["ClipID"], daisee_df["Engagement"]))
print(f"Loaded {len(clip_label_map)} DAiSEE clip labels")

# ============================================================
# SECTION 1 — Build IMAGE TRAIN sample list
# ============================================================
print("\n" + "="*60)
print("SECTION 1 — Building IMAGE TRAIN sample list")
print("="*60)

img_train_samples = []
for folder_name, label in IMG_LABEL_MAP.items():
    folder_path = os.path.join(IMG_TRAIN_ROOT, folder_name)
    if not os.path.isdir(folder_path):
        print(f"  [WARN] Missing: {folder_path}")
        continue
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(IMAGE_EXTS)]
    for f in files:
        img_train_samples.append((os.path.join(folder_path, f), label))
    print(f"  {folder_name:14s} label={label}  {len(files)} images")

print(f"\n  --> Total image train samples: {len(img_train_samples)}")

# ============================================================
# SECTION 2 — Pre-extract VIDEO TRAIN frames  →  frame_cache
# Saves sampled frames as JPEG so Dataset can read them by path.
# ============================================================
print("\n" + "="*60)
print("SECTION 2 — Pre-extracting VIDEO TRAIN frames to cache")
print("="*60)

vid_train_samples = []
clips_done = 0
clips_skip = 0
train_cache = os.path.join(FRAME_CACHE_DIR, "train")
os.makedirs(train_cache, exist_ok=True)

for person_id in sorted(os.listdir(VID_TRAIN_ROOT)):
    person_path = os.path.join(VID_TRAIN_ROOT, person_id)
    if not os.path.isdir(person_path):
        continue
    for vid_folder in sorted(os.listdir(person_path)):
        vid_folder_path = os.path.join(person_path, vid_folder)
        if not os.path.isdir(vid_folder_path):
            continue
        for vfile in os.listdir(vid_folder_path):
            if not vfile.lower().endswith((".avi", ".mp4")):
                continue
            clip_id = vfile
            if clip_id not in clip_label_map:
                clips_skip += 1
                continue
            engagement   = clip_label_map[clip_id]
            binary_label = 1 if engagement >= DAISEE_ENG_THRESH else 0

            vpath        = os.path.join(vid_folder_path, vfile)
            clip_stem    = Path(vfile).stem
            out_clip_dir = os.path.join(train_cache, person_id, clip_stem)
            os.makedirs(out_clip_dir, exist_ok=True)

            cap   = cv2.VideoCapture(vpath)
            fidx  = 0
            saved = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                fidx += 1
                if fidx % FRAME_SAMPLE != 0:
                    continue
                out_path = os.path.join(out_clip_dir, f"f{fidx:06d}.jpg")
                if not os.path.exists(out_path):           # skip if already extracted
                    cv2.imwrite(out_path, frame)
                vid_train_samples.append((out_path, binary_label))
                saved += 1
            cap.release()
            clips_done += 1
            if clips_done % 200 == 0:
                print(f"  ... {clips_done} clips extracted")

print(f"\n  Clips extracted : {clips_done}  |  Skipped (no label): {clips_skip}")
print(f"  Video train frame samples: {len(vid_train_samples)}")

# ============================================================
# SECTION 3 — Build IMAGE TEST sample list
# ============================================================
print("\n" + "="*60)
print("SECTION 3 — Building IMAGE TEST sample list")
print("="*60)

img_test_samples = []
for folder_name, label in IMG_LABEL_MAP.items():
    folder_path = os.path.join(IMG_TEST_ROOT, folder_name)
    if not os.path.isdir(folder_path):
        print(f"  [WARN] Missing: {folder_path}")
        continue
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(IMAGE_EXTS)]
    for f in files:
        img_test_samples.append((os.path.join(folder_path, f), label))
    print(f"  {folder_name:14s} label={label}  {len(files)} images")

print(f"\n  --> Total image test samples: {len(img_test_samples)}")

# ============================================================
# SECTION 4 — Combine train data and build DataLoader
# ============================================================
print("\n" + "="*60)
print("SECTION 4 — Building combined train DataLoader")
print("="*60)

all_train_samples = img_train_samples + vid_train_samples
print(f"  Total training samples : {len(all_train_samples)}")
print(f"    from images          : {len(img_train_samples)}")
print(f"    from video frames    : {len(vid_train_samples)}")

# Class balance info
y_all = [s[1] for s in all_train_samples]
print(f"  Attentive   (1) : {sum(y_all)}")
print(f"  Inattentive (0) : {len(y_all) - sum(y_all)}")

train_dataset = FaceDataset(all_train_samples, train_transform)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=0, pin_memory=True)

# ============================================================
# SECTION 5 — Define all 4 models
# ============================================================
print("\n" + "="*60)
print("SECTION 5 — Building model architectures")
print("="*60)

# ── ResNet-50 ─────────────────────────────────────────────
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
for param in resnet.parameters():           # freeze backbone
    param.requires_grad = False
for param in resnet.layer4.parameters():    # unfreeze last residual block
    param.requires_grad = True
resnet.fc = nn.Sequential(
    nn.Linear(resnet.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, NUM_CLASSES)
)
resnet = resnet.to(DEVICE)
print("  ResNet-50       built  (backbone frozen except layer4 + head)")

# ── AlexNet ───────────────────────────────────────────────
alexnet = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
for param in alexnet.parameters():
    param.requires_grad = False
alexnet.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(256 * 6 * 6, 512),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(512, NUM_CLASSES),
)
alexnet = alexnet.to(DEVICE)
print("  AlexNet         built  (backbone frozen, new classifier)")

# ── VGG-16  (VGGFace uses VGG architecture — same topology) ──
vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
for param in vgg16.parameters():
    param.requires_grad = False
for param in vgg16.features[-4:].parameters():  # unfreeze last conv block
    param.requires_grad = True
vgg16.classifier = nn.Sequential(
    nn.Linear(512 * 7 * 7, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, NUM_CLASSES),
)
vgg16 = vgg16.to(DEVICE)
print("  VGG-16          built  (last conv block + head trainable)")

# ── FaceNet  (InceptionResNetV1 pretrained on VGGFace2) ───
facenet_backbone = InceptionResnetV1(pretrained="vggface2")
for param in facenet_backbone.parameters():
    param.requires_grad = False
for param in facenet_backbone.block8.parameters():  # unfreeze last inception block
    param.requires_grad = True
# InceptionResNetV1 outputs 512-d embeddings; attach classification head
class FaceNetClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.backbone.classify = False         # raw 512-d embeddings
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, NUM_CLASSES)
        )
    def forward(self, x):
        emb = self.backbone(x)
        return self.head(emb)

facenet = FaceNetClassifier(facenet_backbone).to(DEVICE)
print("  FaceNet/VGGFace2 built (block8 + head trainable)")

model_registry = {
    "ResNet50"  : resnet,
    "AlexNet"   : alexnet,
    "VGG16"     : vgg16,
    "FaceNet"   : facenet,
}

# ============================================================
# SECTION 6 — Training loop  (runs for every model)
# ============================================================
print("\n" + "="*60)
print("SECTION 6 — Training all models")
print("="*60)

criterion = nn.CrossEntropyLoss()

for model_name, model in model_registry.items():
    print(f"\n  ─── Training {model_name} ───")

    # Only optimise parameters that require grad
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss    = 0.0
        correct         = 0
        total           = 0

        for imgs, labels in tqdm(train_loader,
                                  desc=f"    {model_name} Epoch {epoch+1}/{NUM_EPOCHS}",
                                  leave=False):
            imgs   = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds         = outputs.argmax(dim=1)
            correct      += (preds == labels).sum().item()
            total        += imgs.size(0)

        scheduler.step()
        epoch_loss = running_loss / total
        epoch_acc  = correct / total
        print(f"    Epoch {epoch+1:02d} | loss={epoch_loss:.4f} | acc={epoch_acc:.4f}")

    # Save weights
    save_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"  Saved weights → {save_path}")

# ============================================================
# SECTION 7 — Evaluate on IMAGE TEST set
# ============================================================
print("\n" + "="*60)
print("SECTION 7 — Evaluation: IMAGE TEST")
print("="*60)

img_test_dataset = FaceDataset(img_test_samples, test_transform)
img_test_loader  = DataLoader(img_test_dataset, batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=0)

all_labels_img = []
# per-model probability matrices for ensemble
probs_per_model_img = {name: [] for name in model_registry}

for model_name, model in model_registry.items():
    model.eval()

with torch.no_grad():
    for imgs, labels in tqdm(img_test_loader, desc="  Inference (images)"):
        imgs = imgs.to(DEVICE)
        all_labels_img.extend(labels.numpy().tolist())
        for model_name, model in model_registry.items():
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # prob of class 1
            probs_per_model_img[model_name].extend(probs.tolist())

y_true_img = np.array(all_labels_img)

print(f"\n  Test images evaluated: {len(y_true_img)}")
print(f"  {'Model':12s}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
print(f"  {'-'*46}")

# Per-model metrics
all_img_preds = {}
for model_name, prob_list in probs_per_model_img.items():
    y_pred = (np.array(prob_list) >= 0.5).astype(int)
    all_img_preds[model_name] = y_pred
    p = precision_score(y_true_img, y_pred, zero_division=0)
    r = recall_score(y_true_img, y_pred, zero_division=0)
    f = f1_score(y_true_img, y_pred, zero_division=0)
    print(f"  {model_name:12s}  {p:10.4f}  {r:8.4f}  {f:8.4f}")

# Ensemble — mean probability across all 4 models
ensemble_probs_img = np.mean(
    [np.array(probs_per_model_img[n]) for n in model_registry], axis=0)
y_pred_ens_img = (ensemble_probs_img >= 0.5).astype(int)
p_e = precision_score(y_true_img, y_pred_ens_img, zero_division=0)
r_e = recall_score(y_true_img, y_pred_ens_img, zero_division=0)
f_e = f1_score(y_true_img, y_pred_ens_img, zero_division=0)
print(f"  {'ENSEMBLE':12s}  {p_e:10.4f}  {r_e:8.4f}  {f_e:8.4f}")

print(f"\n  Ensemble confusion matrix (rows=actual, cols=predicted):")
cm = confusion_matrix(y_true_img, y_pred_ens_img)
print(f"               Pred 0   Pred 1")
print(f"  Actual 0   {cm[0,0]:>7}  {cm[0,1]:>7}")
print(f"  Actual 1   {cm[1,0]:>7}  {cm[1,1]:>7}")
print(f"\n  Full ensemble report (images):")
print(classification_report(y_true_img, y_pred_ens_img,
                              target_names=["Inattentive","Attentive"]))

# ============================================================
# SECTION 8 — Evaluate on VIDEO TEST set  (clip-level)
# Per-frame predictions are averaged → clip prediction
# ============================================================
print("\n" + "="*60)
print("SECTION 8 — Evaluation: VIDEO TEST (DAiSEE, clip-level)")
print("="*60)

y_true_vid  = []
# Collect per-clip mean prob from each model
clip_probs_per_model = {name: [] for name in model_registry}

for model in model_registry.values():
    model.eval()

clips_eval  = 0
clips_nolab = 0

for person_id in sorted(os.listdir(VID_TEST_ROOT)):
    person_path = os.path.join(VID_TEST_ROOT, person_id)
    if not os.path.isdir(person_path):
        continue
    for vid_folder in sorted(os.listdir(person_path)):
        vid_folder_path = os.path.join(person_path, vid_folder)
        if not os.path.isdir(vid_folder_path):
            continue
        for vfile in os.listdir(vid_folder_path):
            if not vfile.lower().endswith((".avi", ".mp4")):
                continue
            clip_id = vfile
            if clip_id not in clip_label_map:
                clips_nolab += 1
                continue
            engagement   = clip_label_map[clip_id]
            binary_label = 1 if engagement >= DAISEE_ENG_THRESH else 0

            vpath = os.path.join(vid_folder_path, vfile)
            cap   = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                continue

            frame_tensors = []
            fidx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                fidx += 1
                if fidx % FRAME_SAMPLE != 0:
                    continue
                face_bgr  = crop_face_dlib(frame)
                face_rgb  = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
                pil_img   = Image.fromarray(face_rgb)
                tensor    = test_transform(pil_img)
                frame_tensors.append(tensor)
            cap.release()

            if len(frame_tensors) == 0:
                continue

            # Stack frames into a batch
            batch = torch.stack(frame_tensors).to(DEVICE)    # (N, 3, 224, 224)

            with torch.no_grad():
                for model_name, model in model_registry.items():
                    logits = model(batch)
                    probs  = torch.softmax(logits, dim=1)[:, 1]   # prob attentive
                    clip_mean_prob = probs.mean().item()
                    clip_probs_per_model[model_name].append(clip_mean_prob)

            y_true_vid.append(binary_label)
            clips_eval += 1
            if clips_eval % 100 == 0:
                print(f"  ... {clips_eval} clips evaluated")

y_true_vid = np.array(y_true_vid)
print(f"\n  Video clips evaluated : {clips_eval}  |  Skipped (no label): {clips_nolab}")
print(f"  {'Model':12s}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
print(f"  {'-'*46}")

for model_name, prob_list in clip_probs_per_model.items():
    y_pred = (np.array(prob_list) >= 0.5).astype(int)
    p = precision_score(y_true_vid, y_pred, zero_division=0)
    r = recall_score(y_true_vid, y_pred, zero_division=0)
    f = f1_score(y_true_vid, y_pred, zero_division=0)
    print(f"  {model_name:12s}  {p:10.4f}  {r:8.4f}  {f:8.4f}")

ensemble_probs_vid = np.mean(
    [np.array(clip_probs_per_model[n]) for n in model_registry], axis=0)
y_pred_ens_vid = (ensemble_probs_vid >= 0.5).astype(int)
p_e = precision_score(y_true_vid, y_pred_ens_vid, zero_division=0)
r_e = recall_score(y_true_vid, y_pred_ens_vid, zero_division=0)
f_e = f1_score(y_true_vid, y_pred_ens_vid, zero_division=0)
print(f"  {'ENSEMBLE':12s}  {p_e:10.4f}  {r_e:8.4f}  {f_e:8.4f}")

print(f"\n  Ensemble confusion matrix (videos):")
cm_v = confusion_matrix(y_true_vid, y_pred_ens_vid)
print(f"               Pred 0   Pred 1")
print(f"  Actual 0   {cm_v[0,0]:>7}  {cm_v[0,1]:>7}")
print(f"  Actual 1   {cm_v[1,0]:>7}  {cm_v[1,1]:>7}")
print(f"\n  Full ensemble report (videos):")
print(classification_report(y_true_vid, y_pred_ens_vid,
                              target_names=["Inattentive","Attentive"]))

# ============================================================
# SECTION 9 — Combined evaluation (images + videos)
# ============================================================
print("\n" + "="*60)
print("SECTION 9 — Combined Evaluation (Images + Videos)")
print("="*60)

y_true_all    = np.concatenate([y_true_img, y_true_vid])
ens_probs_all = np.concatenate([ensemble_probs_img, ensemble_probs_vid])
y_pred_all    = (ens_probs_all >= 0.5).astype(int)

p_all = precision_score(y_true_all, y_pred_all, zero_division=0)
r_all = recall_score(y_true_all, y_pred_all, zero_division=0)
f_all = f1_score(y_true_all, y_pred_all, zero_division=0)

print(f"\n  Total samples : {len(y_true_all)}  "
      f"(images: {len(y_true_img)}, video clips: {len(y_true_vid)})")
print(f"\n  ENSEMBLE (combined)")
print(f"  Precision : {p_all:.4f}")
print(f"  Recall    : {r_all:.4f}")
print(f"  F1 Score  : {f_all:.4f}")
print(f"\n  Full report:")
print(classification_report(y_true_all, y_pred_all,
                              target_names=["Inattentive","Attentive"]))
print("\n" + "="*60)
print("DONE")
print("="*60)