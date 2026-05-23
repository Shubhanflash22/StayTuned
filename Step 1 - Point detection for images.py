import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

"""
STEP 1: Facial Landmark Point Detection for Images
--------------------------------------------------
This script processes image datasets to extract specific facial landmark coordinates.
It utilizes MediaPipe's Face Landmarker task to identify 3D coordinates (x, y, z)
for the eyes, mouth, and irises.

Outputs:
    - train_landmarks.csv: Landmark data for the training set.
    - test_landmarks.csv: Landmark data for the test set.
"""

# ================================
# PATHS
# ================================
TRAIN_ROOT = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\Human Faces\train"
TEST_ROOT  = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\Human Faces\test"

OUT_TRAIN = "train_landmarks.csv"
OUT_TEST  = "test_landmarks.csv"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ================================
# MEDIAPIPE FACE LANDMARKER SETUP
# ================================
base_options = python.BaseOptions(
    model_asset_path=r"C:\Users\shubh\anaconda3\envs\facemesh_env\face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)

# ================================
# LANDMARK INDEX GROUPS
# ================================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 81, 178, 13, 14, 17, 18, 0]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

KEEP_IDX = LEFT_EYE + RIGHT_EYE + MOUTH + LEFT_IRIS + RIGHT_IRIS

# ================================
# COLUMN NAMES
# ================================
cols = ["filename"]
for i in KEEP_IDX:
    cols += [f"p{i}_x", f"p{i}_y", f"p{i}_z"]
cols.append("label")

# ================================
# PROCESS IMAGE
# ================================
def process_image(img_path):
    """
    Reads an image, detects facial landmarks, and extracts specific points of interest.
    
    Args:
        img_path (str): Path to the image file.
        
    Returns:
        list: A list containing [img_path, p1_x, p1_y, p1_z, ..., pN_x, pN_y, pN_z]
              Returns None if no face is detected or image reading fails.
    """
    image = cv2.imread(img_path)
    image = cv2.imread(img_path)
    if image is None:
        return None

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]

    row = [img_path]

    for idx in KEEP_IDX:
        lm = landmarks[idx]
        row.extend([lm.x, lm.y, lm.z])

    return row

# ================================
# BUILD DATASET
# ================================
def build_dataset(root_dir):
    """
    Recursively traverses a directory, processing all images within class-labeled subfolders.
    
    Args:
        root_dir (str): Root directory containing subfolders named by class label.
        
    Returns:
        list: A list of rows, where each row contains image landmarks and its class label.
    """
    data = []
    data = []

    for class_folder in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_folder)
        if not os.path.isdir(class_path):
            continue

        print(f"Processing: {class_folder}")

        for file in tqdm(os.listdir(class_path)):
            if not file.lower().endswith(IMAGE_EXTS):
                continue

            img_path = os.path.join(class_path, file)
            row = process_image(img_path)

            if row is not None:
                row = row + [class_folder]   # add label
                data.append(row)

    return data

# ================================
# RUN TRAIN
# ================================
train_data = build_dataset(TRAIN_ROOT)

df_train = pd.DataFrame(train_data, columns=cols)
df_train.to_csv(OUT_TRAIN, index=False)

print("TRAIN CSV saved")

# ================================
# RUN TEST
# ================================
test_data = build_dataset(TEST_ROOT)

df_test = pd.DataFrame(test_data, columns=cols)
df_test.to_csv(OUT_TEST, index=False)

print("TEST CSV saved")