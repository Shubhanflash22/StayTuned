import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
from multiprocessing import Pool, cpu_count

"""
STEP 3: Optimized Feature Extraction for Videos (DAiSEE)
-------------------------------------------------------
This script provides an end-to-end pipeline for video datasets. It combines
landmark detection, geometric ratio calculation, and event detection (blinks/yawns).

Key Features:
    - Parallel Processing: Uses multiprocessing to process videos across multiple CPU cores.
    - Event Detection: State-machine logic for cumulative blink and yawn counts.
    - Automated Labeling: Merges per-frame features with DAiSEE dataset labels.
    - Optimized Performance: Configurable frame skipping for faster extraction.
"""

# ================================
# CONFIGURATION
# ================================
DATA_DIRS = {
    "train": r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\DataSet\Train",
    "test": r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\DataSet\Test",
    "validation": r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\DataSet\Validation"
}
LABELS_CSV = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Data\DAiSEE\Labels\AllLabels.csv"
MODEL_PATH = r"C:\Users\shubh\anaconda3\envs\facemesh_env\face_landmarker.task"
OUT_CSV    = "daisee_features.csv"

FRAME_SKIP = 1  # Process every Nth frame (1 = every frame, 2 = half frames)
NUM_WORKERS = max(1, cpu_count() - 2) # Leave some cores for the system

# ================================
# LANDMARK INDICES
# ================================
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [61, 291, 81, 178, 13, 14, 17, 18, 0]
LEFT_IRIS  = 468
RIGHT_IRIS = 473

# ================================
# HELPER FUNCTIONS
# ================================
def get_pt(landmarks, i):
    return np.array([landmarks[i].x, landmarks[i].y])

def calculate_ear(landmarks, eye_idx):
    p = [get_pt(landmarks, i) for i in eye_idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h  = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2.0 * h) if h != 0 else np.nan

def calculate_mar(landmarks):
    p13, p14 = get_pt(landmarks, 13), get_pt(landmarks, 14)
    p81, p178 = get_pt(landmarks, 81), get_pt(landmarks, 178)
    p17, p18 = get_pt(landmarks, 17), get_pt(landmarks, 18)
    p61, p291 = get_pt(landmarks, 61), get_pt(landmarks, 291)
    v1 = np.linalg.norm(p13 - p14)
    v2 = np.linalg.norm(p81 - p178)
    v3 = np.linalg.norm(p18 - p17)
    h  = np.linalg.norm(p61 - p291)
    return (v1 + v2 + v3) / (2.0 * h) if h != 0 else np.nan

def calculate_gaze(landmarks, eye_idx, iris_idx):
    eye_pts = [get_pt(landmarks, i) for i in eye_idx]
    iris_pt = get_pt(landmarks, iris_idx)
    min_x, min_y = np.min(eye_pts, axis=0)
    max_x, max_y = np.max(eye_pts, axis=0)
    h_off = (iris_pt[0] - min_x) / (max_x - min_x) if (max_x - min_x) != 0 else 0.5
    v_off = (iris_pt[1] - min_y) / (max_y - min_y) if (max_y - min_y) != 0 else 0.5
    return h_off, v_off

# ================================
# WORKER INITIALIZATION
# ================================
detector = None
def init_worker():
    """
    Initializes a MediaPipe Face Landmarker instance for each worker process.
    This ensures that each process has its own dedicated detector.
    """
    global detector
    global detector
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

# ================================
# VIDEO PROCESSING WORKER
# ================================
def process_video_task(args):
    """
    Main worker function to process a single video file.
    
    Args:
        args (tuple): (video_path, label_row_dict, split_name)
        
    Returns:
        list: A list of dictionaries containing per-frame features and labels.
    """
    video_path, label_row, split_name = args
    video_path, label_row, split_name = args
    global detector
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
    
    video_data = []
    blink_count = 0
    yawn_count = 0
    eye_closed = False
    mouth_open = False
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Frame Skipping logic
        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)
        
        if result.face_landmarks:
            lms = result.face_landmarks[0]
            
            ear_l = calculate_ear(lms, LEFT_EYE)
            ear_r = calculate_ear(lms, RIGHT_EYE)
            ear = (ear_l + ear_r) / 2.0
            mar = calculate_mar(lms)
            
            g_h_l, g_v_l = calculate_gaze(lms, LEFT_EYE, LEFT_IRIS)
            g_h_r, g_v_r = calculate_gaze(lms, RIGHT_EYE, RIGHT_IRIS)
            g_h = (g_h_l + g_h_r) / 2.0
            g_v = (g_v_l + g_v_r) / 2.0
            
            if ear < 0.2:
                if not eye_closed:
                    blink_count += 1
                    eye_closed = True
            else:
                eye_closed = False
                
            if mar > 0.5:
                if not mouth_open:
                    yawn_count += 1
                    mouth_open = True
            else:
                mouth_open = False
            
            video_data.append({
                "ClipID": label_row['ClipID'],
                "frame": frame_idx,
                "split": split_name,
                "EAR": round(ear, 6),
                "MAR": round(mar, 6),
                "Gaze_H": round(g_h, 6),
                "Gaze_V": round(g_v, 6),
                "BlinkCount": blink_count,
                "YawnCount": yawn_count,
                "Boredom": label_row['Boredom'],
                "Engagement": label_row['Engagement'],
                "Confusion": label_row['Confusion'],
                "Frustration": label_row['Frustration']
            })
            
        frame_idx += 1
        
    cap.release()
    return video_data

# ================================
# MAIN EXECUTION
# ================================
if __name__ == "__main__":
    print(f"Starting optimized extraction with {NUM_WORKERS} workers and FRAME_SKIP={FRAME_SKIP}...")
    
    print("Loading Labels...")
    df_labels = pd.read_csv(LABELS_CSV)
    df_labels.columns = df_labels.columns.str.strip()
    df_labels['ClipID'] = df_labels['ClipID'].str.strip()

    all_tasks = []
    for split, root_dir in DATA_DIRS.items():
        print(f"Searching for videos in {split}...")
        for root, dirs, files in os.walk(root_dir):
            for f in files:
                if f.lower().endswith(('.mp4', '.avi', '.wmv')):
                    match = df_labels[df_labels['ClipID'] == f]
                    if not match.empty:
                        all_tasks.append((os.path.join(root, f), match.iloc[0].to_dict(), split))

    print(f"Total videos to process: {len(all_tasks)}")

    all_features = []
    with Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        results = list(tqdm(pool.imap(process_video_task, all_tasks), total=len(all_tasks)))
        
    print("\nCollating results...")
    for res in results:
        all_features.extend(res)

    print(f"Saving to {OUT_CSV}...")
    df_final = pd.DataFrame(all_features)
    df_final.to_csv(OUT_CSV, index=False)
    print("Successfully completed!")
