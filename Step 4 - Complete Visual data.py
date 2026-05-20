import os
import warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
import math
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
STEP 4: Optimized Feature Extraction for Videos (DAiSEE) — with Head Pose
--------------------------------------------------------------------------
Combines landmark-based features (EAR, MAR, Gaze, Blink, Yawn) with
3-D head-pose estimation (Yaw, Pitch, Roll, Yaw Velocity, Attention Score).

Key Features:
    - Parallel Processing:  Uses multiprocessing across multiple CPU cores.
    - Event Detection:      State-machine logic for cumulative blink / yawn counts.
    - Head Pose Estimation: solvePnP-based yaw / pitch / roll + attention score.
    - Automated Labeling:   Merges per-frame features with DAiSEE labels.
    - Optimized Performance: Configurable frame skipping for faster extraction.
"""

# ================================
# CONFIGURATION
# ================================
DATA_DIRS = {
    "train":      r"C:\Users\shubh\Desktop\Data for 228 proj\DAiSEE\DataSet\Train",
    "test":       r"C:\Users\shubh\Desktop\Data for 228 proj\DAiSEE\DataSet\Test",
    "validation": r"C:\Users\shubh\Desktop\Data for 228 proj\DAiSEE\DataSet\Validation",
}
LABELS_CSV = r"C:\Users\shubh\Desktop\Data for 228 proj\DAiSEE\Labels\AllLabels.csv"
MODEL_PATH = r"C:\Users\shubh\anaconda3\envs\facemesh_env\face_landmarker.task"
OUT_CSV    = "daisee_features.csv"

FRAME_SKIP   = 1                        # 1 = every frame, 2 = every other frame …
NUM_WORKERS  = max(1, cpu_count() - 2)  # Leave some cores for the OS

# ================================
# LANDMARK INDICES  (EAR / MAR / GAZE)
# ================================
LEFT_EYE   = [33, 160, 158, 133, 153, 144]
RIGHT_EYE  = [362, 385, 387, 263, 373, 380]
MOUTH      = [61, 291, 81, 178, 13, 14, 17, 18, 0]
LEFT_IRIS  = 468
RIGHT_IRIS = 473

# ================================
# HEAD-POSE: 3-D MODEL & LANDMARK IDS
# ================================
# 6 stable 3D face points (mm), origin at nose tip
MODEL_3D = np.array([
    (  0.0,    0.0,   0.0),   # nose tip          – landmark 1
    (  0.0, -330.0, -65.0),   # chin              – landmark 152
    (-225.0,  170.0,-135.0),  # left eye corner   – landmark 263
    ( 225.0,  170.0,-135.0),  # right eye corner  – landmark 33
    (-150.0, -150.0,-125.0),  # left mouth corner – landmark 287
    ( 150.0, -150.0,-125.0),  # right mouth corner– landmark 57
], dtype=np.float64)

# Indices into the MediaPipe 478-landmark set that correspond to MODEL_3D rows
POSE_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]


# ================================
# HEAD-POSE ESTIMATOR CLASS
# ================================
class HeadPoseEstimator:
    """
    Stateful PnP-based head-pose estimator.

    Tracks the previous rvec/tvec so consecutive frames can warm-start
    solvePnP, and maintains a rolling yaw buffer for velocity estimation.
    """

    def __init__(self, yaw_thresh: float = 20.0, pitch_thresh: float = 20.0,
                 velocity_window: int = 5):
        self.yaw_thresh   = yaw_thresh
        self.pitch_thresh = pitch_thresh
        self.dist_coeffs  = np.zeros((4, 1), dtype=np.float64)
        self.prev_yaw     = None
        self.prev_rvec    = None
        self.prev_tvec    = None
        self.yaw_buf      = deque(maxlen=velocity_window)

    def estimate(self, image_points: np.ndarray, camera_matrix: np.ndarray) -> dict:
        """
        Parameters
        ----------
        image_points  : (6, 1, 2) float64 pixel coords for POSE_LANDMARK_IDS
        camera_matrix : (3, 3) float64 intrinsic matrix

        Returns
        -------
        dict with keys: success, yaw, pitch, roll, yaw_velocity, attention_score
        """
        use_guess = self.prev_rvec is not None
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_3D, image_points, camera_matrix, self.dist_coeffs,
            rvec=self.prev_rvec.copy() if use_guess else None,
            tvec=self.prev_tvec.copy() if use_guess else None,
            useExtrinsicGuess=use_guess,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return {"success": False, "yaw": np.nan, "pitch": np.nan,
                    "roll": np.nan, "yaw_velocity": np.nan,
                    "attention_score": np.nan}

        self.prev_rvec = rvec
        self.prev_tvec = tvec

        yaw, pitch, roll = self._to_euler(rvec)

        # Yaw velocity (mean absolute change over rolling window)
        if self.prev_yaw is not None:
            delta = abs(yaw - self.prev_yaw)
            if delta > 180.0:
                delta = 360.0 - delta
            self.yaw_buf.append(delta)
        self.prev_yaw   = yaw
        yaw_velocity    = float(np.mean(self.yaw_buf)) if self.yaw_buf else 0.0

        # Geometric attention score: 1.0 = looking straight, 0.0 = fully away
        attention_score = math.sqrt(
            self._axis_score(yaw,   self.yaw_thresh) *
            self._axis_score(pitch, self.pitch_thresh)
        )

        return {
            "success":         True,
            "yaw":             round(yaw,             4),
            "pitch":           round(pitch,           4),
            "roll":            round(roll,            4),
            "yaw_velocity":    round(yaw_velocity,    4),
            "attention_score": round(attention_score, 4),
        }

    # ------------------------------------------------------------------
    def _to_euler(self, rvec):
        """Convert Rodrigues rotation vector to Euler angles (degrees)."""
        R, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy > 1e-6:
            roll  = math.degrees(math.atan2( R[2, 1], R[2, 2]))
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw   = math.degrees(math.atan2( R[1, 0], R[0, 0]))
        else:
            roll  = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw   = 0.0
        return yaw, pitch, roll

    def _axis_score(self, angle: float, thresh: float) -> float:
        a = abs(angle)
        if a <= thresh:         return 1.0
        if a >= 2.0 * thresh:   return 0.0
        return 1.0 - (a - thresh) / thresh


# ================================
# HELPER FUNCTIONS  (EAR / MAR / GAZE)
# ================================
def get_pt(landmarks, i):
    return np.array([landmarks[i].x, landmarks[i].y])

def calculate_ear(landmarks, eye_idx):
    p  = [get_pt(landmarks, i) for i in eye_idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h  = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2.0 * h) if h != 0 else np.nan

def calculate_mar(landmarks):
    p13,  p14  = get_pt(landmarks, 13),  get_pt(landmarks, 14)
    p81,  p178 = get_pt(landmarks, 81),  get_pt(landmarks, 178)
    p17,  p18  = get_pt(landmarks, 17),  get_pt(landmarks, 18)
    p61,  p291 = get_pt(landmarks, 61),  get_pt(landmarks, 291)
    v1 = np.linalg.norm(p13  - p14)
    v2 = np.linalg.norm(p81  - p178)
    v3 = np.linalg.norm(p18  - p17)
    h  = np.linalg.norm(p61  - p291)
    return (v1 + v2 + v3) / (2.0 * h) if h != 0 else np.nan

def calculate_gaze(landmarks, eye_idx, iris_idx):
    eye_pts            = [get_pt(landmarks, i) for i in eye_idx]
    iris_pt            = get_pt(landmarks, iris_idx)
    min_x, min_y       = np.min(eye_pts, axis=0)
    max_x, max_y       = np.max(eye_pts, axis=0)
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
    Each process gets its own dedicated detector (required for multiprocessing).
    """
    global detector
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)


# ================================
# VIDEO PROCESSING WORKER
# ================================
def process_video_task(args):
    """
    Main worker function to process a single video file.

    Parameters
    ----------
    args : tuple
        (video_path, label_row_dict, split_name)

    Returns
    -------
    list of dict
        Per-frame feature rows, each including EAR/MAR/Gaze/Blink/Yawn
        **plus** Yaw/Pitch/Roll/YawVelocity/AttentionScore.
    """
    video_path, label_row, split_name = args
    global detector

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # ---- Build camera intrinsic matrix from frame dimensions ----
    # Uses a standard approximation: focal length ≈ frame width,
    # principal point at the frame centre.
    frame_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    frame_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    focal   = frame_w                          # reasonable approximation
    cam_matrix = np.array([
        [focal,   0,  frame_w / 2.0],
        [0,   focal,  frame_h / 2.0],
        [0,       0,            1.0],
    ], dtype=np.float64)

    # ---- Per-video stateful objects ----
    estimator   = HeadPoseEstimator()          # fresh pose estimator per video
    blink_count = 0
    yawn_count  = 0
    eye_closed  = False
    mouth_open  = False

    video_data = []
    frame_idx  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ---- Frame skipping ----
        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect(mp_image)

        if result.face_landmarks:
            lms = result.face_landmarks[0]

            # ---- EAR / MAR / Gaze ----
            ear_l = calculate_ear(lms, LEFT_EYE)
            ear_r = calculate_ear(lms, RIGHT_EYE)
            ear   = (ear_l + ear_r) / 2.0
            mar   = calculate_mar(lms)

            g_h_l, g_v_l = calculate_gaze(lms, LEFT_EYE,  LEFT_IRIS)
            g_h_r, g_v_r = calculate_gaze(lms, RIGHT_EYE, RIGHT_IRIS)
            g_h = (g_h_l + g_h_r) / 2.0
            g_v = (g_v_l + g_v_r) / 2.0

            # ---- Blink / Yawn state machines ----
            if ear < 0.2:
                if not eye_closed:
                    blink_count += 1
                    eye_closed   = True
            else:
                eye_closed = False

            if mar > 0.5:
                if not mouth_open:
                    yawn_count += 1
                    mouth_open  = True
            else:
                mouth_open = False

            # ---- Head Pose ----
            # Convert normalised landmark coords → pixel coords for solvePnP
            try:
                image_points = np.array(
                    [[[lms[i].x * frame_w, lms[i].y * frame_h]]
                     for i in POSE_LANDMARK_IDS],
                    dtype=np.float64,
                )
                pose = estimator.estimate(image_points, cam_matrix)
            except Exception:
                pose = {"success": False, "yaw": np.nan, "pitch": np.nan,
                        "roll": np.nan, "yaw_velocity": np.nan,
                        "attention_score": np.nan}

            video_data.append({
                # --- Identification ---
                "ClipID":          label_row["ClipID"],
                "frame":           frame_idx,
                "split":           split_name,
                # --- Eye / Mouth metrics ---
                "EAR":             round(ear, 6),
                "MAR":             round(mar, 6),
                # --- Gaze ---
                "Gaze_H":          round(g_h, 6),
                "Gaze_V":          round(g_v, 6),
                # --- Cumulative event counts ---
                "BlinkCount":      blink_count,
                "YawnCount":       yawn_count,
                # --- Head pose (NEW) ---
                "Yaw":             pose["yaw"],
                "Pitch":           pose["pitch"],
                "Roll":            pose["roll"],
                "YawVelocity":     pose["yaw_velocity"],
                "AttentionScore":  pose["attention_score"],
                # --- Labels ---
                "Boredom":         label_row["Boredom"],
                "Engagement":      label_row["Engagement"],
                "Confusion":       label_row["Confusion"],
                "Frustration":     label_row["Frustration"],
            })

        frame_idx += 1

    cap.release()
    return video_data


# ================================
# MAIN EXECUTION
# ================================
if __name__ == "__main__":
    print(f"Starting optimized extraction with {NUM_WORKERS} workers "
          f"and FRAME_SKIP={FRAME_SKIP}...")

    print("Loading labels …")
    df_labels = pd.read_csv(LABELS_CSV)
    df_labels.columns   = df_labels.columns.str.strip()
    df_labels["ClipID"] = df_labels["ClipID"].str.strip()

    all_tasks = []
    for split, root_dir in DATA_DIRS.items():
        print(f"Searching for videos in '{split}' …")
        for root, dirs, files in os.walk(root_dir):
            for f in files:
                if f.lower().endswith((".mp4", ".avi", ".wmv")):
                    match = df_labels[df_labels["ClipID"] == f]
                    if not match.empty:
                        all_tasks.append(
                            (os.path.join(root, f), match.iloc[0].to_dict(), split)
                        )

    print(f"Total videos to process: {len(all_tasks)}")

    with Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        results = list(
            tqdm(pool.imap(process_video_task, all_tasks), total=len(all_tasks))
        )

    print("\nCollating results …")
    all_features = []
    for res in results:
        all_features.extend(res)

    df_final = pd.DataFrame(all_features)

    for split in ("train", "test", "validation"):
        out_path = f"daisee_features_{split}.parquet"
        print(f"Saving {split} split → {out_path}")
        df_final[df_final["split"] == split].to_parquet(out_path, index=False)

    print("✓ Successfully completed!")