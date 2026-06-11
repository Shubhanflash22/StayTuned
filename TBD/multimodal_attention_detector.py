import os
import sys
import math
import time
import json
import argparse
import warnings
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import joblib

# Suppress warnings and logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

# Automatically locate and add Conda's ffmpeg to system PATH
FFMPEG_PATHS = [
    r"C:\Users\shubh\anaconda3\envs\datascience_CV\Library\bin",
    r"C:\Users\shubh\anaconda3\envs\robotics\Library\bin",
    r"C:\Users\shubh\anaconda3\Library\bin"
]
for path in FFMPEG_PATHS:
    if os.path.isdir(path):
        os.environ["PATH"] = path + os.pathsep + os.environ["PATH"]
        break

import librosa
import soundfile as sf

# Dynamic import for audio feature_extractor
sys.path.append(str(Path.cwd().parent / "Audio_Classifier"))
# sys.path.append(str(Path(__file__).resolve().parent.parent / "Audio_Classifier"))
try:
    from feature_extractor import extract_features
except ImportError:
    # Fallback to direct import if needed
    extract_features = None

# ============================================================
# CONFIGURATIONS & CONSTANTS
# ============================================================
LEFT_EYE   = [33, 160, 158, 133, 153, 144]
RIGHT_EYE  = [362, 385, 387, 263, 373, 380]
MOUTH      = [61, 291, 81, 178, 13, 14, 17, 18, 0]
LEFT_IRIS  = 468
RIGHT_IRIS = 473
POSE_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

# ============================================================
# FUSION MODE CONFIGURATIONS
# Each entry: (label, video_weight, audio_weight)
#   audio_weight = 0  → pure video  (audio ignored even if available)
#   video_weight = 0  → pure audio  (video score forced to 0.5 default)
# ============================================================
FUSION_MODES = {
    "case1_audio_only":  ("Case 1 – Full Audio, No Video",  0.00, 1.00),
    "case2_video_only":  ("Case 2 – Full Video, No Audio",  1.00, 0.00),
    "case3_equal":       ("Case 3 – 50/50",                 0.50, 0.50),
    "case4_our_weights": ("Case 4 – Our Weights (85/15)",   0.85, 0.15),
}

MODEL_3D = np.array([
    (  0.0,    0.0,   0.0),   # nose tip          – landmark 1
    (  0.0, -330.0, -65.0),   # chin              – landmark 152
    (-225.0,  170.0,-135.0),  # left eye corner   – landmark 263
    ( 225.0,  170.0,-135.0),  # right eye corner  – landmark 33
    (-150.0, -150.0,-125.0),  # left mouth corner – landmark 287
    ( 150.0, -150.0,-125.0),  # right mouth corner– landmark 57
], dtype=np.float64)


# ============================================================
# ONLINE STATEFUL KALMAN FILTER FOR HEAD POSE SMOOTHING
# ============================================================
class EulerKalmanFilter:
    def __init__(self, q_noise=1e-3, r_noise=0.1):
        self.dt = 1.0
        self.F = np.array([
            [1, 0, 0, self.dt,  0,  0],
            [0, 1, 0,  0, self.dt,  0],
            [0, 0, 1,  0,  0, self.dt],
            [0, 0, 0,  1,  0,  0],
            [0, 0, 0,  0,  1,  0],
            [0, 0, 0,  0,  0,  1]
        ], dtype=np.float64)
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.Q = np.eye(6, dtype=np.float64) * q_noise
        self.R = np.eye(3, dtype=np.float64) * r_noise
        self.I6 = np.eye(6, dtype=np.float64)
        
        self.x = None
        self.P = np.eye(6, dtype=np.float64)
        
    def update(self, measurement):
        if self.x is None:
            self.x = np.zeros((6, 1), dtype=np.float64)
            self.x[:3, 0] = measurement
            self.P = np.eye(6, dtype=np.float64)
            return self.x[:, 0]
            
        # Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Update
        z = np.array(measurement, dtype=np.float64).reshape(3, 1)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (self.I6 - K @ self.H) @ self.P
        
        return self.x[:, 0]


class HeadPoseEstimator:
    def __init__(self, yaw_thresh=20.0, pitch_thresh=20.0, velocity_window=5):
        self.yaw_thresh   = yaw_thresh
        self.pitch_thresh = pitch_thresh
        self.dist_coeffs  = np.zeros((4, 1), dtype=np.float64)
        self.prev_yaw     = None
        self.prev_rvec    = None
        self.prev_tvec    = None
        self.yaw_buf      = deque(maxlen=velocity_window)

    def estimate(self, image_points, camera_matrix):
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
        if self.prev_yaw is not None:
            delta = abs(yaw - self.prev_yaw)
            if delta > 180.0:
                delta = 360.0 - delta
            self.yaw_buf.append(delta)
        self.prev_yaw = yaw
        yaw_velocity = float(np.mean(self.yaw_buf)) if self.yaw_buf else 0.0
        attention_score = math.sqrt(
            self._axis_score(yaw, self.yaw_thresh) *
            self._axis_score(pitch, self.pitch_thresh)
        )
        return {
            "success": True,
            "yaw": round(yaw, 4),
            "pitch": round(pitch, 4),
            "roll": round(roll, 4),
            "yaw_velocity": round(yaw_velocity, 4),
            "attention_score": round(attention_score, 4),
        }

    def _to_euler(self, rvec):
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

    def _axis_score(self, angle, thresh):
        a = abs(angle)
        if a <= thresh:         return 1.0
        if a >= 2.0 * thresh:   return 0.0
        return 1.0 - (a - thresh) / thresh


# ============================================================
# ASPECT RATIOS & GAZE EXTRACTION UTILITIES
# ============================================================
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


# ============================================================
# MULTIMODAL INTEGRATOR CLASS
# ============================================================
class MultimodalAttentionDetector:
    def __init__(self, video_dir=None, audio_dir=None):
        # Resolve folders relative to script
        base_dir = Path(__file__).resolve().parent.parent
        self.video_dir = Path(video_dir) if video_dir else base_dir / "Video_Classifier"
        self.audio_dir = Path(audio_dir) if audio_dir else base_dir / "Audio_Classifier"
        
        # Load Video Classifier configuration & model
        self.video_config = None
        self.video_model = None
        self.load_video_classifier()
        
        # Load Audio Classifier model
        self.audio_bundle = None
        self.audio_model = None
        self.load_audio_classifier()
        
        # Initialize MediaPipe Face Landmarker Options
        # Using task path from config or defaults
        self.face_task_path = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Video_Classifier\face_landmarker.task"
        if not os.path.exists(self.face_task_path):
            # Check locally in Video_Classifier folder
            alt_path = self.video_dir / "face_landmarker.task"
            if alt_path.exists():
                self.face_task_path = str(alt_path)

    def load_video_classifier(self):
        config_path = self.video_dir / "results_attention" / "inference_config.json"
        model_path = self.video_dir / "results_attention" / "bilstm_attention.keras"
        
        if config_path.exists() and model_path.exists():
            try:
                with open(config_path, "r") as f:
                    self.video_config = json.load(f)
                # Setting compile=False ignores custom loss and metrics, which is perfect for inference
                self.video_model = tf.keras.models.load_model(str(model_path), compile=False)
                print(f"[✓] Loaded Video Model from {model_path}")
            except Exception as e:
                print(f"[!] Error loading Keras Video Model: {e}")
        else:
            print(f"[!] Warning: Video Classifier model not found at {model_path}")

    def load_audio_classifier(self):
        # Locate the trained model
        model_path = self.audio_dir / "model_output" / "trained_model.joblib"
        if model_path.exists():
            try:
                self.audio_bundle = joblib.load(model_path)
                self.audio_model = self.audio_bundle["model"]
                print(f"[✓] Loaded Audio Model from {model_path}")
            except Exception as e:
                print(f"[!] Error loading Audio Model: {e}")
        else:
            print(f"[!] Info: Audio Model not found at {model_path}. Fallback to Video-Only mode will be used.")

    def run_recorded_video(self, video_path, output_excel_path,
                           fusion_weights=(0.85, 0.15)):
        if not os.path.exists(video_path):
            print(f"[!] Video file not found: {video_path}")
            return
            
        print(f"\nProcessing Video File: {video_path}")
        
        # 1. Initialize MediaPipe Detector
        base_options = python.BaseOptions(model_asset_path=self.face_task_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[!] OpenCV failed to open video file: {video_path}")
            return
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        
        frame_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        frame_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        focal = frame_w
        cam_matrix = np.array([
            [focal,   0,  frame_w / 2.0],
            [0,   focal,  frame_h / 2.0],
            [0,       0,            1.0],
        ], dtype=np.float64)
        
        estimator = HeadPoseEstimator()
        kf = EulerKalmanFilter(
            q_noise=self.video_config["smoothing"]["kalman_process_noise"] if self.video_config else 1e-3,
            r_noise=self.video_config["smoothing"]["kalman_measure_noise"] if self.video_config else 0.1
        )
        
        blink_count = 0
        yawn_count = 0
        eye_closed = False
        mouth_open = False
        
        raw_frames = []
        frame_idx = 0
        
        # 2. Extract frame features
        print("Extracting visual features frame-by-frame...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)
            
            time_sec = frame_idx / fps
            
            if result.face_landmarks:
                lms = result.face_landmarks[0]
                
                # EAR / MAR / Gaze
                ear = (calculate_ear(lms, LEFT_EYE) + calculate_ear(lms, RIGHT_EYE)) / 2.0
                mar = calculate_mar(lms)
                
                g_h_l, g_v_l = calculate_gaze(lms, LEFT_EYE, LEFT_IRIS)
                g_h_r, g_v_r = calculate_gaze(lms, RIGHT_EYE, RIGHT_IRIS)
                g_h = (g_h_l + g_h_r) / 2.0
                g_v = (g_v_l + g_v_r) / 2.0
                
                # Blink / Yawn counting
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
                
                # Head Pose
                try:
                    image_points = np.array(
                        [[[lms[i].x * frame_w, lms[i].y * frame_h]]
                         for i in POSE_LANDMARK_IDS],
                        dtype=np.float64,
                    )
                    pose = estimator.estimate(image_points, cam_matrix)
                except Exception:
                    pose = {"success": False, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
                    
                raw_frames.append({
                    "frame": frame_idx,
                    "time_sec": time_sec,
                    "EAR": ear,
                    "MAR": mar,
                    "Gaze_H": g_h,
                    "Gaze_V": g_v,
                    "BlinkCount": blink_count,
                    "YawnCount": yawn_count,
                    "Yaw": pose.get("yaw", 0.0),
                    "Pitch": pose.get("pitch", 0.0),
                    "Roll": pose.get("roll", 0.0)
                })
            else:
                # If face not detected, forward fill from last frame or put defaults
                if len(raw_frames) > 0:
                    last = raw_frames[-1].copy()
                    last["frame"] = frame_idx
                    last["time_sec"] = time_sec
                    raw_frames.append(last)
                else:
                    raw_frames.append({
                        "frame": frame_idx,
                        "time_sec": time_sec,
                        "EAR": 0.35, "MAR": 0.1, "Gaze_H": 0.5, "Gaze_V": 0.5,
                        "BlinkCount": 0, "YawnCount": 0, "Yaw": 0.0, "Pitch": 0.0, "Roll": 0.0
                    })
            frame_idx += 1
            
        cap.release()
        detector.close()
        
        if not raw_frames:
            print("[!] No frames processed successfully.")
            return
            
        df_frames = pd.DataFrame(raw_frames)
        
        # 3. Apply smoothing to visual features
        print("Smoothing visual features (rolling mean + Kalman filter)...")
        # Rolling mean for eyes/gaze
        for c in ["EAR", "MAR", "Gaze_H", "Gaze_V"]:
            df_frames[c] = df_frames[c].rolling(5, min_periods=1).mean()
            
        # Kalman for pose
        smoothed_poses = []
        for i, row in df_frames.iterrows():
            meas = [row["Yaw"], row["Pitch"], row["Roll"]]
            smoothed_state = kf.update(meas)
            smoothed_poses.append(smoothed_state)
            
        smoothed_poses = np.array(smoothed_poses)
        df_frames["Yaw"] = smoothed_poses[:, 0]
        df_frames["Pitch"] = smoothed_poses[:, 1]
        df_frames["Roll"] = smoothed_poses[:, 2]
        
        # Velocity derivation
        d_yaw_raw = np.abs(smoothed_poses[:, 3])
        d_yaw_raw = np.where(d_yaw_raw > 180.0, 360.0 - d_yaw_raw, d_yaw_raw)
        
        # Rolling average of dyaw
        yaw_vel = pd.Series(d_yaw_raw).rolling(5, min_periods=1).mean().values
        df_frames["YawVelocity"] = yaw_vel
        
        # Blink/Yawn rates
        df_frames["BlinkRate"] = df_frames["BlinkCount"] / (df_frames["time_sec"] + 1e-6)
        df_frames["YawnRate"] = df_frames["YawnCount"] / (df_frames["time_sec"] + 1e-6)
        
        # 4. Extract Audio from the video file
        audio_success = False
        audio_array = None
        sr = 16000
        
        print("Extracting audio track from video file...")
        try:
            audio_array, loaded_sr = librosa.load(video_path, sr=sr, mono=True)
            audio_success = True
            print(f"[✓] Successfully loaded audio: {len(audio_array)/sr:.1f} seconds")
        except Exception as e:
            print(f"[!] Could not extract audio from video: {e}")
            print("Processing will proceed using Video-Only classification.")
            
        # 5. Segment into 5-second chunks and make fused predictions
        interval_results = []
        
        # Determine total intervals (ceil so we always include the last partial chunk)
        num_intervals = int(math.ceil(duration / 5.0))
        print(f"Aggregating into {num_intervals} interval(s) (video duration: {duration:.1f}s)...")
        
        # Temp dir for saving temporary wav chunks
        temp_dir = Path("_tmp_audio_chunks")
        temp_dir.mkdir(exist_ok=True)
        tmp_wav = temp_dir / "_chunk.wav"
        
        # Name column: filename without extension (matches ground truth format)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        
        def fmt(s):
            """Format seconds as MM:SS."""
            return f"{int(s)//60:02d}:{int(s)%60:02d}"
        
        for idx in range(num_intervals):
            start_sec = idx * 5
            # Cap actual_end_sec to the real video duration so the last partial chunk is correct
            actual_end_sec = min(start_sec + 5, duration)
            
            # Interval label: MM:SS - MM:SS  (no suffix — matches ground truth exactly)
            time_interval_str = f"{fmt(start_sec)} - {fmt(actual_end_sec)}"
            
            # --- A. Video Score ---
            s_video = 0.5  # default
            if self.video_model is not None and self.video_config is not None:
                # Fetch frame indices for this interval (capped to actual end)
                start_frame = int(start_sec * fps)
                end_frame = min(int(actual_end_sec * fps), len(df_frames))
                
                if end_frame - start_frame >= 10:
                    interval_df = df_frames.iloc[start_frame:end_frame]
                    # We need to construct 5 timesteps (1 second each)
                    steps_feat = []
                    step_size = len(interval_df) / 5.0
                    
                    for step_idx in range(5):
                        step_start = int(step_idx * step_size)
                        step_end = min(int((step_idx + 1) * step_size), len(interval_df))
                        if step_end > step_start:
                            step_mean = interval_df.iloc[step_start:step_end][self.video_config["feature_columns"]].mean().values
                        else:
                            step_mean = np.zeros(10)
                        steps_feat.append(step_mean)
                        
                    steps_feat = np.array(steps_feat) # (5, 10)
                    
                    # Normalize using inference config scaler
                    mean = np.array(self.video_config["scaler_mean"])
                    scale = np.array(self.video_config["scaler_scale"])
                    steps_feat_scaled = (steps_feat - mean) / scale
                    
                    # Reshape to (1, 5, 10)
                    model_in = np.expand_dims(steps_feat_scaled, axis=0)
                    raw_prob = self.video_model.predict(model_in, verbose=0).flatten()[0]
                    s_video = float(raw_prob)
                    
            # --- B. Audio Score ---
            s_audio = None
            if audio_success and self.audio_model is not None and extract_features is not None:
                audio_start = int(start_sec * sr)
                audio_end = min(int(actual_end_sec * sr), len(audio_array))
                
                # Check if we have at least 2 seconds of audio to analyze
                if audio_end - audio_start >= sr * 2:
                    chunk = audio_array[audio_start:audio_end]
                    try:
                        sf.write(tmp_wav, chunk, sr)
                        feats = extract_features(str(tmp_wav))
                        if feats is not None:
                            feature_cols = self.audio_bundle["features"]
                            x = np.array([[feats.get(c, 0.0) for c in feature_cols]])
                            
                            # Predict probability
                            if hasattr(self.audio_model, "predict_proba"):
                                classes = list(self.audio_model.classes_)
                                proba = self.audio_model.predict_proba(x)[0]
                                if "attentive" in classes:
                                    s_audio = float(proba[classes.index("attentive")])
                                elif 1 in classes:
                                    s_audio = float(proba[classes.index(1)])
                                else:
                                    s_audio = float(proba[1])  # Assume positive class is index 1
                            else:
                                # Classify binary, default to confidence of 0.8
                                pred = self.audio_model.predict(x)[0]
                                if pred in ("attentive", 1):
                                    s_audio = 0.8
                                else:
                                    s_audio = 0.2
                    except Exception as e:
                        print(f"  [!] Audio feature extraction failed for chunk {time_interval_str}: {e}")
                        
            # --- C. Fusion & Verdict ---
            dec_threshold = 0.37
            # if self.video_config is not None:
            #     dec_threshold = self.video_config.get("decision_threshold", 0.37)

            w_video, w_audio = fusion_weights

            if s_audio is not None and w_audio > 0.0 and w_video > 0.0:
                # Full multimodal fusion with provided weights
                s_fused = w_video * s_video + w_audio * s_audio
                fused_type = f"Fused (V={w_video:.2f}/A={w_audio:.2f})"
            elif w_audio >= 1.0:
                # Audio-only mode: ignore video score entirely
                if s_audio is not None:
                    s_fused = s_audio
                    fused_type = "Audio-Only"
                else:
                    # No audio available — fall back to video so we still produce a row
                    s_fused = s_video
                    fused_type = "Video-Only (audio fallback)"
            else:
                # Video-only mode (w_video == 1.0 or no audio available)
                s_fused = s_video
                fused_type = "Video-Only"
                
            # Classify — Status: Yes / No  (matches ground truth format)
            is_attentive = s_fused >= dec_threshold
            status = "Yes" if is_attentive else "No"
            
            interval_results.append({
                "Name": video_name,
                "Interval": time_interval_str,
                "Status": status,
                "_video_prob": s_video,
                "_audio_prob": s_audio if s_audio is not None else np.nan,
                "_fused_prob": s_fused,
                "_mode": fused_type
            })
            
            print(f"  [{time_interval_str}] s_video={s_video:.3f} | s_audio={f'{s_audio:.3f}' if s_audio is not None else 'N/A'} -> fused={s_fused:.3f} | {status}")

        # Clean up temp files
        try:
            if tmp_wav.exists():
                tmp_wav.unlink()
            if temp_dir.exists() and not os.listdir(temp_dir):
                temp_dir.rmdir()
        except OSError:
            pass

        # Return rows — caller (single or batch) writes the Excel
        return interval_results

    def run_live_webcam(self):
        if self.video_model is None or self.video_config is None:
            print("[!] Video Classifier model/config is missing. Cannot start live webcam mode.")
            return
            
        print("\n" + "="*60)
        print("STARTING LIVE WEBCAM ATTENTION DETECTION")
        print("="*60)
        print("Press 'q' in the camera window to quit.")
        
        # 1. Initialize detector
        base_options = python.BaseOptions(model_asset_path=self.face_task_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[!] Could not open webcam.")
            return
            
        # Get frame dimensions
        frame_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640.0
        frame_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480.0
        fps = 30.0  # standard webcam assumption
        
        focal = frame_w
        cam_matrix = np.array([
            [focal,   0,  frame_w / 2.0],
            [0,   focal,  frame_h / 2.0],
            [0,       0,            1.0],
        ], dtype=np.float64)
        
        estimator = HeadPoseEstimator()
        kf = EulerKalmanFilter(
            q_noise=self.video_config["smoothing"]["kalman_process_noise"],
            r_noise=self.video_config["smoothing"]["kalman_measure_noise"]
        )
        
        # Inference settings from config
        dec_threshold = self.video_config.get("decision_threshold", 0.37)
        mean = np.array(self.video_config["scaler_mean"])
        scale = np.array(self.video_config["scaler_scale"])
        feature_cols = self.video_config["feature_columns"]
        
        blink_count = 0
        yawn_count = 0
        eye_closed = False
        mouth_open = False
        
        frame_idx = 0
        raw_features = []
        
        # Keep track of last prediction state for alerts
        last_prediction = True
        prediction_message = "Initializing..."
        prediction_color = (255, 255, 0)
        
        t_start = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)
            
            time_sec = time.time() - t_start
            
            # Mirror the frame for intuitive display
            frame_disp = cv2.flip(frame, 1)
            
            if result.face_landmarks:
                lms = result.face_landmarks[0]
                
                # EAR / MAR / Gaze
                ear = (calculate_ear(lms, LEFT_EYE) + calculate_ear(lms, RIGHT_EYE)) / 2.0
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
                    
                # Head Pose
                try:
                    image_points = np.array(
                        [[[lms[i].x * frame_w, lms[i].y * frame_h]]
                         for i in POSE_LANDMARK_IDS],
                        dtype=np.float64,
                    )
                    pose = estimator.estimate(image_points, cam_matrix)
                except Exception:
                    pose = {"success": False, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
                    
                # Kalman filtering of head angles
                meas = [pose.get("yaw", 0.0), pose.get("pitch", 0.0), pose.get("roll", 0.0)]
                smoothed_pose = kf.update(meas)
                
                d_yaw_raw = abs(smoothed_pose[3])
                if d_yaw_raw > 180.0:
                    d_yaw_raw = 360.0 - d_yaw_raw
                    
                # Store frame features
                raw_features.append({
                    "EAR": ear,
                    "MAR": mar,
                    "Gaze_H": g_h,
                    "Gaze_V": g_v,
                    "BlinkCount": blink_count,
                    "YawnCount": yawn_count,
                    "Yaw": smoothed_pose[0],
                    "Pitch": smoothed_pose[1],
                    "Roll": smoothed_pose[2],
                    "d_yaw_raw": d_yaw_raw,
                    "time_sec": time_sec
                })
            else:
                # Hold previous values
                if len(raw_features) > 0:
                    last = raw_features[-1].copy()
                    last["time_sec"] = time_sec
                    raw_features.append(last)
                    
            # 5-second sliding window prediction trigger
            # Every 150 frames (~5 seconds at 30fps), we check and run prediction
            if len(raw_features) >= 150 and len(raw_features) % 30 == 0:
                # Take the last 150 frames
                window_feats = raw_features[-150:]
                df_w = pd.DataFrame(window_feats)
                
                # Apply 5-frame rolling average for eye features
                for c in ["EAR", "MAR", "Gaze_H", "Gaze_V"]:
                    df_w[c] = df_w[c].rolling(5, min_periods=1).mean()
                    
                # Yaw velocity rolling average
                df_w["YawVelocity"] = df_w["d_yaw_raw"].rolling(5, min_periods=1).mean()
                
                # Rates
                df_w["BlinkRate"] = df_w["BlinkCount"] / (df_w["time_sec"] + 1e-6)
                df_w["YawnRate"] = df_w["YawnCount"] / (df_w["time_sec"] + 1e-6)
                
                # Resample into 5 timesteps (means of 30 frame blocks)
                steps_feat = []
                for step_idx in range(5):
                    step_start = step_idx * 30
                    step_end = (step_idx + 1) * 30
                    step_mean = df_w.iloc[step_start:step_end][feature_cols].mean().values
                    steps_feat.append(step_mean)
                    
                steps_feat = np.array(steps_feat)
                steps_feat_scaled = (steps_feat - mean) / scale
                model_in = np.expand_dims(steps_feat_scaled, axis=0)
                
                raw_prob = self.video_model.predict(model_in, verbose=0).flatten()[0]
                is_attentive = raw_prob >= dec_threshold
                
                if not is_attentive:
                    print(f"[{time.strftime('%H:%M:%S')}] PLEASE PAY ATTENTION (Prob={raw_prob:.3f})")
                    prediction_message = 0
                    prediction_color = (0, 0, 255)  # Red alert
                    last_prediction = False
                else:
                    prediction_message = f"Attentive (Prob={raw_prob:.3f})"
                    prediction_color = (0, 255, 0)  # Green attentive
                    last_prediction = True
                    
            # Overlay visual indicators on frame
            cv2.putText(frame_disp, prediction_message, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, prediction_color, 2)
            
            # Show standard HUD
            cv2.putText(frame_disp, f"Blinks: {blink_count}  Yawns: {yawn_count}", (30, 440),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow("StayTuned - Live Attention Detector", frame_disp)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
            frame_idx += 1
            
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


# ============================================================
# HELPERS — write collected rows to Excel
# ============================================================
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}

def write_excel(all_rows, output_excel_path, mode_label=""):
    """Write all collected interval rows to a single Excel sheet.
    Columns: Name | Interval | Status   (matching ground truth format).
    Internal _* debug columns are excluded from the output.
    """
    df_out = pd.DataFrame(all_rows)
    df_excel = df_out[["Name", "Interval", "Status"]]
    try:
        df_excel.to_excel(output_excel_path, index=False)
        tag = f" [{mode_label}]" if mode_label else ""
        print(f"\n[✓] Results written to: {output_excel_path}  ({len(df_excel)} rows){tag}")
    except Exception as e:
        print(f"[!] Error writing Excel file: {e}")


# ============================================================
# MAIN ENTRY POINT
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Multimodal Attention Detection Integrator")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video-path", help="Path to a single recorded video file.")
    group.add_argument("--videos-folder", help="Path to a folder containing video files. All videos are processed and appended into one Excel sheet.")
    group.add_argument("--live", action="store_true", help="Run in live webcam distraction detector mode.")

    parser.add_argument("--output-excel", default="attention_report.xlsx",
                        help="Path/base-name for the output Excel report (offline modes only). "
                             "When --all-cases is set, four files are created with case suffixes.")
    parser.add_argument("--video-model-dir", default=None,
                        help="Custom path to Video_Classifier directory if not in default relative location.")
    parser.add_argument("--audio-model-dir", default=None,
                        help="Custom path to Audio_Classifier directory if not in default relative location.")

    # ── New: fusion control ────────────────────────────────────────────────
    parser.add_argument(
        "--fusion-mode",
        choices=list(FUSION_MODES.keys()) + ["all"],
        default="case4_our_weights",
        help=(
            "Fusion strategy to use.\n"
            "  case1_audio_only  – audio score only (video weight = 0)\n"
            "  case2_video_only  – video score only (audio weight = 0)\n"
            "  case3_equal       – 50/50 blend\n"
            "  case4_our_weights – 85%% video + 15%% audio  [default]\n"
            "  all               – run all four cases and write four Excel files"
        ),
    )
    args = parser.parse_args([
    "--videos-folder",
    r"C:\Users\shubh\Desktop\Data for 228 proj\Videos",
    "--fusion-mode",
    "all",
    "--output-excel",
    r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\attention_report.xlsx"
]   )
    #args = parser.parse_args()

    detector = MultimodalAttentionDetector(
        video_dir=args.video_model_dir,
        audio_dir=args.audio_model_dir,
    )

    if args.live:
        detector.run_live_webcam()
        return

    # ── Determine which fusion modes to run ────────────────────────────────
    if args.fusion_mode == "all":
        modes_to_run = list(FUSION_MODES.keys())
    else:
        modes_to_run = [args.fusion_mode]

    # ── Build output path(s) ───────────────────────────────────────────────
    base_path = Path(args.output_excel)
    stem      = base_path.stem
    suffix    = base_path.suffix or ".xlsx"
    parent    = base_path.parent

    def output_path_for(mode_key):
        if len(modes_to_run) == 1:
            return str(base_path)   # single mode → use the path as-is
        return str(parent / f"{stem}_{mode_key}{suffix}")

    # ── Run each selected mode ─────────────────────────────────────────────
    for mode_key in modes_to_run:
        mode_label, w_video, w_audio = FUSION_MODES[mode_key]
        fusion_weights = (w_video, w_audio)
        out_path = output_path_for(mode_key)

        print(f"\n{'='*64}")
        print(f"  FUSION MODE : {mode_label}")
        print(f"  Weights     : video={w_video:.2f}  audio={w_audio:.2f}")
        print(f"  Output      : {out_path}")
        print(f"{'='*64}")

        if args.videos_folder:
            # ── Batch folder mode ──────────────────────────────────────────
            folder = Path(args.videos_folder)
            if not folder.is_dir():
                print(f"[!] Folder not found: {folder}")
                continue

            video_files = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not video_files:
                print(f"[!] No video files found in: {folder}")
                continue

            print(f"Found {len(video_files)} video(s) in '{folder}'.")
            all_rows = []
            for vf in video_files:
                print(f"\n  Processing: {vf.name}")
                rows = detector.run_recorded_video(
                    video_path=str(vf),
                    output_excel_path=None,
                    fusion_weights=fusion_weights,
                )
                if rows:
                    all_rows.extend(rows)

            if all_rows:
                write_excel(all_rows, out_path, mode_label)
            else:
                print("[!] No results generated — Excel not written.")

        else:
            # ── Single video mode ──────────────────────────────────────────
            rows = detector.run_recorded_video(
                video_path=args.video_path,
                output_excel_path=None,
                fusion_weights=fusion_weights,
            )
            if rows:
                write_excel(rows, out_path, mode_label)


if __name__ == "__main__":
    main()
