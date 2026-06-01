import numpy as np
import pandas as pd

"""
STEP 2: EAR, MAR, and Gaze Ratio Calculation for Images
-------------------------------------------------------
This script takes the raw landmark coordinates extracted in Step 1 and 
calculates geometric features used for behavioral analysis.

Features:
    - EAR (Eye Aspect Ratio): Quantifies eye openness.
    - MAR (Mouth Aspect Ratio): Quantifies mouth openness (yawning/speaking).
    - Gaze_H/Gaze_V: Normalized horizontal and vertical iris position.
"""

# ================================
# PATHS
# ================================
TRAIN_CSV = "train_landmarks.csv"
TEST_CSV  = "test_landmarks.csv"
OUT_CSV   = "ear_mar_dataset.csv"

# ================================
# LANDMARK INDEX GROUPS
# ================================
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [61, 291, 81, 178, 13, 14, 17, 18, 0]
LEFT_IRIS  = 468
RIGHT_IRIS = 473

# ================================
# EAR CALCULATION
# Eye landmark order: [p0, p1, p2, p3, p4, p5]
# p0 = outer corner, p3 = inner corner
# p1, p2 = upper lid; p4, p5 = lower lid
#
# EAR = (||p1-p5|| + ||p2-p4||) / (2 * ||p0-p3||)
# ================================
def eye_aspect_ratio(landmarks, eye_idx):
    """
    Calculates the Eye Aspect Ratio (EAR) for a single eye.
    
    Args:
        landmarks (pd.Series): A row of landmarks containing coordinate columns.
        eye_idx (list): Indices of landmarks corresponding to one eye.
        
    Returns:
        float: The calculated EAR value.
    """
    def pt(i):
    def pt(i):
        return np.array([
            landmarks[f"p{i}_x"],
            landmarks[f"p{i}_y"]
        ])

    p0 = pt(eye_idx[0])
    p1 = pt(eye_idx[1])
    p2 = pt(eye_idx[2])
    p3 = pt(eye_idx[3])
    p4 = pt(eye_idx[4])
    p5 = pt(eye_idx[5])

    vertical_1 = np.linalg.norm(p1 - p5)
    vertical_2 = np.linalg.norm(p2 - p4)
    horizontal = np.linalg.norm(p0 - p3)

    if horizontal == 0:
        return np.nan

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

# ================================
# MAR CALCULATION
# Mouth landmark order: [61, 291, 81, 178, 13, 14, 17, 18, 0]
# 61  = left corner
# 291 = right corner
# 13  = upper lip top-centre
# 14  = lower lip bottom-centre
# 81  = upper left
# 178 = lower left
# 17  = lower right (bottom)
# 18  = upper right
# 0   = top-centre upper lip
#
# MAR = (||p13-p14|| + ||p81-p178|| + ||p17-p18||) / (2 * ||p61-p291||)
# ================================
def mouth_aspect_ratio(landmarks):
    """
    Calculates the Mouth Aspect Ratio (MAR) to detect yawning or speaking.
    
    Args:
        landmarks (pd.Series): A row of landmarks containing coordinate columns.
        
    Returns:
        float: The calculated MAR value.
    """
    def pt(i):
    def pt(i):
        return np.array([
            landmarks[f"p{i}_x"],
            landmarks[f"p{i}_y"]
        ])

    left_corner  = pt(61)
    right_corner = pt(291)
    upper_centre = pt(13)
    lower_centre = pt(14)
    upper_left   = pt(81)
    lower_left   = pt(178)
    upper_right  = pt(18)
    lower_right  = pt(17)

    vertical_1 = np.linalg.norm(upper_centre - lower_centre)
    vertical_2 = np.linalg.norm(upper_left   - lower_left)
    vertical_3 = np.linalg.norm(upper_right  - lower_right)
    horizontal = np.linalg.norm(left_corner  - right_corner)

    if horizontal == 0:
        return np.nan

    mar = (vertical_1 + vertical_2 + vertical_3) / (2.0 * horizontal)
    return mar

# ================================
# GAZE OFFSET CALCULATION
# Normalized position of iris center within eye bounding box
# ================================
def iris_offsets(landmarks, eye_idx, iris_idx):
    """
    Calculates the normalized offset of the iris within the eye's bounding box.
    This provides a simplified measure of gaze direction.
    
    Args:
        landmarks (pd.Series): A row of landmarks.
        eye_idx (list): Indices for the eye perimeter.
        iris_idx (int): Index for the iris center point.
        
    Returns:
        tuple: (horizontal_offset, vertical_offset) between 0.0 and 1.0.
    """
    def pt(i):
    def pt(i):
        return np.array([landmarks[f"p{i}_x"], landmarks[f"p{i}_y"]])
    
    eye_pts = [pt(i) for i in eye_idx]
    iris_pt = pt(iris_idx)
    
    min_x, min_y = np.min(eye_pts, axis=0)
    max_x, max_y = np.max(eye_pts, axis=0)
    
    h_off = (iris_pt[0] - min_x) / (max_x - min_x) if (max_x - min_x) != 0 else np.nan
    v_off = (iris_pt[1] - min_y) / (max_y - min_y) if (max_y - min_y) != 0 else np.nan
    
    return h_off, v_off

# ================================
# PROCESS A DATAFRAME
# ================================
def compute_ratios(df):
    """
    Applies the geometric calculations to every row in a landmarks dataframe.
    
    Args:
        df (pd.DataFrame): Dataframe containing filename, coordinates, and labels.
        
    Returns:
        pd.DataFrame: Dataframe with filename, EAR, MAR, Gaze_H, Gaze_V, and label.
    """
    results = []
    results = []

    for _, row in df.iterrows():
        left_ear  = eye_aspect_ratio(row, LEFT_EYE)
        right_ear = eye_aspect_ratio(row, RIGHT_EYE)
        ear       = (left_ear + right_ear) / 2.0  # average both eyes

        # MAR: if mouth cols are NaN (masked for Closed/Open labels), return NaN
        mouth_cols = [f"p{i}_{ax}" for i in MOUTH for ax in ["x", "y"]]
        if df[mouth_cols].loc[_].isna().all():
            mar = np.nan
        else:
            mar = mouth_aspect_ratio(row)

        left_h, left_v   = iris_offsets(row, LEFT_EYE, LEFT_IRIS)
        right_h, right_v = iris_offsets(row, RIGHT_EYE, RIGHT_IRIS)
        gaze_h = (left_h + right_h) / 2.0
        gaze_v = (left_v + right_v) / 2.0

        results.append({
            "filename" : row["filename"],
            "EAR"      : round(ear, 6) if not np.isnan(ear) else np.nan,
            "MAR"      : round(mar, 6) if not np.isnan(mar) else np.nan,
            "Gaze_H"   : round(gaze_h, 6) if not np.isnan(gaze_h) else np.nan,
            "Gaze_V"   : round(gaze_v, 6) if not np.isnan(gaze_v) else np.nan,
            "label"    : row["label"]
        })

    return pd.DataFrame(results)

# ================================
# LOAD, COMBINE, COMPUTE, SAVE
# ================================
print("Loading CSVs...")
df_train = pd.read_csv(TRAIN_CSV)
df_test  = pd.read_csv(TEST_CSV)

# Tag split so you can still tell them apart if needed
df_train["split"] = "train"
df_test["split"]  = "test"

df_all = pd.concat([df_train, df_test], ignore_index=True)
print(f"  Combined: {len(df_all)} rows ({len(df_train)} train + {len(df_test)} test)")

print("Computing EAR and MAR...")
df_out = compute_ratios(df_all)

# Drop rows where EAR could not be computed (missing landmarks)
before = len(df_out)
df_out = df_out.dropna(subset=["EAR"])
print(f"  Dropped {before - len(df_out)} rows with missing EAR landmarks")

df_out.to_csv(OUT_CSV, index=False)
print(f"\nSaved: {OUT_CSV}  ({len(df_out)} rows)")