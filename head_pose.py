
import math
import cv2
import numpy as np
from collections import deque


# 6 stable 3D face points (mm), origin at nose tip
MODEL_3D = np.array([
    (  0.0,    0.0,   0.0),   # nose tip         - landmark 1
    (  0.0, -330.0, -65.0),   # chin             - landmark 152
    (-225.0,  170.0,-135.0),  # left eye corner  - landmark 263
    ( 225.0,  170.0,-135.0),  # right eye corner - landmark 33
    (-150.0, -150.0,-125.0),  # left mouth       - landmark 287
    ( 150.0, -150.0,-125.0),  # right mouth      - landmark 57
], dtype=np.float64)

LANDMARK_IDS = [1, 152, 263, 33, 287, 57]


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
        """
        image_points:  (6, 1, 2) float64 pixel coords for LANDMARK_IDS
        camera_matrix: (3, 3) float64 intrinsic matrix

        returns dict with yaw, pitch, roll, yaw_velocity, attention_score, success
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
            return {"success": False, "yaw": 0., "pitch": 0., "roll": 0.,
                    "yaw_velocity": 0., "attention_score": 0.5}

        self.prev_rvec = rvec
        self.prev_tvec = tvec

        yaw, pitch, roll = self._to_euler(rvec)

        # yaw velocity
        if self.prev_yaw is not None:
            delta = abs(yaw - self.prev_yaw)
            if delta > 180.0:
                delta = 360.0 - delta
            self.yaw_buf.append(delta)
        self.prev_yaw   = yaw
        yaw_velocity    = float(np.mean(self.yaw_buf)) if self.yaw_buf else 0.0

        # attention score
        attention_score = math.sqrt(
            self._axis_score(yaw,   self.yaw_thresh) *
            self._axis_score(pitch, self.pitch_thresh)
        )

        return {
            "success":         True,
            "yaw":             yaw,
            "pitch":           pitch,
            "roll":            roll,
            "yaw_velocity":    yaw_velocity,
            "attention_score": attention_score,
        }

    def _to_euler(self, rvec):
        R, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
        if sy > 1e-6:
            roll  = math.degrees(math.atan2( R[2,1], R[2,2]))
            pitch = math.degrees(math.atan2(-R[2,0], sy))
            yaw   = math.degrees(math.atan2( R[1,0], R[0,0]))
        else:
            roll  = math.degrees(math.atan2(-R[1,2], R[1,1]))
            pitch = math.degrees(math.atan2(-R[2,0], sy))
            yaw   = 0.0
        return yaw, pitch, roll

    def _axis_score(self, angle, thresh):
        a = abs(angle)
        if a <= thresh:     return 1.0
        if a >= 2 * thresh: return 0.0
        return 1.0 - (a - thresh) / thresh
