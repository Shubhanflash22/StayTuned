# Combined Multimodal Attention Classifier

This folder is the **final deployable integrator** for StayTuned (ECE 228 · Team 18 · UCSD). It fuses the **visual attention classifier** from `Video_Classifier/` (EAR, MAR, gaze, head pose → BiLSTM) and the **audio attention classifier** from `Audio_Classifier/` (speech patterns, loudness, pitch → Random Forest / Logistic Regression) into a single multimodal system.

### Position in the project

```
Video_Classifier/  ──►  bilstm_attention.keras + inference_config.json
Audio_Classifier/  ──►  model_output/trained_model.joblib
         │                        │
         └──────────┬─────────────┘
                    ▼
              Combined/  ──►  Excel reports, live webcam alerts, validation
```

Models are loaded automatically from sibling directories unless overridden with `--video-model-dir` / `--audio-model-dir`.

---

## 🚀 Features

1. **Recorded Video Processor**: Processes offline video files, extracts frame-level facial features and head pose, extracts the audio track, runs both classifiers in parallel, merges their predictions in 5-second intervals via weighted fusion, and outputs an Excel spreadsheet mapping each interval to an attention verdict.
2. **Live Webcam Alert**: Analyzes live webcam streams, smoothing visual features and tracking head orientation using an online Kalman filter. If the subject becomes distracted (attention drops below the threshold), the console displays `PLEASE PAY ATTENTION` and shows a visual red overlay warning.
3. **Robust Fallbacks**: If the audio classifier model (`trained_model.joblib`) has not been trained or is not present, the system automatically runs in **Video-Only mode** without crashing, and switches to **Multimodal mode** when the audio model is found.
4. **Validation Tool**: Evaluates prediction spreadsheets against ground truth Excel data to report Accuracy, Precision, Recall, F1-Score, and print Confusion Matrices.
5. **Hyperparameter Tuning**: `Hyperparameter Tuning.py` collects raw `(s_video, s_audio)` scores once per video, then sweeps fusion weights and decision thresholds without re-running expensive feature extraction.

---

## 🛠️ Installation & Setup

All scripts are configured to run inside the Conda environment `facemesh_env`, which is pre-configured with MediaPipe. 

If you need to install additional dependencies in `facemesh_env`, run:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" -m pip install librosa soundfile openpyxl scikit-learn pandas numpy opencv-python mediapipe
```

### Path to MediaPipe Model Task
The detector looks for `face_landmarker.task` in `Video_Classifier/` first, then falls back to the Conda env path:
`C:\Users\shubh\anaconda3\envs\facemesh_env\face_landmarker.task`

### Prerequisites
Train both subsystems before running fusion:
- `Video_Classifier/results_attention/bilstm_attention.keras` must exist (run Step 5).
- `Audio_Classifier/model_output/trained_model.joblib` is optional — if missing, video-only mode is used automatically.

---

## ⚙️ Mathematical Multimodal Fusion

For any given 5-second interval, the final attention score $s_{fused} \in [0.0, 1.0]$ is computed as a weighted combination of the visual attention score ($s_{video}$) and the vocal attention score ($s_{audio}$):

$$s_{fused} = w_v \times s_{video} + w_a \times s_{audio}$$

where:
* **Visual Weight ($w_v$)** = `0.85`
* **Audio Weight ($w_a$)** = `0.15`
* **Visual Attention ($s_{video}$)** is the raw sigmoid probability from the Bidirectional LSTM model.
* **Audio Attention ($s_{audio}$)** is the classification probability of the attentive class from the Random Forest or Logistic Regression audio model. (If the audio model is missing, the system runs in Video-Only fallback mode where $s_{fused} = s_{video}$).

### Decision Rule
* If $s_{fused} \ge 0.37$ (optimized for overall multimodal performance), the verdict is `Yes` (attentive).
* Otherwise, the verdict is `No` (distracted).

---

## 🧠 How the 5-Second Prediction Works (Video / BiLSTM)

The visual classifier does **not** use majority voting across frames. It performs a **single forward pass** of the Bidirectional LSTM over a structured temporal sequence built from each 5-second window:

| Step | What Happens |
|------|--------------|
| **1. Collect frames** | Gather all frames in the 5-second window (~150 frames at 30 fps) |
| **2. Split into 5 sub-blocks** | Divide into 5 equal sub-blocks of ~30 frames each (1 second per block) |
| **3. Mean per sub-block** | Compute the **average** of all 10 features within each 1-second block → 1 feature vector per second |
| **4. Build temporal sequence** | Stack the 5 vectors into a **(5 timesteps × 10 features)** matrix |
| **5. BiLSTM inference** | The model sees how features **evolve over time** and outputs **one single probability** ∈ [0, 1] |
| **6. Threshold** | If probability ≥ 0.40 → `Yes` (attentive), else → `No` (distracted) |

The key insight is that the BiLSTM captures **temporal patterns** within the window (e.g., someone slowly drifting off vs. a sudden look-away), rather than just averaging the overall state.

### Partial Final Intervals
If the video length is not an exact multiple of 5 seconds (e.g., 2 minutes 8 seconds), the **last segment uses only the remaining frames** (3 seconds in this case). The time interval column will label it explicitly, for example:
- `02:05 - 02:08 (3.0s)` — indicating a 3-second partial window.

The BiLSTM still receives a (5 × 10) input; the 3 seconds of frames are just split into 5 denser sub-blocks instead of 5 blocks of 30 frames each. The prediction is still valid.

---

## 📖 How to Use

To execute the scripts, always use the `facemesh_env` Python interpreter.

### 1a. Process a Single Video (Single File Mode)
To analyze one video and output an interval Excel report, run:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" multimodal_attention_detector.py --video-path "C:\path\to\video.mp4" --output-excel "my_predictions.xlsx"
```

### 1b. Process a Folder of Videos (Batch Mode)
Place all your videos inside a `videos/` folder, then run:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" multimodal_attention_detector.py --videos-folder "videos" --output-excel "all_predictions.xlsx"
```
This will:
- Scan the `videos/` folder for all `.mp4`, `.avi`, `.mov`, `.mkv`, etc. files
- Process each video in alphabetical order
- **Append all results into one single Excel sheet** (one row per 5-second interval, all videos stacked)
- The `Name` column identifies which video each row belongs to

The output Excel report contains the following three columns (identical to the ground truth format):
* `Name` — video filename **without extension** (e.g. `video_shambhavi_1`)
* `Interval` — time range in `MM:SS - MM:SS` format (e.g. `00:00 - 00:05`, `02:05 - 02:08`)
* `Status` — `Yes` (attentive) or `No` (distracted)

When processing multiple videos, all results are appended sequentially in a **single sheet**, exactly matching the ground truth layout.

### 2. Run Live Webcam Attention Detection (Webcam Mode)
To capture your webcam stream, show live indicators, and print warnings when you get distracted:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" multimodal_attention_detector.py --live
```
* **Alert triggers**: Prints `PLEASE PAY ATTENTION` in the terminal and displays a red indicator overlay on the video screen.
* **Exit**: Press `q` while focused on the webcam preview window to close the stream.

### 3. Compare to Ground Truth (Validation Mode)
To evaluate the generated Excel sheet against your ground truth data sheet:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" validate_predictions.py --generated "my_predictions.xlsx" --ground-truth "ground_truth.xlsx"
```
The validator automatically detects the file name, time interval, and state label columns, aligns intervals, and prints:
* Accuracy, Precision, Recall, and F1-Scores for both Attentive and Distracted classes.
* A detailed text-based Confusion Matrix.
* A scikit-learn standard Classification Report.

### 4. Tune Fusion Weights (Hyperparameter Search)
Edit paths at the top of `Hyperparameter Tuning.py`, then run:
```bash
& "C:\Users\shubh\anaconda3\envs\facemesh_env\python.exe" "Hyperparameter Tuning.py"
```
This produced the production settings: `w_v = 0.85`, `w_a = 0.15`, threshold `0.37`.

---

## Related documentation

| Document | Contents |
| :--- | :--- |
| [`../README.md`](../README.md) | Full StayTuned project overview |
| [`../Video_Classifier/README_Visual.md`](../Video_Classifier/README_Visual.md) | Visual BiLSTM pipeline |
| [`../Audio_Classifier/README.md`](../Audio_Classifier/README.md) | Audio training pipeline |
| [`../Hardware_oled_code/README.md`](../Hardware_oled_code/README.md) | Physical OLED + buzzer alert hardware |
