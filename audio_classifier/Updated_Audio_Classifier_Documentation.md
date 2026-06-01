# StayTuned: Audio-Based Student Attention Detection
## Complete Technical Documentation & Classifier Analysis

This document is the complete technical reference for the StayTuned audio pipeline. It explains the data flow, the high-resolution classifier internals, and provides an in-depth analysis of how audio features map to student attention.

### 1. System Overview
StayTuned is an attention-detection system for students watching online lectures. The audio component analyzes the student's microphone stream to determine whether the student is paying attention or is distracted. 

The system prioritizes high-resolution temporal tracking, analyzing audio in short 5 to 10-second windows to capture rapid shifts in behavior, ensuring that even brief moments of distraction or focus are logged. All files and configurations are strictly localized to the `E:\Project` workspace.

### 2. The Data Processing Pipeline (`audioconverter.py`)
The pipeline takes raw recordings and prepares them for machine learning through six stages:

#### Stage 1: Audio Conversion
Raw audio/video files are converted to 16 kHz mono uncompressed WAV files using `ffmpeg`. 
*Why 16 kHz?* Human speech energy lies almost entirely below 8 kHz. By the Nyquist theorem, a 16 kHz sample rate captures all frequency content up to 8 kHz, which covers the useful speech range while reducing file size and computation.

#### Stage 2: Whisper Transcription
The audio is processed through OpenAI Whisper to produce a JSON transcript with word-level timestamps. These timestamps are critical for finding natural cut points in the audio.

#### Stage 3: High-Resolution Chunking
The system cuts the full lecture into precise 5 to 10-second chunks. 
* **Pause-Aligned Cuts**: Using Whisper's timestamps, the script finds silences between words and cuts during the pause, ensuring words aren't sliced in half.
* **Fallback Split Logic**: If the audio contains no speech (e.g., periods of absolute silence or quiet focus), Whisper returns an empty transcript. The pipeline elegantly handles this by falling back to fixed-interval blind splits using `pydub`, ensuring that non-verbal focused time is preserved in the dataset rather than discarded.

#### Stage 4: Quality Filtering
Each chunk is inspected to remove unusable data. Chunks that are too short are discarded. 
* **Silence Handling**: The system checks if a chunk has sufficient voice-level energy. However, to prevent discarding genuinely attentive quiet periods, chunks originating from files explicitly labeled as `focused` or `brief` automatically bypass the silence filter, ensuring vital quiet study data is retained.

#### Stage 5: Speaker-Aware Train/Test Split
Chunks are split into training and testing sets. To prevent "speaker leakage" (where the model memorizes a person's voice rather than learning attention patterns), the split is strictly grouped by person. All chunks from a given participant go entirely into either training or testing. Legacy directories have been purged to guarantee clean splits.

#### Stage 6: Verification
Automatically compares Whisper transcripts to ground-truth PDFs to ensure data integrity.

---

### 3. In-Depth: Feature Extraction & The Classifier
Raw audio cannot be fed directly into standard machine learning models. `feature_extractor.py` bridges this gap by turning each audio chunk into a vector of ~75 numeric features. 

Here is an exhaustive analysis of the four feature groups and how they distinguish attention from distraction:

#### Group A: Energy / Loudness (6 features)
* **Features**: RMS energy distribution (mean, std, max, min), sudden energy spike count, and spike rate.
* **Attention Analysis**: A focused student is generally quiet, producing low mean energy. Sudden energy spikes are strongly indicative of environmental distractions (e.g., a door slamming, phone notifications, or dropping an item). A consistently high RMS energy suggests a talking, distracted student.

#### Group B: Spectral & Timbre (52 features)
* **Features**: Spectral Centroid (center of mass of the frequencies), Spectral Bandwidth, Zero-Crossing Rate (ZCR), and Mel Spectrogram bands.
* **Attention Analysis**: Spectral features describe the "texture" or "color" of the sound. ZCR is a proxy for noisiness. High ZCR and Centroid values indicate sharp, transient sounds. The Mel spectrogram captures frequency distribution matching human hearing. These features help the model differentiate between the broad frequencies of human speech (distracted conversation) and background hums (attentive silence).

#### Group C: Voice Activity (4 features)
* **Features**: Speech ratio (fraction of frames above a speech-energy threshold), silence ratio, longest continuous speech run, and distinct speech segment count.
* **Attention Analysis**: This is the most direct indicator of distraction. An attentive student has a very low speech ratio and short maximum speech runs. A student engaged in a distracting side conversation will show a high speech ratio and long continuous speech runs. Intermittent, bursty speech might indicate brief interruptions rather than full disengagement.

#### Group D: Pitch & Intonation (13 features)
* **Features**: Mel-Frequency Cepstral Coefficients (MFCCs).
* **Attention Analysis**: MFCCs are the gold standard for speech recognition because they compactly describe the shape of the vocal tract. The classifier uses MFCCs to reliably separate actual human speech (talking to a roommate) from other broadband noises (rustling papers, chair squeaks).

---

### 4. Model Training & Evaluation (`train_model.py`)
The ~75-dimensional feature vectors are standardized (zero-mean, unit variance) and fed into the models.

#### The Models
1. **Logistic Regression**: A linear baseline model that is fast and highly interpretable.
2. **Random Forest**: An ensemble of decision trees that captures complex, non-linear interactions between the audio features (e.g., "high speech ratio AND high pitch variance"). This typically performs best for tabular audio features.

#### Evaluation Strategy: GroupKFold
Because the participant pool is small, a single train/test split is highly sensitive to which person is held out. `train_model.py` uses **GroupKFold cross-validation**. It rotates through the participants, holding one person out as the test set, training on the rest, and averaging the scores. This guarantees zero speaker leakage and provides a robust, honest estimate of real-world performance.

#### The Priority Metric: Recall
The system prioritizes **Recall on the distracted class**. Missing a genuinely distracted student (false negative) is considered a worse failure than occasionally flagging a focused student as distracted (false positive). The system errs on the side of catching disengagement.

---

### 5. Inference & Post-Processing
When running the trained model on new, unlabeled audio (`predict_audio.py`):
1. **Feature Extraction**: The new audio is chunked into the same 5-10 second windows, and the same ~75 features are extracted.
2. **Prediction**: The Random Forest classifier predicts the attention state for each window.
3. **Temporal Smoothing (`temporal_smoothing.py`)**: Because humans do not switch between deep focus and total distraction every 5 seconds, the raw predictions undergo a majority-vote sliding window (e.g., 3 chunks wide). This smooths out noisy, single-chunk anomalies (a false blip) by letting correctly classified neighboring chunks outvote it, creating a stable, reliable attention timeline.
