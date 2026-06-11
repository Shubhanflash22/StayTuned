# StayTuned — Audio Component

**The audio subsystem of the StayTuned attention-detection project**
ECE 228 · UC San Diego · Team 18 (Shlok, Shubhan, Shambhavi, Mitali)

This folder contains everything for the **audio half** of StayTuned: the
pipeline that turns raw lecture and student-microphone recordings into a
trained, evaluated attention classifier. The video component lives in
`Video_Classifier/`; both scores are fused in `Combined/`.

---

## What This Component Does

This subsystem is responsible for:

- Preprocessing raw audio (any format) into uniform, model-ready data
- Transcribing lectures with word-level timestamps
- Cutting audio into clean, pause-aligned 5–10 second chunks
- Extracting ~75 audio features per chunk
- Training and cross-validating a binary attention classifier
- Producing a single `s_audio` attention score in [0, 1] for the
  multimodal fusion layer to consume

It does **not** handle: video processing, head-pose / gaze tracking, the
fusion logic itself, or the user interface. Those belong to
`Video_Classifier/` and `Combined/`. Hardware alerts are in
`Hardware_oled_code/`.

---

## How This Fits Into the Larger Project

The full StayTuned system combines audio and video into a single
attention verdict. This component's contract with the rest of the
project is simple:

```
            ┌──────────────────────────┐
microphone ─►   AUDIO COMPONENT        ├── s_audio (0..1) ──┐
            │   (this folder)          │                     │
            └──────────────────────────┘                     ▼
                                                    ┌──────────────┐
                                                    │  fusion +    │
                                                    │  hysteresis  │── alert
                                                    └──────────────┘
                                                             ▲
            ┌──────────────────────────┐                     │
camera   ──►   VIDEO COMPONENT         ├── s_video (0..1) ──┘
            │   (separate folder)      │
            └──────────────────────────┘
```

The video component produces its own `s_video`. The fusion layer is implemented in the `Combined/` folder and combines them using:

```
s_fused = 0.85 · s_video + 0.15 · s_audio      (decision threshold = 0.37)
```

This audio component is responsible for producing a defensible `s_audio` — both as a **trained classifier** (for evaluation against labelled data) and as a **live score** (loaded from `model_output/trained_model.joblib` for real-time deployment).

---

## Table of Contents

1. [Folder Layout](#1-folder-layout)
2. [Installation](#2-installation)
3. [Quick Start](#3-quick-start)
4. [The Scripts — One by One](#4-the-scripts--one-by-one)
5. [Full Pipeline Walkthrough](#5-full-pipeline-walkthrough)
6. [Data Collection Protocol](#6-data-collection-protocol)
7. [How to Read the Results](#7-how-to-read-the-results)
8. [Design Decisions Worth Knowing](#8-design-decisions-worth-knowing)
9. [Known Limitations](#9-known-limitations)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Folder Layout

The audio component expects this layout under the project root
(`E:/Project/` in the configured scripts):

```
Project/
├── audio/                          INPUT — raw audio files
│   ├── Shlok/                      one subfolder per person
│   │   ├── Shlok_lec_focused_1.wav
│   │   ├── Shlok_lec_talking_1.wav
│   │   └── ...
│   ├── Shubhan/
│   ├── Shambhavi/
│   ├── Mitali/
│   ├── Gilbert_Strang/             lecture audio (for transcript work)
│   └── Patrik_Winston/
│
├── audio_conversion_output/        Stage 1 output (16 kHz mono WAVs)
│   ├── GS/   ...
│   └── PW/   ...
│
├── audio_transcripts/              Stage 2 output (Whisper JSON)
│   ├── GS_Generated/
│   ├── PW_Generated/
│   └── _readable/                  human-readable PDF/txt exports
│
├── audio_chunks/                   Stages 3–5 output
│   ├── Shlok/
│   │   ├── Shlok_lec_focused_chunk_000.wav
│   │   ├── metadata_clean.csv
│   │   └── ...
│   ├── train.csv
│   └── test.csv
│
├── transcript_ground_truth/        Reference PDFs for verification
│   ├── GS_LA1_Transcript.pdf
│   └── ...
│
├── RAVDESS/                        OPTIONAL — RAVDESS dataset for validation
│   ├── Actor_01/
│   └── ...
│
├── features.csv                    Stage 7 output
├── verification_report.csv         Stage 6 output
└── model_output/                   Stages 8–10 output
    ├── trained_model.joblib        ← this is what the fusion layer loads
    ├── model_results.txt
    ├── confusion_matrix.png
    ├── feature_importance.png
    ├── smoothing_comparison.png
    ├── smoothing_results.txt
    ├── results_summary.png
    └── FINAL_REPORT.md
```

**Important:** RAVDESS lives **outside** `audio/` — never inside it,
or the pipeline will treat its 24 actors as participants and pollute
your dataset.

The audio component's **deliverable to the fusion layer** is
`model_output/trained_model.joblib`. That file plus the
`extract_features()` function in `feature_extractor.py` are all the
fusion code needs to compute `s_audio` from any audio window.

---

## 2. Installation

### System dependencies

- **Python 3.10+**
- **ffmpeg** — required for audio conversion. Add it to your system PATH.
  - Windows: download from <https://www.gyan.dev/ffmpeg/builds/>
  - Linux: `sudo apt-get install ffmpeg`
  - macOS: `brew install ffmpeg`

### Python packages

Install everything in one go:

```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib \
            librosa soundfile pydub praat-parselmouth \
            openai-whisper \
            pdfplumber pypdf reportlab
```

Whisper additionally needs **torch**; it will install automatically as
its dependency. The first run downloads a ~150 MB model file.

### Quick check

```bash
ffmpeg -version          # should print version info
python -c "import whisper, librosa, parselmouth, sklearn"   # silent on success
```

---

## 3. Quick Start

If the data is already in place under `audio/<Person>/`, this component
is **four commands**:

```bash
python audioconverter.py        # convert + transcribe + chunk + filter + split + verify
python feature_extractor.py     # chunks -> features.csv
python train_model.py           # train and evaluate
python generate_report.py       # assemble the final report
```

To verify everything is set up correctly **before** running:

```bash
python test_setup_helper.py setup     # create folder structure
python test_setup_helper.py check     # validate your recordings
python run_all_test.py                # full pipeline + checks each output
```

---

## 4. The Scripts — One by One

This component is composed of small focused scripts. Each does one thing
and is independently runnable.

### 4.1 `audioconverter.py` — The 6-Stage Preprocessing Pipeline

**Role:** main pipeline. Takes raw audio in `audio/`, produces model-ready
chunks in `audio_chunks/`, and runs verification.

**What happens, in order:**

1. **Stage 1 — Convert.** Every audio/video file is converted to 16 kHz mono
   WAV via ffmpeg, in parallel across CPU cores. Output goes into
   `audio_conversion_output/<INITIALS>/`. Already-converted files are
   skipped.

2. **Stage 2 — Transcribe.** Each WAV is passed through OpenAI Whisper,
   producing a JSON transcript with word-level timestamps. Word timestamps
   are essential for Stage 3. Lazy model loading: Whisper is only loaded
   if at least one file actually needs transcribing.

3. **Stage 3 — Split at natural pauses.** Word timestamps are scanned for
   gaps ≥ `MIN_PAUSE_SEC` (1.0 s) and a cut is placed at the **midpoint
   of the silence gap** when the current chunk has reached `MIN_CHUNK_SEC`
   (5 s). A chunk is force-cut at `MAX_CHUNK_SEC` (10 s) if no pause
   occurred. If the transcript is empty (e.g., pure typing or silence),
   the system falls back to fixed-interval blind splits via `pydub` so
   valuable focused data is not dropped.

4. **Stage 4 — Quality filter.** Each chunk is loaded and assessed via RMS
   energy. Rejection reasons:
   - `too_short` — duration < 5 s
   - `too_silent` — fewer than 30 % of frames at voice-level energy.
     *Note: Chunks originating from files labelled `focused` or `brief`
     automatically bypass this check so quiet study data is retained.*
   - `uniform_loud_likely_music` — high but flat energy
   - Otherwise `ok` (kept). Three CSVs are written per person:
     `metadata_all.csv`, `metadata_with_quality.csv`, `metadata_clean.csv`.

5. **Stage 5 — Speaker-aware train/test split.** Chunks are split into
   `train.csv` and `test.csv` **by person**, never by chunk. Uses
   `GroupShuffleSplit` from scikit-learn with the person as the grouping
   key, and asserts that no person appears in both sets. Without this,
   the model would memorise voices instead of learning attention.

6. **Stage 6 — Verification.** Automatically invokes
   `verify_audio_quality.py` (described below).

**Run:**

```bash
python audioconverter.py
python audioconverter.py --no-verify       # skip verification
python audioconverter.py --workers 8       # 8 parallel conversion workers
python audioconverter.py --whisper-workers 2   # 2 parallel transcriptions
```

> **Note:** `--whisper-workers` defaults to **1**. Whisper is memory-heavy
> and already uses multiple CPU cores internally. Raise this only on a
> machine with ≥ 16 GB RAM or a GPU.

> **Warning:** Stages 1, 2, and 3 all skip outputs that already exist.
> If you change a splitting parameter (e.g. `MIN_PAUSE_SEC`), **delete
> the relevant existing chunk files** or the change has no effect.

### 4.2 `verify_audio_quality.py` — Transcription & Chunking Verification

**Role:** confirms the pipeline output is trustworthy by comparing the
Whisper-generated transcript against the ground-truth PDF.

**What it does:**

- Tries three PDF libraries (`pdfplumber`, `pypdf`, `PyPDF2`) to extract
  text. Warns clearly if all fail (likely a scanned image).
- `clean_transcript_artifacts()` strips speaker labels (`PROFESSOR:`),
  bracketed notes (`[APPLAUSE]`), and page numbers — content that's in
  the written transcript but never actually spoken.
- `resolve_initials()` and `find_ground_truth()` fuzzy-match transcript
  folders and PDF filenames so naming inconsistencies don't break the
  comparison.

**Metrics produced (one row per lecture):**

| Metric | Meaning | Used in verdict? |
|--------|---------|------------------|
| WER | Word error rate against ground truth | No — informational only |
| `content_overlap` | Fraction of GT words also in Whisper output | Yes (primary) |
| `term_preservation` | Fraction of repeated technical terms preserved | Yes |
| `coverage_ratio` | Total chunk duration / lecture duration | Yes |
| `boundary_clean_ratio` | Fraction of chunks beginning and ending in quiet | Yes |

WER is reported but **not** used for the verdict because on long
dialogue-heavy lectures, length mismatch between Whisper output and
the written transcript can inflate WER past 100 % even when
transcription is genuinely accurate. Content overlap (order-insensitive)
is the reliable signal.

**Verdicts** are tiered:

- `PASS` — all metrics good
- `PASS_BORDERLINE` — a metric is imperfect but usable
- `REVIEW` — something is genuinely wrong

Output: `verification_report.csv` with all metrics and verdicts.

### 4.3 `export_transcripts.py` — Readable Transcript PDFs

**Role:** turns the machine-readable JSON transcripts into clean,
human-readable PDF and plain-text files.

**What it does:**

- Walks every `audio_transcripts/<INITIALS>_Generated/` folder.
- Merges Whisper's many short segments into readable ~30-second blocks
  via `group_segments()`.
- Renders each block with a timestamp header `[ 02:30 – 03:00 ]` followed
  by the text.
- Output goes to `audio_transcripts/_readable/<INITIALS>/`.

**Run:** `pip install reportlab`, then `python export_transcripts.py`.

### 4.4 `feature_extractor.py` — Audio Features

**Role:** turns each chunk WAV into a numeric feature vector for the
classifier.

**Output:** a single `features.csv` with one row per chunk:
```
file, person, label, <~75 feature columns>
```

**Labels are derived from filenames:**

| Filename contains | Label |
|-------------------|-------|
| `focused` or `brief` | `attentive` |
| `talking`, `environment`, `passive`, `distract` | `distracted` |

This is why the recording protocol names files by category — **the
filename is the label**. No separate annotation step.

**The four feature groups:**

1. **Energy / loudness** (6 features) — RMS mean/std/min/max, energy
   spike count and rate. Distraction events cause spikes.
2. **Spectral** (52 features) — spectral centroid, bandwidth, roll-off,
   zero-crossing rate; 13 mel-band mean+std (×2); 13 MFCC mean+std (×2).
   Captures timbre and frequency content.
3. **Voice activity** (4 features) — speech ratio, silence ratio, longest
   continuous speech run, count of distinct speech segments.
   The longest-speech-run feature is the most direct signal of sustained
   talking (a key distraction cue).
4. **Pitch via Parselmouth** (6 features) — pitch mean/std/range, voiced
   ratio, intensity mean/std. Parselmouth is optional; if not installed,
   these columns are zeros and the rest of the pipeline still works.

The `extract_features(wav_path)` function is the **public interface**
for `Combined/multimodal_attention_detector.py` and any other code that
needs to compute features from an audio window. Import it directly:

```python
from feature_extractor import extract_features
feats = extract_features("path/to/audio.wav")
```

### 4.5 `train_model.py` — Attention Classifier

**Role:** trains and evaluates the binary classifier.

**What it does:**

- Loads `features.csv` and separates feature columns from metadata
  (file, person, label).
- Trains **two models** for comparison:
  - `LogisticRegression` with `StandardScaler` and class-balanced weighting.
  - `RandomForestClassifier` (200 trees) with the same scaler and balanced
    weighting.
- Evaluates each with **`GroupKFold` cross-validation grouped by person**
  — every participant is the test set in exactly one fold. This is the
  single most important design choice in the script: it prevents voice
  leakage and gives a reliable averaged score rather than one
  lucky/unlucky split.
- Reports per-fold and averaged accuracy / precision / recall / F1.
  **Recall is the priority metric:** missing a distracted student is a
  worse failure than a false alarm.
- The better model (by F1) becomes the "best", and:
  - A confusion matrix is plotted from pooled predictions.
  - For random forest, a feature-importance plot is produced.
  - The final model is retrained on **all** data and saved as
    `trained_model.joblib`.

**Output:** `model_output/` containing `model_results.txt`,
`confusion_matrix.png`, `feature_importance.png`, `trained_model.joblib`.

The saved `trained_model.joblib` is the artifact the fusion layer
consumes — it bundles the model and the expected feature column list.

### 4.6 `temporal_smoothing.py` — The One Improvement Pass

**Role:** post-processes per-chunk predictions to reduce noise. Real
attention does not flicker chunk-to-chunk — a single misclassified chunk
in the middle of a focused stretch is more likely an error than a real
event.

**What it does:**

1. Loads the trained model and `features.csv`.
2. Orders each person's chunks in time (by chunk number).
3. Runs the model to get raw per-chunk predictions.
4. Applies a **centred majority-vote sliding window** (default 3 chunks),
   so each prediction is decided together with its neighbours.
5. Reports accuracy / precision / recall / F1 **before vs after** smoothing.
6. Gives an explicit verdict: keep smoothing, no difference, or discard it.

This directly mirrors the **temporal hysteresis** idea in the project
proposal.

### 4.7 `generate_report.py` — Writeup-Ready Summary

**Role:** assembles every output into a clean report you can paste into
the project writeup.

**What it produces:**

- `model_output/FINAL_REPORT.md` — Markdown with dataset stats, per-model
  metrics, smoothing comparison, and a pre-written limitations section.
- `model_output/results_summary.png` — a single combined figure: label
  balance, model comparison, smoothing effect.

### 4.8 `ravdness_verify.py` — Independent Pipeline Validation

**Role:** validates the feature extraction pipeline against the standard
RAVDESS speech-emotion dataset, without needing your own recordings.

**Why this exists:** the feature extractor is the foundation of the
audio component. It is worth confirming it produces meaningful features
on real labelled speech before collecting your own data.

**How it works:**

- Parses RAVDESS filenames (encoded as `mod-vocal-EMOTION-int-stmt-rep-ACTOR.wav`)
  to obtain each clip's emotion and actor.
- Calls the **exact same** `extract_features()` function from
  `feature_extractor.py`, so the test exercises real code.
- Collapses 8 emotions into a 2-class problem: low arousal
  (neutral, calm, sad) vs high arousal (angry, happy, fearful, surprised,
  disgust).
- Trains a logistic regression with actor-grouped cross-validation.
- Reports a verdict: PASS (F1 ≥ 0.70), WEAK (≥ 0.55), or CONCERN.

**Important:** RAVDESS has emotion labels, not attention labels. It
validates the feature pipeline **code**, not the attention model. The
attention model is trained only on your own recordings.

### 4.9 `test_setup_helper.py` — Folder Setup and Validation

**Role:** safe folder management and pre-flight validation, so you catch
mistakes before they waste a pipeline run.

**Two modes:**

- **`setup`** — creates per-person folders. Non-destructive: existing
  folders and their contents are never touched. Reports which folders
  were created vs already existed.

  Add new people by editing the `TEST_PEOPLE` list at the top of the
  file and running `setup` again — only new folders are created.

- **`check`** — scans recordings and produces a numbered list of any
  problems. It verifies:
  - At least 2 person folders exist (GroupKFold needs ≥ 2 groups).
  - Each file has a valid label keyword in its filename.
  - Each person has both `attentive` and `distracted` files.
  - Warns about clips < 60 seconds (may not survive chunking).

  Outputs `READY` or `NOT READY` with explicit fixes.

### 4.10 `run_all_test.py` — Full Pipeline + Output Validation

**Role:** runs `audioconverter.py`, `feature_extractor.py`, and
`train_model.py` in sequence and verifies each output with explicit
PASS/FAIL checks. If a script crashes it catches the error, prints it,
and stops rather than continuing into a broken state.

Use this when:
- Setting up the pipeline for the first time, to confirm everything runs.
- Verifying changes to a script haven't broken anything.

### 4.11 `m4a_to_wav.py` — Format Helper

**Role:** small utility for batch-converting `.m4a` files to `.wav` in one folder.

The main pipeline already converts m4a, so this is only needed when you want to pre-convert before running the full pipeline — for example, if you want to inspect or edit recordings in WAV form first.

**Edit the path at the bottom of the file** to point to the folder you want to convert.

### 4.12 `predict_audio.py` — Inference Helper

**Role:** run the trained classifier model on unlabeled recordings (Type 2 data) to predict attentive vs. distracted states over sliding windows without requiring labels.

It loads `model_output/trained_model.joblib`, splits long files into 30–60 second windows, extracts features, and outputs predictions and confidence scores along with an overall file verdict.

### 4.13 `sort_unsorted.py` — Dataset Sorter

**Role:** parses files dropped into `unsorted_audios/`, extracts the speaker's name, checks for valid label keywords, and moves them to the appropriate `audio/<Person>/` directory (creating the directory if needed).

---

## 5. Full Pipeline Walkthrough

This is the **happy path** assuming you've collected real recordings.

```bash
# 1) Set up folders and drop recordings into them
python test_setup_helper.py setup
# (recordings go into audio/<Person>/ named with category keywords)

# 2) Validate everything is correctly named and placed
python test_setup_helper.py check
# Fix anything it flags until it says READY.

# 3) Run the full pipeline + verification
python audioconverter.py
# This runs Stages 1–6: convert, transcribe, chunk, filter, split, verify.

# 4) (Optional) Export human-readable transcript PDFs
python export_transcripts.py

# 5) Extract features
python feature_extractor.py

# 6) Train and evaluate
python train_model.py

# 7) Apply temporal smoothing as a one-pass improvement
python temporal_smoothing.py

# 8) Assemble the final writeup-ready report
python generate_report.py
```

**To validate the feature pipeline against RAVDESS** (independent of
your own data):

```bash
python ravdness_verify.py
```

After this completes, the fusion layer can load
`model_output/trained_model.joblib` and use the `extract_features()`
function to compute `s_audio` for any audio window.

---

## 6. Data Collection Protocol

### 6.1 Equipment

- **Use your laptop's built-in microphone** (or basic earbuds). Match
  realistic deployment hardware. Do NOT use a high-quality external
  mic (lavalier, DJI Mic, studio mic) — a model trained on pristine
  audio will fail on ordinary laptop audio.
- Play the lecture on speakers, OR wear earbuds — both work, but be
  consistent within a session.

### 6.2 The Five Recording Categories Per Person

| Category | Time | What the mic captures |
|----------|------|----------------------|
| Attentive / Focused | 12 min | Mostly quiet, occasional natural "hmm"/"ok" reactions |
| Distracted: Talking | 8 min | Sustained back-and-forth conversation |
| Distracted: Environmental | 8 min | Phone, movement, eating, ambient activity |
| Disengaged: Passive | 8 min | Long flat silence with NO micro-vocalisations |
| Brief Interruption | 6 min | Short 20–40 s exchanges, then back to focus |
| **Total per person** | **~42 min** | |

For the binary model, the first and fifth categories collapse to
**attentive**; the rest to **distracted**.

### 6.3 The Micro-Vocalisation Rule

When recording **focused** clips, react naturally — let "hmm", "ok",
"yeah" happen on their own. The single most valuable signal in the
dataset is the difference between a focused student (occasional reactive
sounds) and a zoned-out student (flat silence). If focused recordings
are unnaturally silent, the model loses its best cue.

### 6.4 File Naming

Files must include a label keyword in the name. The keyword IS the label.

```
Shlok_lec_focused_1.wav        -> attentive
Shlok_lec_talking_1.wav        -> distracted
Shubhan_lec_environment_2.wav  -> distracted
Mitali_lec_passive_1.wav       -> distracted
Shambhavi_lec_brief_1.wav      -> attentive
```

Place each person's files in their own folder under `audio/`.

---

## 7. How to Read the Results

After `train_model.py` finishes:

- **`model_results.txt`** — full text report with per-fold metrics, the
  per-model summary, and the chosen best model.
- **`confusion_matrix.png`** — what kinds of mistakes the model makes.
  More distracted-as-attentive errors is the bad failure mode for this
  application; the priority is *catching* distraction, not avoiding
  false alarms.
- **`feature_importance.png`** (random forest only) — which features
  actually drove decisions. A useful sanity check that the model is
  using the features you'd expect (voice-activity, energy, MFCC) rather
  than spurious ones.

The headline metric is **recall on the distracted class** — what fraction
of genuinely distracted chunks the model correctly catches. This is
what the audio component reports to the rest of the project as its
performance number.

---

## 8. Design Decisions Worth Knowing

These are choices the audio component makes that strongly affect the
results.

### 8.1 Speaker-aware split

The train/test split divides **people**, not chunks. A model with chunks
from the same person in both train and test could score well by
memorising voices instead of learning attention. The pipeline asserts
no-person-overlap explicitly. With few participants, the further step is
`GroupKFold` cross-validation in `train_model.py`, rotating every person
through the test fold.

### 8.2 Filename-as-label

Labels are derived from keywords in the filename. This means the act of
naming a recording during collection **is** the labelling. No separate,
error-prone manual annotation pass is needed.

### 8.3 WER is reported but not used for verdict

On long dialogue-heavy lectures, length mismatch between Whisper output
and a written transcript can push WER over 100 % even when transcription
is good. `content_overlap` (order-insensitive) drives the verdict.

### 8.4 Cut at the midpoint of the silence gap

Stage 3 places its cut at the midpoint of a long pause, not at the moment
speech stops. This gives both chunk edges a buffer of silence, so the
chunks reliably start and end in quiet.

### 8.5 Lazy Whisper loading + skip-existing everywhere

If a transcript already exists, Whisper is never even loaded. Every stage
skips outputs that already exist. The pipeline is cheap to re-run as new
data arrives. The cost: changing a parameter requires manually deleting
the relevant old output.

### 8.6 Recall as the priority metric

`POSITIVE_LABEL = "distracted"`. Missing a distracted student (false
negative) is a worse failure than raising a false alarm on a focused one.
Recall is the headline number, not accuracy or F1.

### 8.7 Same code path for lecture audio and student audio

The pipeline can process both. They share folders, conventions, and code
— but they are conceptually distinct streams within the larger project.
Lecture audio describes *content*; student audio describes the *watcher*.
The attention model is trained only on student audio. The lecture-audio
path exists to support the transcript / content-classifier line of work,
which may live in a sibling component.

---

## 9. Known Limitations

State these honestly in any evaluation of the audio component.

- **Small participant pool.** Four participants gives a test set of one
  person per cross-validation fold. Results are a proof-of-concept, not a
  generalisation claim.
- **Audio-only.** The visual modality (head pose, gaze) belongs to the
  video component and is what resolves several of audio's blind spots —
  in particular, the short-conversation case where a student briefly
  talks while still facing the lecture.
- **Binary classification.** The five recorded categories collapse to
  attentive vs distracted. Finer-grained classification would need more
  data.
- **The short-conversation ambiguity.** Audio alone cannot perfectly
  distinguish a brief on-topic exchange from genuine disengagement.
  Mitigated within this component by temporal smoothing and by recording
  the brief-interruption category explicitly. The fuller fix is the
  video component — head pose and gaze can confirm a student is still
  oriented toward the screen.
- **Passive disengagement.** A silently zoned-out student is acoustically
  similar to a silently focused one — both are quiet. The system relies
  on the *absence* of micro-vocalisations, which is a weaker cue than an
  explicit signal.

---

## 10. Troubleshooting

**`ffmpeg not found`**
Install ffmpeg and ensure it is on your PATH. Test with `ffmpeg -version`.

**Whisper model download is slow or hangs**
The base model is ~150 MB. Run on a stable connection. Once downloaded
it is cached and never re-downloaded.

**`feature_extractor.py` writes 0 rows**
Likely the clips were too short and got filtered. Record clips of at
least 15–30 seconds, and check `audio_chunks/<Person>/metadata_with_quality.csv`
to see which chunks were rejected and why.

**`train_model.py` says "need ≥ 2 participants"**
All your data is in one person folder, or only one folder has chunks
that survived filtering. Make sure you have ≥ 2 person folders under
`audio_chunks/`, each with at least one good chunk.

**WER is over 100 %**
This is expected on dialogue-heavy transcripts; read `content_overlap`
and `term_preservation` instead. See the verification section.

**Verification says `GT_TEXT_EMPTY`**
PDF text extraction returned nothing. Either no PDF library is installed
(`pip install pdfplumber pypdf`), or the PDF is a scanned image with no
text layer (try selecting text in the PDF manually — if you can't, it's
scanned and needs OCR).

**`praat-parselmouth` won't install**
The pitch features will be zeros, the rest of the pipeline still works.
You can fix it later without re-running everything else.

**Changing `MIN_PAUSE_SEC` had no effect**
Stage 3 skips lectures whose chunks already exist. Delete the
corresponding `.wav` files in `audio_chunks/<Person>/` and re-run.

---

*This README documents the audio component. For the full project overview
and fusion layer, see [`../README.md`](../README.md) and
[`../Combined/README_combined.md`](../Combined/README_combined.md).*
