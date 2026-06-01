"""
Audio Preprocessing Pipeline for StayTuned (ECE 228)
=====================================================

Full pipeline:
  Stage 1: Convert raw audio/video to 16kHz mono WAV
  Stage 2: Transcribe with Whisper to get word-level timestamps
  Stage 3: Split audio at natural pause boundaries
  Stage 4: Filter out low-quality chunks (silence, too short, music-only)
  Stage 5: Speaker-aware train/test split

Input:  data/raw/<professor>_<topic>.<mp4|mp3|wav|m4a|...>
Output: data/chunks/<professor>_<topic>/chunk_NNN.wav
        data/chunks/train.csv
        data/chunks/test.csv

Requirements:
  pip install openai-whisper pydub librosa scikit-learn pandas numpy
  ffmpeg installed system-wide
"""

import os
import json
import glob
import subprocess
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from pydub import AudioSegment
import librosa
import whisper
from sklearn.model_selection import GroupShuffleSplit


# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────

RAW_DIR          = "E:/Project/audio"                     # contains Gilbert_Strang/, Patrik_Winston/, ...
CONVERTED_DIR    = "E:/Project/audio_conversion_output"    # 16k mono WAV output
CHUNKS_DIR       = "E:/Project/audio_chunks"               # split chunks output
TRANSCRIPT_DIR   = "E:/Project/audio_transcripts"          # whisper JSON output

# Person name → initials. The keys are the subfolder names under RAW_DIR,
# the values are used everywhere downstream (chunk filenames, output folders).
#
# IMPORTANT: every value MUST be unique. If two folders map to the same
# initials, their data silently merges in audio_conversion_output/ and
# (worse) the speaker-aware train/test split breaks because the model
# treats them as the same person. Add a row here whenever a new person
# joins, and pick a unique code.
PROFESSOR_INITIALS = {
    # Lecture sources
    "Gilbert_Strang": "GS",
    "Patrik_Winston": "PW",
    # Team members — explicit unique codes (single-letter fallback would
    # collide for Shlok / Shubhan / Shambhavi which all start with 'S')
    "Shlok":          "SHL",
    "Shubhan":        "SHU",
    "Shambhavi":      "SHA",
    "Mitali":         "MIT",
    # Test (external, non-team) people go here as you add them, e.g.:
    # "TestPerson_A": "TPA",
}

# When the suffix below is present in a transcript folder name we strip it.
TRANSCRIPT_FOLDER_SUFFIX_GENERATED = "_Generated"
TRANSCRIPT_FOLDER_SUFFIX_GROUND    = "_Transcript"

TARGET_SR       = 16000   # Whisper expects 16kHz
TARGET_CHANNELS = 1       # mono

WHISPER_MODEL   = "base"  # "tiny" / "base" / "small"

MIN_CHUNK_SEC   = 5
MAX_CHUNK_SEC   = 10
MIN_PAUSE_SEC   = 1.0   # lowered from 2.0 to allow shorter pause splits at 5-10s resolution

# Quality filter thresholds
MIN_SPEECH_RATIO = 0.30
MIN_DURATION_SEC = 5
RMS_THRESHOLD    = 0.01

# Train/test split
TEST_SIZE     = 0.2
RANDOM_SEED   = 42

# ─────────────────────────────────────────────────────────────────
# PARALLELISM
# ─────────────────────────────────────────────────────────────────
# Number of worker processes for CPU-bound stages (conversion, splitting,
# quality filtering). None -> auto (uses os.cpu_count()).
MAX_WORKERS = None

# Whisper transcription workers. Transcription is heavy on RAM/CPU; running
# several at once can thrash a laptop. 1 is safest (Whisper already uses
# multiple cores internally). Bump to 2 only if you have >=16GB RAM / a GPU.
WHISPER_WORKERS = 1


def _resolve_workers(n=None):
    """Pick a sensible worker count."""
    if n is not None:
        return max(1, n)
    cpu = os.cpu_count() or 2
    # Leave one core free for the OS / main process
    return max(1, cpu - 1)


def professor_initials(prof_folder: str) -> str:
    """Get the unique short code for a person/professor folder.

    Strategy:
      1. Explicit lookup in PROFESSOR_INITIALS (preferred — always unique).
      2. Fallback if not listed: take the FIRST THREE letters of the folder
         name in uppercase, so a single-word name like 'Shubhan' yields
         'SHU' (not the dangerously-collision-prone single 'S'). For
         multi-word folders ('Gilbert_Strang') first-letter-of-each-part
         is still used because it makes more sense ('GS').

    A warning is printed for any fallback so the user knows they should
    add an explicit entry to PROFESSOR_INITIALS.
    """
    if prof_folder in PROFESSOR_INITIALS:
        return PROFESSOR_INITIALS[prof_folder]

    parts = prof_folder.split("_")
    if len(parts) >= 2:
        code = "".join(p[0].upper() for p in parts if p)
    else:
        # Single-word folder — first 3 chars is far safer than first 1
        code = prof_folder[:3].upper()

    print(f"  [WARN] '{prof_folder}' is not in PROFESSOR_INITIALS — "
          f"using fallback code '{code}'. Add an explicit unique entry to "
          f"PROFESSOR_INITIALS to avoid collisions.")
    return code


def _validate_initials_map():
    """Refuse to start if PROFESSOR_INITIALS contains a duplicate value.
    Two folders mapping to the same code would silently merge their data
    and quietly break the speaker-aware train/test split.
    """
    seen = {}
    for folder, code in PROFESSOR_INITIALS.items():
        if code in seen:
            raise ValueError(
                f"PROFESSOR_INITIALS has a duplicate code '{code}' — "
                f"used for BOTH '{seen[code]}' and '{folder}'. "
                f"Every value in PROFESSOR_INITIALS must be unique. "
                f"Edit the dictionary at the top of this file."
            )
        seen[code] = folder


# Run the validation as soon as the module loads.
_validate_initials_map()


# ─────────────────────────────────────────────────────────────────
# STAGE 1: CONVERT TO 16kHz MONO WAV
# ─────────────────────────────────────────────────────────────────

def convert_to_standard_wav(input_path: str, output_path: str) -> bool:
    """
    Convert any audio/video file to 16kHz mono WAV using ffmpeg.
    Returns True on success.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",                       # overwrite if exists
        "-i", input_path,
        "-ac", str(TARGET_CHANNELS),   # mono
        "-ar", str(TARGET_SR),         # 16kHz
        "-acodec", "pcm_s16le",        # standard WAV codec
        "-loglevel", "error",          # quiet
        output_path,
    ]

    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [!] ffmpeg failed for {input_path}: {e}")
        return False


def _convert_one(job):
    """Worker: convert a single file. job = (inp, out_path, prof_full, initials, stem)."""
    inp, out_path, prof_full, initials, stem = job
    ok = convert_to_standard_wav(inp, out_path)
    return (ok, out_path, prof_full, initials, stem, Path(inp).name)


def stage1_convert_all():
    """Convert every file under RAW_DIR/<Professor>/ to 16kHz mono WAV.

    Conversion runs in parallel across MAX_WORKERS processes since each
    ffmpeg call is independent and CPU-bound.
    """
    os.makedirs(CONVERTED_DIR, exist_ok=True)

    extensions = {".mp3", ".mp4", ".m4a", ".wav", ".webm", ".mkv", ".flac", ".aac", ".ogg"}
    raw_root = os.path.abspath(RAW_DIR)
    input_files = []
    for root, dirs, files in os.walk(raw_root):
        # Prevent walking into lecture folders
        dirs[:] = [d for d in dirs if d not in ("Gilbert_Strang", "Patrik_Winston")]
        for fname in files:
            if Path(fname).suffix.lower() in extensions:
                input_files.append(os.path.join(root, fname))
    input_files.sort()

    if not input_files:
        print(f"[!] No files found in {RAW_DIR}/ (recursive). Put your lecture files there.")
        return []

    print(f"\n=== Stage 1: Converting {len(input_files)} files to {TARGET_SR}Hz mono WAV ===")
    print(f"  RAW_DIR resolved to: {raw_root}")

    converted = []   # already-done files go straight in
    jobs = []        # files that actually need conversion
    skipped = 0

    for inp in input_files:
        stem = Path(inp).stem
        file_dir = Path(inp).resolve().parent
        try:
            rel_parts = file_dir.relative_to(Path(raw_root)).parts
        except ValueError:
            rel_parts = ()

        if not rel_parts:
            print(f"  [!] {inp} is directly in {RAW_DIR}/ (not in a professor subfolder) — skipping")
            continue

        prof_full = rel_parts[0]
        initials = professor_initials(prof_full)
        out_dir  = os.path.join(CONVERTED_DIR, initials)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{stem}_16k.wav")

        if os.path.exists(out_path):
            converted.append((out_path, prof_full, initials, stem))
            skipped += 1
        else:
            jobs.append((inp, out_path, prof_full, initials, stem))

    workers = _resolve_workers(MAX_WORKERS)
    if jobs:
        print(f"  Converting {len(jobs)} new files using {workers} parallel workers...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_convert_one, j): j for j in jobs}
            for fut in as_completed(futures):
                ok, out_path, prof_full, initials, stem, src_name = fut.result()
                if ok:
                    print(f"  [done] {prof_full}/{src_name}  ->  {initials}/{Path(out_path).name}")
                    converted.append((out_path, prof_full, initials, stem))
                else:
                    print(f"  [FAIL] {prof_full}/{src_name}")
    print(f"  Converted {len(jobs)} new files, {skipped} already done.")
    return converted


# ─────────────────────────────────────────────────────────────────
# STAGE 2: TRANSCRIBE WITH WORD TIMESTAMPS
# ─────────────────────────────────────────────────────────────────

def find_existing_transcript(stem: str):
    """Search every subfolder (recursively) of TRANSCRIPT_DIR for an
    already-generated transcript JSON matching this lecture stem.

    Returns the path to the JSON if found, else None.
    Matches '<stem>.json' regardless of which subfolder it lives in.
    """
    if not os.path.exists(TRANSCRIPT_DIR):
        return None

    # Recursively look for <stem>.json anywhere under TRANSCRIPT_DIR
    for root, _, files in os.walk(TRANSCRIPT_DIR):
        for fname in files:
            if fname.lower() == f"{stem.lower()}.json":
                return os.path.join(root, fname)
    return None


def _transcribe_one(job):
    """Worker: transcribe a single wav. Each worker loads its own Whisper model.
    job = (wav_path, out_json, generated_folder, model_name, initials, stem)
    """
    wav_path, out_json, generated_folder, model_name, initials, stem = job
    # Each process loads the model independently
    model = whisper.load_model(model_name)
    result = model.transcribe(
        wav_path,
        word_timestamps=True,
        language="en",
        fp16=False,
        verbose=False,
    )
    os.makedirs(generated_folder, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    return (out_json, initials, stem)


def stage2_transcribe(converted_records, model_name=WHISPER_MODEL):
    """Transcribe each wav, save JSON with word-level timestamps under
    audio_transcripts/<INITIALS>_Generated/<stem>.json.

    Existing transcripts (in any subfolder) are reused. New transcriptions
    run in parallel across WHISPER_WORKERS processes.
    """
    print(f"\n=== Stage 2: Transcribing with Whisper-{model_name} ===")

    transcripts = []   # already-done -> straight in
    jobs = []          # (wav_path, prof_full, initials, stem, out_json, generated_folder)

    for wav_path, prof_full, initials, stem in converted_records:
        generated_folder = os.path.join(TRANSCRIPT_DIR, f"{initials}{TRANSCRIPT_FOLDER_SUFFIX_GENERATED}")
        out_json = os.path.join(generated_folder, f"{stem}.json")

        existing = out_json if os.path.exists(out_json) else find_existing_transcript(stem)
        if existing is not None:
            rel = os.path.relpath(existing, TRANSCRIPT_DIR)
            print(f"  - {stem}: transcript already exists ({rel}), skipping")
            with open(existing) as f:
                result = json.load(f)
            transcripts.append((wav_path, prof_full, initials, stem, result))
        else:
            jobs.append((wav_path, prof_full, initials, stem, out_json, generated_folder))

    if jobs:
        workers = _resolve_workers(WHISPER_WORKERS)
        print(f"  Transcribing {len(jobs)} new lecture(s) using {workers} parallel worker(s)...")
        if workers == 1:
            print(f"  (set WHISPER_WORKERS=2 at the top of the file to parallelize, "
                  f"if you have >=16GB RAM or a GPU)")

        worker_jobs = [
            (wav, oj, gf, model_name, ini, st)
            for (wav, pf, ini, st, oj, gf) in jobs
        ]
        # Map back from out_json -> (wav, prof_full, initials, stem)
        meta = {oj: (wav, pf, ini, st) for (wav, pf, ini, st, oj, gf) in jobs}

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_transcribe_one, wj) for wj in worker_jobs]
            for fut in as_completed(futures):
                out_json, initials, stem = fut.result()
                print(f"  [done] transcribed {initials}/{stem}")
                wav, pf, ini, st = meta[out_json]
                with open(out_json) as f:
                    result = json.load(f)
                transcripts.append((wav, pf, ini, st, result))

    return transcripts


# ─────────────────────────────────────────────────────────────────
# STAGE 3: FIND PAUSE-BASED CUT POINTS AND SPLIT
# ─────────────────────────────────────────────────────────────────

def find_pause_based_cuts(whisper_result,
                          min_pause_sec=MIN_PAUSE_SEC,
                          min_chunk_sec=MIN_CHUNK_SEC,
                          max_chunk_sec=MAX_CHUNK_SEC):
    """
    Find cut points at natural pauses.
    Strategy: walk through every word and cut when we hit a pause
    that's long enough AND the chunk is at least min_chunk_sec long,
    OR force a cut if chunk exceeds max_chunk_sec.
    """
    # Collect all words across all segments
    all_words = []
    for seg in whisper_result.get("segments", []):
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                all_words.append(w)

    if not all_words:
        return [0.0]

    cut_points = [all_words[0]["start"]]
    last_cut = cut_points[0]

    for i in range(1, len(all_words)):
        prev_end = all_words[i - 1]["end"]
        curr_start = all_words[i]["start"]
        pause = curr_start - prev_end
        chunk_so_far = prev_end - last_cut

        force_cut = chunk_so_far >= max_chunk_sec
        natural_cut = pause >= min_pause_sec and chunk_so_far >= min_chunk_sec

        if natural_cut:
            # Cut in the MIDDLE of the silence gap. This gives the ending
            # chunk a trailing buffer of silence and the next chunk a
            # leading buffer — so both edges land in genuine quiet, not
            # exactly on a word boundary.
            cut_at = prev_end + pause / 2.0
            cut_points.append(cut_at)
            last_cut = cut_at
        elif force_cut:
            # No real pause available — cut at the word boundary anyway.
            cut_points.append(prev_end)
            last_cut = prev_end

    # Always include the end of the last word
    final_end = all_words[-1]["end"]
    if cut_points[-1] < final_end:
        cut_points.append(final_end)

    return cut_points


def split_audio(wav_path, cut_points, output_dir, speaker_name, chunk_basename):
    """Cut wav into chunks based on cut_points (in seconds).
    Each chunk is named: {chunk_basename}_chunk_NNN.wav"""
    os.makedirs(output_dir, exist_ok=True)
    audio = AudioSegment.from_wav(wav_path)

    chunks_meta = []
    for i in range(len(cut_points) - 1):
        start_ms = int(cut_points[i] * 1000)
        end_ms = int(cut_points[i + 1] * 1000)

        if (end_ms - start_ms) / 1000.0 < MIN_DURATION_SEC:
            continue

        chunk = audio[start_ms:end_ms]
        chunk_name = f"{chunk_basename}_chunk_{i:03d}.wav"
        chunk_path = os.path.join(output_dir, chunk_name)
        chunk.export(chunk_path, format="wav")

        chunks_meta.append({
            "file": chunk_path,
            "speaker": speaker_name,
            "source": Path(wav_path).name,
            "start_sec": round(cut_points[i], 2),
            "end_sec": round(cut_points[i + 1], 2),
            "duration_sec": round(cut_points[i + 1] - cut_points[i], 2),
        })

    return chunks_meta


def stage3_split_all(transcripts):
    """Split each transcribed wav into pause-based chunks.

    Each chunk goes to:
        audio_chunks/<INITIALS>/<INITIALS>_<original_stem>_chunk_NNN.wav
    """
    print(f"\n=== Stage 3: Splitting audio at natural pauses ===")
    all_meta = []

    for wav_path, prof_full, initials, stem, result in transcripts:
        chunks_dir = os.path.join(CHUNKS_DIR, initials)
        os.makedirs(chunks_dir, exist_ok=True)

        # Chunk filename will be like "GS_lecture1_chunk_000.wav"
        chunk_basename = f"{initials}_{stem}"

        # Skip if chunks already exist for this lecture
        existing_chunks = sorted(glob.glob(
            os.path.join(chunks_dir, f"{chunk_basename}_chunk_*.wav")
        ))
        if existing_chunks:
            print(f"  - {initials}/{stem}: {len(existing_chunks)} chunks already exist, skipping split")
            for chunk_path in existing_chunks:
                dur = AudioSegment.from_wav(chunk_path).duration_seconds
                all_meta.append({
                    "file": chunk_path,
                    "speaker": initials,
                    "source": Path(wav_path).name,
                    "start_sec": None,
                    "end_sec": None,
                    "duration_sec": round(dur, 2),
                })
            continue

        cuts = find_pause_based_cuts(result)
        if len(cuts) <= 1:
            # Empty transcript (e.g. typing or silence) -> force-split at fixed 45-second intervals
            audio_len_sec = AudioSegment.from_wav(wav_path).duration_seconds
            cuts = list(np.arange(0.0, audio_len_sec, (MAX_CHUNK_SEC + MIN_CHUNK_SEC) / 2))
            if not cuts or cuts[-1] < audio_len_sec:
                cuts.append(audio_len_sec)
        chunks = split_audio(
            wav_path,
            cuts,
            output_dir=chunks_dir,
            speaker_name=initials,
            chunk_basename=chunk_basename,
        )
        if not chunks:
            # If no chunks were created (e.g. all pause-based chunks were too short), fallback to fixed intervals
            audio_len_sec = AudioSegment.from_wav(wav_path).duration_seconds
            cuts = list(np.arange(0.0, audio_len_sec, (MAX_CHUNK_SEC + MIN_CHUNK_SEC) / 2))
            if not cuts or cuts[-1] < audio_len_sec:
                cuts.append(audio_len_sec)
            chunks = split_audio(
                wav_path,
                cuts,
                output_dir=chunks_dir,
                speaker_name=initials,
                chunk_basename=chunk_basename,
            )
        print(f"  - {initials}/{stem}: {len(chunks)} chunks created")
        all_meta.extend(chunks)

    df = pd.DataFrame(all_meta)
    print(f"  Total chunks: {len(df)}")
    return df


# ─────────────────────────────────────────────────────────────────
# STAGE 4: QUALITY FILTER
# ─────────────────────────────────────────────────────────────────

def assess_chunk_quality(wav_path):
    """
    Return a dict of quality metrics + a boolean 'is_good' flag.
    Filters out:
      - chunks that are too short
      - chunks dominated by silence
      - chunks with abnormally low or high energy (likely music intro / dead air)
    """
    try:
        y, sr = librosa.load(wav_path, sr=TARGET_SR)
    except Exception as e:
        return {"is_good": False, "reason": f"load_failed: {e}",
                "duration": 0, "speech_ratio": 0, "mean_rms": 0}

    duration = len(y) / sr
    if duration < MIN_DURATION_SEC:
        return {"is_good": False, "reason": "too_short",
                "duration": duration, "speech_ratio": 0, "mean_rms": 0}

    # Frame-level RMS energy
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    mean_rms = float(np.mean(rms))
    voiced_frames = int(np.sum(rms > RMS_THRESHOLD))
    speech_ratio = voiced_frames / len(rms) if len(rms) > 0 else 0.0

    # Check if this is a known attentive category from the source filename
    is_attentive_source = any(k in Path(wav_path).name.lower() for k in ["focused", "brief"])

    if speech_ratio < MIN_SPEECH_RATIO and not is_attentive_source:
        return {"is_good": False, "reason": "too_silent",
                "duration": duration, "speech_ratio": speech_ratio,
                "mean_rms": mean_rms}

    # Optional: filter out chunks that are too uniformly loud (probably music)
    rms_std = float(np.std(rms))
    if rms_std < 0.005 and mean_rms > 0.05:
        return {"is_good": False, "reason": "uniform_loud_likely_music",
                "duration": duration, "speech_ratio": speech_ratio,
                "mean_rms": mean_rms}

    return {"is_good": True, "reason": "ok",
            "duration": duration, "speech_ratio": speech_ratio,
            "mean_rms": mean_rms}


def stage4_filter_chunks(df: pd.DataFrame):
    """Apply quality filter and produce a clean metadata file per professor.

    Quality assessment of each chunk runs in parallel — each chunk is an
    independent audio file load + RMS computation.
    """
    print(f"\n=== Stage 4: Filtering low-quality chunks ===")

    files = df["file"].tolist()
    workers = _resolve_workers(MAX_WORKERS)

    if len(files) > 1 and workers > 1:
        print(f"  Assessing {len(files)} chunks using {workers} parallel workers...")
        results = [None] * len(files)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(assess_chunk_quality, f): i
                for i, f in enumerate(files)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
    else:
        results = [assess_chunk_quality(f) for f in files]

    results_df = pd.DataFrame(results)
    df = pd.concat([df.reset_index(drop=True), results_df.reset_index(drop=True)], axis=1)

    rejected = df[~df["is_good"]]
    kept = df[df["is_good"]].copy()

    print(f"  Kept {len(kept)} / {len(df)} chunks")
    if len(rejected) > 0:
        print(f"  Rejection breakdown:")
        for reason, count in rejected["reason"].value_counts().items():
            print(f"    - {reason}: {count}")

    # Save per-professor metadata files inside audio_chunks/<INITIALS>/
    for initials in df["speaker"].unique():
        prof_df = df[df["speaker"] == initials]
        prof_kept = kept[kept["speaker"] == initials]
        prof_dir = os.path.join(CHUNKS_DIR, initials)
        os.makedirs(prof_dir, exist_ok=True)
        prof_df.to_csv(os.path.join(prof_dir, "metadata_all.csv"), index=False)
        prof_df.to_csv(os.path.join(prof_dir, "metadata_with_quality.csv"), index=False)
        prof_kept.to_csv(os.path.join(prof_dir, "metadata_clean.csv"), index=False)

    return kept


# ─────────────────────────────────────────────────────────────────
# STAGE 5: SPEAKER-AWARE TRAIN/TEST SPLIT
# ─────────────────────────────────────────────────────────────────

def stage5_split_train_test(df: pd.DataFrame):
    """Split by speaker (professor initials) to prevent voice leakage."""
    print(f"\n=== Stage 5: Speaker-aware train/test split ===")

    n_speakers = df["speaker"].nunique()
    if n_speakers < 2:
        print(f"  [!] Only {n_speakers} speaker(s) — cannot do speaker-aware split.")
        print(f"  Saving everything as train.")
        # Save train.csv per professor
        for initials in df["speaker"].unique():
            prof_df = df[df["speaker"] == initials]
            prof_dir = os.path.join(CHUNKS_DIR, initials)
            prof_df.to_csv(os.path.join(prof_dir, "train.csv"), index=False)
        return df, pd.DataFrame()

    splitter = GroupShuffleSplit(test_size=TEST_SIZE, n_splits=1, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["speaker"]))

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    train_speakers = sorted(df_train["speaker"].unique())
    test_speakers = sorted(df_test["speaker"].unique())

    print(f"  Train: {len(df_train)} chunks from speakers {train_speakers}")
    print(f"  Test:  {len(df_test)} chunks from speakers {test_speakers}")

    overlap = set(train_speakers) & set(test_speakers)
    assert not overlap, f"Speaker leakage! {overlap}"

    # Save global train/test CSVs at CHUNKS_DIR top level
    df_train.to_csv(os.path.join(CHUNKS_DIR, "train.csv"), index=False)
    df_test.to_csv(os.path.join(CHUNKS_DIR, "test.csv"), index=False)
    return df_train, df_test


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main(run_verification: bool = True):
    print("=" * 64)
    print("StayTuned Audio Preprocessing Pipeline")
    print("=" * 64)

    # Stage 1: Convert
    converted_files = stage1_convert_all()
    if not converted_files:
        return

    # Stage 2: Transcribe
    transcripts = stage2_transcribe(converted_files)

    # Stage 3: Split at pauses
    df_all = stage3_split_all(transcripts)
    if df_all.empty:
        print("[!] No chunks produced. Check the input files and Whisper output.")
        return

    # Stage 4: Filter bad chunks
    df_clean = stage4_filter_chunks(df_all)
    if df_clean.empty:
        print("[!] All chunks were filtered out. Loosen the thresholds.")
        return

    # Stage 5: Train/test split
    df_train, df_test = stage5_split_train_test(df_clean)

    print("\n" + "=" * 64)
    print("Pipeline complete!")
    print("=" * 64)
    print(f"  Clean chunks: {len(df_clean)}")
    print(f"  Train: {len(df_train)} | Test: {len(df_test)}")
    print(f"\n  Output structure:")
    print(f"    {CONVERTED_DIR}/<INITIALS>/<stem>_16k.wav")
    print(f"    {CHUNKS_DIR}/<INITIALS>/<INITIALS>_<stem>_chunk_NNN.wav")
    print(f"    {CHUNKS_DIR}/<INITIALS>/metadata_clean.csv  (per-professor)")
    print(f"    {CHUNKS_DIR}/train.csv, test.csv         (speaker-aware split)")
    print(f"    {TRANSCRIPT_DIR}/<INITIALS>_Generated/<stem>.json")

    # Stage 6: Verification (optional)
    if run_verification:
        print("\n" + "=" * 64)
        print("Running verification against ground-truth transcripts...")
        print("=" * 64)
        try:
            import verify_audio_quality
            verify_audio_quality.main()
        except ImportError:
            print("[!] verify_audio_quality.py not found in the same folder — skipping verification.")
        except Exception as e:
            print(f"[!] Verification step failed: {e}")
            print("    (Preprocessing output is still valid; you can run verification separately.)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="StayTuned audio preprocessing pipeline")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the verification step at the end")
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel workers for conversion/filtering (default: CPU count - 1)")
    parser.add_argument("--whisper-workers", type=int, default=None,
                        help="parallel Whisper transcription workers (default: 1; "
                             "use 2 only with >=16GB RAM or a GPU)")
    args = parser.parse_args()

    if args.workers is not None:
        MAX_WORKERS = args.workers
    if args.whisper_workers is not None:
        WHISPER_WORKERS = args.whisper_workers

    main(run_verification=not args.no_verify)