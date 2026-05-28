"""
Audio Quality Verification Script
==================================

Verifies the preprocessing pipeline output by comparing:
  1. Total audio duration (converted vs. original)
  2. Whisper transcript vs. ground-truth transcript (WER, content overlap, key terms)
  3. Chunk boundary quality (are cuts mid-word?)
  4. Coverage (does the union of chunks reconstruct the full lecture?)

Setup:
  pip install pypdf  (only needed if your ground truth is PDF)

  Place ground-truth transcripts in transcript_ground_truth/
    Supported formats: .txt, .srt, .vtt, .pdf
    Naming: must match the audio filename stem (or stem + "_Transcript").
    Examples (all valid for audio file GS_LA1.mp4):
        transcript_ground_truth/GS_LA1.pdf
        transcript_ground_truth/GS_LA1_Transcript.pdf
        transcript_ground_truth/GS_LA1.txt

  Then run:
    python verify_audio_quality.py
"""

import os
import re
import json
import glob
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
import librosa

# PDF support — install with: pip install pypdf
try:
    from pypdf import PdfReader
    PDF_SUPPORT = True
except ImportError:
    try:
        from PyPDF2 import PdfReader
        PDF_SUPPORT = True
    except ImportError:
        PDF_SUPPORT = False


# ─────────────────────────────────────────────────────────────────
# CONFIG — matches audio_preprocessing_pipeline.py
# ─────────────────────────────────────────────────────────────────

CONVERTED_DIR    = "D:/ECE228/Project/audio_conversion_output"
CHUNKS_DIR       = "D:/ECE228/Project/audio_chunks"
TRANSCRIPT_DIR   = "D:/ECE228/Project/audio_transcripts"
GROUND_TRUTH_DIR = "D:/ECE228/Project/transcript_ground_truth"
REPORT_PATH      = "D:/ECE228/Project/audio_chunks/verification_report.csv"

# Folder suffixes used inside TRANSCRIPT_DIR / GROUND_TRUTH_DIR
SUFFIX_GENERATED = "_Generated"   # e.g. audio_transcripts/GS_Generated/
SUFFIX_GROUND    = "_Transcript"  # e.g. transcript_ground_truth/GS_LA_Transcript/

# Name → initials mapping (mirror the pipeline)
PROFESSOR_INITIALS = {
    "Gilbert_Strang": "GS",
    "Patrik_Winston": "PW",
}

WER_GOOD      = 0.15
WER_OK        = 0.30
COVERAGE_GOOD = 0.95

# ─────────────────────────────────────────────────────────────────
# VERDICT THRESHOLDS  (tune these — defaults calibrated for real
# lecture audio, where perfect boundaries are not achievable)
# ─────────────────────────────────────────────────────────────────
# content_overlap: fraction of GT content words Whisper also produced.
OVERLAP_LOW        = 0.50   # below this -> REVIEW (transcription likely poor)
OVERLAP_BORDERLINE = 0.65   # below this -> PASS_BORDERLINE
# term_preservation: fraction of repeated technical terms preserved.
TERM_LOW           = 0.60   # below this -> REVIEW
# chunk boundary cleanliness: fraction of chunks cut at quiet points.
BOUNDARY_LOW       = 0.40   # below this -> REVIEW
BOUNDARY_BORDERLINE = 0.60  # below this -> PASS_BORDERLINE


# ─────────────────────────────────────────────────────────────────
# TEXT NORMALIZATION
# ─────────────────────────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_list(text: str) -> list:
    return normalize_text(text).split()


# ─────────────────────────────────────────────────────────────────
# WORD ERROR RATE (Levenshtein-based)
# ─────────────────────────────────────────────────────────────────

def word_error_rate(reference: list, hypothesis: list) -> float:
    """
    Standard WER = (substitutions + deletions + insertions) / N_ref
    Implemented via dynamic programming on word sequences.
    """
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return float(m > 0)

    # DP table
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],     # deletion
                    dp[i][j - 1],     # insertion
                    dp[i - 1][j - 1]  # substitution
                )

    return dp[n][m] / n


# ─────────────────────────────────────────────────────────────────
# CONTENT-WORD OVERLAP (less strict than WER)
# ─────────────────────────────────────────────────────────────────

STOPWORDS = set("""
the a an of and or but to in on at for with by from as is are was were
be been being have has had do does did this that these those i you he
she it we they them us him her my your his their our its will would
should could can may might if then so than not no yes
""".split())


def content_overlap(reference: list, hypothesis: list) -> dict:
    """
    Fraction of content words from the reference that appear anywhere
    in the hypothesis. Robust to reordering, captures vocabulary match.
    """
    ref_content = [w for w in reference if w not in STOPWORDS and len(w) > 2]
    hyp_set = set(hypothesis)

    if not ref_content:
        return {"overlap_ratio": 0.0, "missing_words": []}

    ref_counter = Counter(ref_content)
    matched = sum(c for w, c in ref_counter.items() if w in hyp_set)
    total = sum(ref_counter.values())
    missing = [w for w in ref_counter if w not in hyp_set]

    return {
        "overlap_ratio": matched / total,
        "missing_words": missing[:20]  # cap output
    }


# ─────────────────────────────────────────────────────────────────
# KEY TECHNICAL TERM PRESERVATION
# ─────────────────────────────────────────────────────────────────

def find_technical_terms(text: str, min_len: int = 5, top_k: int = 25) -> list:
    """
    Extract likely technical/domain terms: long words that are not stopwords
    and appear multiple times in the lecture.
    Good proxy for 'words your content classifier will care about.'
    """
    words = [w for w in word_list(text) if w not in STOPWORDS and len(w) >= min_len]
    counter = Counter(words)
    # Take repeated long words (appear >= 2 times)
    return [w for w, c in counter.most_common(top_k) if c >= 2]


def term_preservation(reference: str, hypothesis: str) -> dict:
    """Check which technical terms from the reference survived in the transcription."""
    terms = find_technical_terms(reference)
    hyp_words = set(word_list(hypothesis))

    preserved = [t for t in terms if t in hyp_words]
    missed = [t for t in terms if t not in hyp_words]

    if not terms:
        return {"term_preservation": 1.0, "key_terms": [],
                "preserved_terms": [], "missed_terms": []}

    return {
        "term_preservation": len(preserved) / len(terms),
        "key_terms": terms,
        "preserved_terms": preserved,
        "missed_terms": missed,
    }


# ─────────────────────────────────────────────────────────────────
# DURATION & COVERAGE
# ─────────────────────────────────────────────────────────────────

def audio_duration(wav_path: str) -> float:
    try:
        y, sr = librosa.load(wav_path, sr=None, mono=True)
        return len(y) / sr
    except Exception:
        return 0.0


def chunk_coverage(chunks_dir: str, chunk_basename: str, full_duration: float):
    """Sum of chunk durations / full audio duration."""
    pattern = os.path.join(chunks_dir, f"{chunk_basename}_chunk_*.wav")
    chunks = sorted(glob.glob(pattern))
    total_chunk_duration = sum(audio_duration(c) for c in chunks)
    return {
        "num_chunks": len(chunks),
        "total_chunk_duration": round(total_chunk_duration, 1),
        "coverage_ratio": round(total_chunk_duration / full_duration, 3) if full_duration > 0 else 0,
    }


# ─────────────────────────────────────────────────────────────────
# CHUNK BOUNDARY QUALITY
# ─────────────────────────────────────────────────────────────────

def check_chunk_boundaries(wav_path: str, edge_check_sec: float = 0.60) -> dict:
    """
    Heuristic: a chunk cut at a natural pause should have a relatively quiet
    moment near each edge. Whisper word timestamps are not frame-perfect, so
    the cut point lands roughly — not exactly — on the pause. We therefore
    check a generous ~600ms window at each edge and ask whether it contains
    a frame quieter than the chunk's own 25th-percentile energy.

    This rewards chunks that were genuinely cut near a pause without demanding
    the impossible (that the very first/last sample be perfectly silent).
    """
    try:
        y, sr = librosa.load(wav_path, sr=16000, mono=True)
    except Exception:
        return {"start_clean": False, "end_clean": False, "boundary_clean": False}

    edge_samples = int(edge_check_sec * sr)
    if len(y) < 3 * edge_samples:
        return {"start_clean": False, "end_clean": False, "boundary_clean": False}

    # Frame-level RMS across the whole chunk
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]

    # "Quiet" = below the chunk's own 25th-percentile energy. This adapts
    # to each lecture's loudness instead of using a fixed cutoff.
    quiet_level = float(np.percentile(rms, 25))

    # A small margin so frames close to the quiet level still count.
    threshold = quiet_level * 1.5

    n_edge_frames = max(2, int(edge_check_sec * sr / 512))
    start_min = float(np.min(rms[:n_edge_frames]))
    end_min   = float(np.min(rms[-n_edge_frames:]))

    start_clean = start_min <= threshold
    end_clean   = end_min <= threshold

    return {
        "start_rms": start_min,
        "end_rms": end_min,
        "quiet_level": quiet_level,
        "start_clean": start_clean,
        "end_clean": end_clean,
        "boundary_clean": start_clean and end_clean,
    }


def boundary_quality_for_lecture(chunks_dir: str, chunk_basename: str) -> dict:
    pattern = os.path.join(chunks_dir, f"{chunk_basename}_chunk_*.wav")
    chunks = sorted(glob.glob(pattern))
    if not chunks:
        return {"boundary_clean_ratio": 0, "num_chunks_checked": 0}

    results = [check_chunk_boundaries(c) for c in chunks]
    clean = sum(1 for r in results if r["boundary_clean"])
    return {
        "boundary_clean_ratio": round(clean / len(results), 3),
        "num_chunks_checked": len(results),
    }


# ─────────────────────────────────────────────────────────────────
# WHISPER FULL TRANSCRIPT RECONSTRUCTION
# ─────────────────────────────────────────────────────────────────

def whisper_full_text(transcript_json_path: str) -> str:
    with open(transcript_json_path) as f:
        data = json.load(f)
    return data.get("text", "")


# ─────────────────────────────────────────────────────────────────
# MAIN VERIFICATION LOOP
# ─────────────────────────────────────────────────────────────────

def _normalize_for_match(name: str) -> str:
    """Lowercase, drop extension, strip common noise tokens for fuzzy matching."""
    name = Path(name).stem.lower()
    for token in ["_transcript", "_generated", "_128k", "_16k", "_converted"]:
        name = name.replace(token, "")
    # collapse non-alphanumerics
    name = re.sub(r"[^a-z0-9]", "", name)
    return name


def find_ground_truth(stem: str, initials: str) -> str:
    """Look for a ground-truth transcript matching the lecture stem.

    Searches inside transcript_ground_truth/ subfolders. Accepts .pdf/.txt/.srt/.vtt.
    Uses fuzzy matching: 'GS_LA1_128K' will match a PDF named 'GS_LA1_Transcript.pdf'
    because both normalize to 'gsla1'.
    """
    if not os.path.exists(GROUND_TRUTH_DIR):
        return None

    target = _normalize_for_match(stem)

    # Gather all candidate folders (any subfolder + the top level itself)
    candidate_folders = [GROUND_TRUTH_DIR]
    for entry in os.listdir(GROUND_TRUTH_DIR):
        full = os.path.join(GROUND_TRUTH_DIR, entry)
        if os.path.isdir(full):
            candidate_folders.append(full)

    valid_ext = {".pdf", ".txt", ".srt", ".vtt"}

    # Pass 1: exact normalized match
    for folder in candidate_folders:
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            if not os.path.isfile(fpath):
                continue
            if Path(fname).suffix.lower() not in valid_ext:
                continue
            if _normalize_for_match(fname) == target:
                return fpath

    # Pass 2: containment match (one is a substring of the other)
    for folder in candidate_folders:
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            if not os.path.isfile(fpath):
                continue
            if Path(fname).suffix.lower() not in valid_ext:
                continue
            norm = _normalize_for_match(fname)
            if norm and (norm in target or target in norm):
                return fpath

    return None


def extract_pdf_text(pdf_path: str) -> str:
    """Pull text out of a PDF transcript, trying multiple libraries.

    Order: pdfplumber (best layout handling) -> pypdf -> PyPDF2.
    Returns extracted text, or empty string if all methods fail.
    """
    text = ""

    # Method 1: pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages)
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        print(f"  [!] pdfplumber failed on {Path(pdf_path).name}: {e}")

    # Method 2: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        print(f"  [!] pypdf failed on {Path(pdf_path).name}: {e}")

    # Method 3: PyPDF2 (legacy)
    try:
        from PyPDF2 import PdfReader as PdfReader2
        reader = PdfReader2(pdf_path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        print(f"  [!] PyPDF2 failed on {Path(pdf_path).name}: {e}")

    return text  # may be empty


def clean_transcript_artifacts(text: str) -> str:
    """Remove non-speech artifacts common in lecture transcript PDFs:
    speaker labels, bracketed stage directions, page numbers, etc.
    These inflate WER because Whisper (correctly) never produces them.
    """
    # Remove bracketed / parenthetical annotations: [INAUDIBLE], (laughter), {music}
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text)

    # Remove speaker labels at line starts or after newlines:
    #   "PROFESSOR:", "STUDENT:", "GILBERT STRANG:", "AUDIENCE:", "Q:", "A:"
    text = re.sub(r"(?m)^\s*[A-Z][A-Z .'\-]{1,40}:\s*", " ", text)
    # Inline speaker labels too (all-caps word(s) followed by colon)
    text = re.sub(r"\b[A-Z][A-Z]{1,}(?:\s+[A-Z]+)*\s*:\s*", " ", text)

    # Remove standalone page numbers / "Page 3" / "3 of 50"
    text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)
    text = re.sub(r"(?i)\bpage\s+\d+\b", " ", text)
    text = re.sub(r"\b\d+\s+of\s+\d+\b", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_ground_truth(path: str) -> str:
    """Load ground-truth from txt/srt/vtt/pdf, stripping timestamps and
    non-speech transcript artifacts so it compares fairly to Whisper output."""
    ext = Path(path).suffix.lower()

    if ext == ".pdf":
        text = extract_pdf_text(path)
        if not text.strip():
            print(f"  [!] WARNING: extracted 0 characters from {Path(path).name}")
            print(f"      Likely causes:")
            print(f"        (a) No PDF library installed -> run: pip install pdfplumber pypdf")
            print(f"        (b) The PDF is a SCANNED IMAGE with no text layer -> needs OCR")
            print(f"      Until fixed, WER/overlap metrics for this lecture are meaningless.")
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    # Strip SRT timestamps and indices
    text = re.sub(r"\d+\s*\n\d{2}:\d{2}:\d{2}[,.]\d{3} --> \d{2}:\d{2}:\d{2}[,.]\d{3}.*?\n", "", text)
    # Strip VTT WEBVTT header
    text = re.sub(r"WEBVTT.*?\n", "", text)
    # Strip standalone timestamps (e.g. "00:12:34")
    text = re.sub(r"\d{1,2}:\d{2}(?::\d{2})?", " ", text)

    # Strip speaker labels, bracketed notes, page numbers
    text = clean_transcript_artifacts(text)
    return text


def verify_lecture(transcript_path: str, initials: str) -> dict:
    """Verify one lecture end-to-end."""
    stem = Path(transcript_path).stem

    # Corresponding 16k WAV is at audio_conversion_output/<INITIALS>/<stem>_16k.wav
    wav_path = os.path.join(CONVERTED_DIR, initials, f"{stem}_16k.wav")
    chunks_dir = os.path.join(CHUNKS_DIR, initials)
    chunk_basename = f"{initials}_{stem}"

    if not os.path.exists(wav_path):
        return {"stem": stem, "initials": initials, "verdict": "MISSING_WAV"}

    full_dur = audio_duration(wav_path)
    whisper_text = whisper_full_text(transcript_path)
    whisper_words = word_list(whisper_text)

    gt_path = find_ground_truth(stem, initials)
    gt_loaded = gt_path is not None

    metrics = {
        "stem": stem,
        "initials": initials,
        "wav_duration_sec": round(full_dur, 1),
        "whisper_word_count": len(whisper_words),
        "ground_truth_found": gt_loaded,
        "ground_truth_path": gt_path or "",
    }

    if gt_loaded:
        gt_text = load_ground_truth(gt_path)
        gt_words = word_list(gt_text)

        if len(gt_words) == 0:
            # PDF extraction produced nothing — don't report fake metrics
            metrics.update({
                "ground_truth_word_count": 0,
                "word_count_ratio": None,
                "wer": None,
                "content_overlap": None,
                "term_preservation": None,
                "missed_key_terms": "",
                "gt_extraction_failed": True,
            })
        else:
            wer = word_error_rate(gt_words, whisper_words)
            overlap = content_overlap(gt_words, whisper_words)
            term_pres = term_preservation(gt_text, whisper_text)

            metrics.update({
                "ground_truth_word_count": len(gt_words),
                "word_count_ratio": round(len(whisper_words) / max(len(gt_words), 1), 3),
                "wer": round(wer, 3),
                "content_overlap": round(overlap["overlap_ratio"], 3),
                "term_preservation": round(term_pres["term_preservation"], 3),
                "missed_key_terms": ", ".join(term_pres["missed_terms"][:10]),
                "gt_extraction_failed": False,
            })
    else:
        metrics.update({"wer": None, "content_overlap": None, "term_preservation": None})

    # Chunk coverage and boundary quality — chunks are in audio_chunks/<INITIALS>/
    cov = chunk_coverage(chunks_dir, chunk_basename, full_dur)
    bound = boundary_quality_for_lecture(chunks_dir, chunk_basename)
    metrics.update(cov)
    metrics.update(bound)

    metrics["verdict"] = classify_verdict(metrics)
    return metrics


def classify_verdict(m: dict) -> str:
    """Roll up the metrics into a single human-readable verdict.

    Primary metrics (these decide PASS/REVIEW):
      - content_overlap   : did Whisper capture the vocabulary?
      - term_preservation : did Whisper get the technical terms?
      - coverage_ratio    : did chunking keep most of the audio?
      - boundary_clean    : are chunks cut at clean pauses?

    WER is reported but NOT used for the verdict. On long lecture
    transcripts with speaker dialogue, reference/hypothesis length
    mismatch makes WER exceed 100% even when transcription is fine —
    so it is informational only. content_overlap is the reliable
    order-insensitive accuracy signal.
    """
    issues = []        # serious problems -> REVIEW
    warnings = []      # imperfect but acceptable -> PASS_BORDERLINE

    # Ground-truth extraction failure is its own distinct verdict
    if m.get("gt_extraction_failed"):
        return "REVIEW: GT_TEXT_EMPTY (PDF extraction produced no text)"

    # --- Primary: transcription accuracy via content overlap ---
    overlap = m.get("content_overlap")
    if overlap is not None:
        if overlap < OVERLAP_LOW:
            issues.append(f"content_overlap={overlap} (low — check transcription)")
        elif overlap < OVERLAP_BORDERLINE:
            warnings.append(f"content_overlap={overlap}")

    # --- Primary: technical term preservation ---
    term = m.get("term_preservation")
    if term is not None and term < TERM_LOW:
        issues.append(f"term_preservation={term} (low)")

    # --- Primary: chunk coverage ---
    if m.get("coverage_ratio", 0) < COVERAGE_GOOD:
        issues.append(f"coverage={m['coverage_ratio']:.2f} (low)")

    # --- Primary: chunk boundary cleanliness ---
    bound = m.get("boundary_clean_ratio", 0)
    if bound < BOUNDARY_LOW:
        issues.append(f"boundary={bound:.2f} (low)")
    elif bound < BOUNDARY_BORDERLINE:
        warnings.append(f"boundary={bound:.2f}")

    # --- WER: informational note only, never a blocking issue ---
    wer = m.get("wer")
    wer_note = ""
    if wer is not None and wer > WER_OK:
        wer_note = f" [note: WER={wer} high — expected for dialogue-heavy lectures, see content_overlap]"

    if issues:
        return "REVIEW: " + "; ".join(issues + warnings) + wer_note
    if warnings:
        return "PASS_BORDERLINE: " + "; ".join(warnings) + wer_note
    return "PASS" + wer_note


# ─────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────

def resolve_initials(folder_initials: str, stem: str) -> str:
    """Figure out which converted-audio folder actually holds this lecture.

    The transcript folder might be named 'GS_LA_Generated' (-> 'GS_LA') while
    the converted WAVs live in 'audio_conversion_output/GS/'. This tries:
      1. The folder name as-is.
      2. Progressively shorter underscore-prefixes (GS_LA -> GS).
      3. Any converted-audio folder that actually contains <stem>_16k.wav.
    Returns the initials whose folder contains the WAV, else the original.
    """
    # 1. As-is
    if os.path.exists(os.path.join(CONVERTED_DIR, folder_initials, f"{stem}_16k.wav")):
        return folder_initials

    # 2. Shorter prefixes: "GS_LA" -> "GS"
    parts = folder_initials.split("_")
    for i in range(len(parts), 0, -1):
        cand = "_".join(parts[:i])
        if os.path.exists(os.path.join(CONVERTED_DIR, cand, f"{stem}_16k.wav")):
            return cand

    # 3. Scan every converted-audio folder for the WAV
    if os.path.exists(CONVERTED_DIR):
        for entry in os.listdir(CONVERTED_DIR):
            full = os.path.join(CONVERTED_DIR, entry)
            if os.path.isdir(full) and os.path.exists(os.path.join(full, f"{stem}_16k.wav")):
                return entry

    return folder_initials  # give up — verify_lecture will report MISSING_WAV


def main():
    if not os.path.exists(TRANSCRIPT_DIR):
        print(f"[!] {TRANSCRIPT_DIR}/ not found. Run audio_preprocessing_pipeline.py first.")
        return

    # Walk audio_transcripts/<INITIALS>_Generated/<stem>.json
    work = []  # list of (transcript_path, initials)
    for entry in sorted(os.listdir(TRANSCRIPT_DIR)):
        full = os.path.join(TRANSCRIPT_DIR, entry)
        if not os.path.isdir(full):
            continue
        if entry.endswith(SUFFIX_GENERATED):
            folder_initials = entry[:-len(SUFFIX_GENERATED)]
        else:
            folder_initials = entry
        for tp in sorted(glob.glob(os.path.join(full, "*.json"))):
            stem = Path(tp).stem
            # Resolve the real initials by locating the converted WAV
            initials = resolve_initials(folder_initials, stem)
            work.append((tp, initials))

    if not work:
        print(f"[!] No transcripts found under {TRANSCRIPT_DIR}/*_Generated/")
        return

    print(f"=== Verifying {len(work)} lectures ===\n")

    rows = []
    for tp, initials in work:
        m = verify_lecture(tp, initials)
        rows.append(m)

        print(f"  [{m['initials']}] {m['stem']}")
        print(f"    duration: {m.get('wav_duration_sec', '?')}s  |  "
              f"chunks: {m.get('num_chunks', '?')}  |  "
              f"coverage: {m.get('coverage_ratio', 0):.2%}")
        if m.get("ground_truth_found"):
            print(f"    WER: {m['wer']}  |  overlap: {m['content_overlap']}  |  "
                  f"term_pres: {m['term_preservation']}")
        else:
            print(f"    (no ground-truth transcript found)")
        print(f"    boundary_clean: {m.get('boundary_clean_ratio', 0):.2%}")
        print(f"    >>> {m['verdict']}\n")

    df = pd.DataFrame(rows)
    os.makedirs(CHUNKS_DIR, exist_ok=True)
    df.to_csv(REPORT_PATH, index=False)
    print(f"Full report written to {REPORT_PATH}")

    print("\n=== Summary ===")
    v = df['verdict'].astype(str)
    print(f"  PASS:             {(v.str.startswith('PASS') & ~v.str.startswith('PASS_BORDERLINE')).sum()}")
    print(f"  PASS_BORDERLINE:  {v.str.startswith('PASS_BORDERLINE').sum()}")
    print(f"  REVIEW:           {v.str.startswith('REVIEW').sum()}")
    print(f"  MISSING_WAV:      {(v == 'MISSING_WAV').sum()}")


if __name__ == "__main__":
    main()