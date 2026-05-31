"""
Test Setup Helper — StayTuned Audio Pipeline
=============================================

A convenience tool for testing the pipeline with your own voice BEFORE
the real multi-person recordings. It does two things:

  MODE 1 (setup)    : creates the correct folder structure for you to
                      drop your test recordings into.

  MODE 2 (check)    : scans your recordings and tells you whether the
                      folder layout and file names are correct, so the
                      pipeline will accept them. Catches mistakes before
                      you waste time running the full pipeline.

USAGE
  python test_setup_helper.py setup     # create the folders
  python test_setup_helper.py check     # validate your recordings

After 'setup', put your recordings in the created folders, then run 'check'.
When 'check' says everything is OK, run the real pipeline:
  python audioconverter.py
  python feature_extractor.py
  python train_model.py
"""

import os
import sys
import glob
import wave
import contextlib
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
# CONFIG  — must match audioconverter.py / feature_extractor.py
# ─────────────────────────────────────────────────────────────────

# RAW audio goes here. audioconverter.py reads from this folder.
RAW_DIR = "D:/ECE228/Project/audio"

# Team members. Add more names here whenever new people join —
# setup will only create folders that don't already exist, so
# existing folders and their recordings are never touched.
TEST_PEOPLE = ["Shlok", "FakeShlok"]

# The label keywords feature_extractor.py looks for in filenames.
ATTENTIVE_KEYWORDS  = ["focused", "brief"]
DISTRACTED_KEYWORDS = ["talking", "environment", "passive", "distract"]
ALL_KEYWORDS = ATTENTIVE_KEYWORDS + DISTRACTED_KEYWORDS

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".webm", ".flac", ".aac", ".ogg"}

# Recommended minimum clip length for testing (so chunks survive the filter)
MIN_RECOMMENDED_SEC = 60


# ─────────────────────────────────────────────────────────────────
# MODE 1 — SETUP
# ─────────────────────────────────────────────────────────────────

def do_setup():
    print("=" * 64)
    print("SETUP — creating folder structure for team members")
    print("=" * 64)

    os.makedirs(RAW_DIR, exist_ok=True)

    created = []
    existed = []
    for person in TEST_PEOPLE:
        pdir = os.path.join(RAW_DIR, person)
        if os.path.exists(pdir):
            existed.append(person)
            # Count any recordings already inside so nothing looks lost
            n = len([f for f in os.listdir(pdir)
                     if Path(f).suffix.lower() in AUDIO_EXTS])
            print(f"  exists (kept): {pdir}   [{n} audio file(s) inside — untouched]")
        else:
            os.makedirs(pdir)
            created.append(person)
            print(f"  created:       {pdir}")

    print()
    print(f"  {len(created)} new folder(s) created, "
          f"{len(existed)} existing folder(s) left untouched.")
    if created:
        print(f"  New: {', '.join(created)}")
    if existed:
        print(f"  Already existed: {', '.join(existed)}")

    print("\n" + "=" * 64)
    print("NEXT STEPS")
    print("=" * 64)
    print(f"""
1. Each team member records their clips (each at least {MIN_RECOMMENDED_SEC}s long):
     - 'focused' clips : sit quietly, occasionally say "hmm", "ok"
     - 'talking' clips : talk / read aloud continuously
   (For the full dataset later, use all 5 categories from the protocol.)

2. Name files with a label keyword and the person's name, e.g.:
     Shlok_lec_focused_1.wav
     Shlok_lec_talking_1.wav
     Shubhan_lec_focused_1.wav

   Attentive keywords : {', '.join(ATTENTIVE_KEYWORDS)}
   Distracted keywords: {', '.join(DISTRACTED_KEYWORDS)}

3. Put each person's files into THEIR folder under:
     {RAW_DIR}

4. Validate before running the pipeline:
     python test_setup_helper.py check

TO ADD MORE PEOPLE LATER:
   Add their name to the TEST_PEOPLE list at the top of this file,
   then run 'setup' again. Only the new folders are created — every
   existing folder and all recordings in it are left completely untouched.
""")


# ─────────────────────────────────────────────────────────────────
# MODE 2 — CHECK
# ─────────────────────────────────────────────────────────────────

def wav_duration(path):
    """Return duration in seconds for a .wav file, or None if not readable."""
    try:
        with contextlib.closing(wave.open(path, "r")) as w:
            frames = w.getnframes()
            rate = w.getframerate()
            return frames / float(rate) if rate else None
    except Exception:
        return None  # non-wav or unreadable — duration check skipped


def label_for(filename):
    low = filename.lower()
    for kw in ATTENTIVE_KEYWORDS:
        if kw in low:
            return "attentive", kw
    for kw in DISTRACTED_KEYWORDS:
        if kw in low:
            return "distracted", kw
    return None, None


def do_check():
    print("=" * 64)
    print("CHECK — validating your test recordings")
    print("=" * 64)

    problems = []
    warnings = []

    # 1. Does RAW_DIR exist?
    if not os.path.exists(RAW_DIR):
        print(f"[X] RAW_DIR does not exist: {RAW_DIR}")
        print(f"    Run:  python test_setup_helper.py setup")
        return

    # 2. Find person subfolders
    person_dirs = [d for d in sorted(os.listdir(RAW_DIR))
                   if os.path.isdir(os.path.join(RAW_DIR, d))]

    if len(person_dirs) < 2:
        problems.append(
            f"Found {len(person_dirs)} person folder(s). Need at least 2 "
            f"(the train/test split requires 2+ groups).")

    print(f"\nPerson folders found: {person_dirs}")

    # 3. Inspect each person's files
    total_files = 0
    per_person_labels = {}

    for person in person_dirs:
        pdir = os.path.join(RAW_DIR, person)
        audio_files = [f for f in sorted(os.listdir(pdir))
                       if Path(f).suffix.lower() in AUDIO_EXTS]

        print(f"\n  {person}/  ({len(audio_files)} audio file(s))")

        label_counts = {"attentive": 0, "distracted": 0}

        if not audio_files:
            problems.append(f"{person}/ has no audio files in it.")
            per_person_labels[person] = label_counts
            continue

        for fname in audio_files:
            total_files += 1
            fpath = os.path.join(pdir, fname)
            label, kw = label_for(fname)

            # Duration check (wav only)
            dur = wav_duration(fpath) if fname.lower().endswith(".wav") else None
            dur_str = f"{dur:.0f}s" if dur is not None else "?"

            if label is None:
                problems.append(
                    f"{person}/{fname} — no label keyword in filename. "
                    f"Add one of: {', '.join(ALL_KEYWORDS)}")
                print(f"    [X] {fname}  ({dur_str})  -> NO LABEL KEYWORD")
            else:
                label_counts[label] += 1
                print(f"    [OK] {fname}  ({dur_str})  -> {label} (matched '{kw}')")

            if dur is not None and dur < MIN_RECOMMENDED_SEC:
                warnings.append(
                    f"{person}/{fname} is only {dur:.0f}s — recommended "
                    f">={MIN_RECOMMENDED_SEC}s so chunks survive the quality filter.")

        per_person_labels[person] = label_counts

        # Per-person label balance check
        if label_counts["attentive"] == 0:
            problems.append(f"{person}/ has no 'attentive' (focused/brief) files.")
        if label_counts["distracted"] == 0:
            problems.append(f"{person}/ has no 'distracted' (talking/etc) files.")

    # 4. Overall label presence
    total_att = sum(v["attentive"] for v in per_person_labels.values())
    total_dis = sum(v["distracted"] for v in per_person_labels.values())

    print("\n" + "-" * 64)
    print("Label summary:")
    for person, counts in per_person_labels.items():
        print(f"  {person:12} attentive={counts['attentive']}  "
              f"distracted={counts['distracted']}")
    print(f"  {'TOTAL':12} attentive={total_att}  distracted={total_dis}")

    if total_att == 0 or total_dis == 0:
        problems.append("Need BOTH labels present overall — the model "
                        "cannot learn with only one class.")

    # 5. Verdict
    print("\n" + "=" * 64)
    if problems:
        print(f"RESULT: NOT READY — {len(problems)} problem(s) to fix:")
        for i, p in enumerate(problems, 1):
            print(f"  {i}. {p}")
    else:
        print("RESULT: READY — folder structure and file names look correct.")

    if warnings:
        print(f"\n{len(warnings)} warning(s) (not blocking, but worth noting):")
        for i, w in enumerate(warnings, 1):
            print(f"  {i}. {w}")

    if not problems:
        print("\nYou can now run the pipeline:")
        print("  python audioconverter.py")
        print("  python feature_extractor.py")
        print("  python train_model.py")
    print("=" * 64)


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────

def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else ""

    if mode == "setup":
        do_setup()
    elif mode == "check":
        do_check()
    else:
        print("Test Setup Helper — StayTuned Audio Pipeline")
        print("")
        print("Usage:")
        print("  python test_setup_helper.py setup    # create test folders")
        print("  python test_setup_helper.py check    # validate recordings")
        print("")
        print("Typical flow:")
        print("  1. python test_setup_helper.py setup")
        print("  2. record clips, put them in the created folders")
        print("  3. python test_setup_helper.py check")
        print("  4. when check says READY, run the pipeline scripts")


if __name__ == "__main__":
    main()