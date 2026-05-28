"""
Sort Unsorted Audios — StayTuned Audio Pipeline
================================================

Takes audio files dropped into an "unsorted_audios" folder, figures out
who each file belongs to from its filename prefix, and moves it into the
correct person folder under audio/ — creating the person's folder if it
doesn't exist yet.

NAMING CONVENTION
  Files must start with the person's name, followed by an underscore:
    Shubhan_lec_focused_1.wav      -> audio/Shubhan/
    Shlok_lec_talking_2.m4a        -> audio/Shlok/
    Aarabhi_lec_focused_1.mp3      -> audio/Aarabhi/  (folder auto-created)
    Mitali_recording_distract.mp4  -> audio/Mitali/

  Files without an underscore in the name, or with a name that looks
  wrong, are listed at the end and left in place so you can fix them.

BEHAVIOR
  - Default: MOVES files (so unsorted_audios/ empties out as it processes).
  - --copy: copies instead of moving (safer for first-time users).
  - Never overwrites existing destination files — collisions are
    reported and skipped.
  - Creates new person folders as needed.

USAGE
  python sort_unsorted.py                  # use defaults
  python sort_unsorted.py --copy           # copy instead of move
  python sort_unsorted.py --dry-run        # show what WOULD happen
  python sort_unsorted.py --unsorted D:/some/folder
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────
# CONFIG  — must match the rest of the pipeline
# ─────────────────────────────────────────────────────────────────

PROJECT_DIR    = "D:/ECE228/Project"
UNSORTED_DIR   = f"{PROJECT_DIR}/unsorted_audios"
AUDIO_DIR      = f"{PROJECT_DIR}/audio"

# Anything ffmpeg can read — same list as the rest of the pipeline.
AUDIO_VIDEO_EXTS = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".wma",
    ".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v",
}

# Label keywords feature_extractor.py uses — for the sanity-check at the end
LABEL_KEYWORDS = {
    "focused", "brief",                                # attentive
    "talking", "environment", "passive", "distract",   # distracted
}


# ─────────────────────────────────────────────────────────────────
# NAME PARSING
# ─────────────────────────────────────────────────────────────────

def parse_person(filename: str):
    """Extract the person name from a filename like 'Shubhan_lec_focused_1.wav'.

    Returns the person name, or None if the filename has no underscore-
    delimited prefix (in which case we can't sort it).
    """
    stem = Path(filename).stem
    if "_" not in stem:
        return None
    person = stem.split("_", 1)[0]
    # Require at least 2 characters and no whitespace, so we don't take
    # nonsense one-letter prefixes or weird artifacts.
    if len(person) < 2 or not person.isalnum():
        return None
    return person


def has_label_keyword(filename: str) -> bool:
    """Check if the filename contains one of the recognized label keywords.
    Used only for a non-blocking warning."""
    low = filename.lower()
    return any(kw in low for kw in LABEL_KEYWORDS)


# ─────────────────────────────────────────────────────────────────
# SORTING
# ─────────────────────────────────────────────────────────────────

def collect_files(unsorted_dir: Path):
    """Walk the unsorted folder and return all media files found."""
    if not unsorted_dir.exists():
        return []
    files = []
    for entry in sorted(unsorted_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in AUDIO_VIDEO_EXTS:
            files.append(entry)
    return files


def sort_one(src: Path, audio_dir: Path, mode: str, dry_run: bool):
    """
    Sort a single file. mode is "move" or "copy".

    Returns one of:
       "sorted"             — placed in destination folder successfully
       "skipped_collision"  — destination file already exists
       "no_person"          — filename has no parseable person prefix
       "no_label"           — filename has no recognized label keyword
       "error"              — IO failure
    """
    person = parse_person(src.name)
    if person is None:
        return "no_person", None, None

    # A file without a label keyword is useless to the pipeline — it would
    # be skipped at feature extraction. Treat it as unparseable so the
    # user fixes the name BEFORE it gets moved out of unsorted_audios/.
    if not has_label_keyword(src.name):
        return "no_label", None, None

    dst_folder = audio_dir / person
    dst_path = dst_folder / src.name

    if dst_path.exists():
        return "skipped_collision", person, dst_path

    # Dry run: just report what we WOULD do, without touching disk
    if dry_run:
        return "sorted", person, dst_path

    try:
        dst_folder.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(str(src), str(dst_path))
        else:
            shutil.move(str(src), str(dst_path))
    except OSError as e:
        print(f"  [ERROR] {src.name}: {e}")
        return "error", person, dst_path

    return "sorted", person, dst_path


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Sort files in unsorted_audios/ into per-person "
                    "folders under audio/.")
    ap.add_argument("--unsorted", default=UNSORTED_DIR,
                    help="Folder of unsorted audio files.")
    ap.add_argument("--audio", default=AUDIO_DIR,
                    help="Destination root (the audio/ folder).")
    ap.add_argument("--copy", action="store_true",
                    help="Copy instead of moving (originals stay in place).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show what would happen without actually moving anything.")
    args = ap.parse_args()

    unsorted_dir = Path(args.unsorted)
    audio_dir = Path(args.audio)
    mode = "copy" if args.copy else "move"

    print("=" * 64)
    print("Sort Unsorted Audios")
    print("=" * 64)
    print(f"From: {unsorted_dir}")
    print(f"To:   {audio_dir}/<Person>/")
    print(f"Mode: {mode}{' (DRY RUN)' if args.dry_run else ''}")

    if not unsorted_dir.exists():
        print(f"\n[!] Unsorted folder doesn't exist: {unsorted_dir}")
        print(f"    Create it and drop your audio files there:")
        print(f"      mkdir \"{unsorted_dir}\"")
        return

    files = collect_files(unsorted_dir)
    if not files:
        print(f"\nNo audio/video files found in {unsorted_dir}.")
        print(f"Supported extensions: {', '.join(sorted(AUDIO_VIDEO_EXTS))}")
        return

    print(f"\nFound {len(files)} file(s) to sort:\n")
    for f in files:
        print(f"  - {f.name}")
    print()

    # --- Process ---
    by_person = defaultdict(list)            # person -> list of destinations
    unparseable = []                         # no person prefix
    no_label = []                            # no label keyword in name
    collisions = []
    errors = []
    new_folders_created = set()

    for src in files:
        # Check whether the person folder will need to be created
        person = parse_person(src.name)
        if person is not None and has_label_keyword(src.name):
            person_folder = audio_dir / person
            if not person_folder.exists() and person not in new_folders_created:
                new_folders_created.add(person)

        result, person, dst = sort_one(src, audio_dir, mode, args.dry_run)

        if result == "no_person":
            unparseable.append(src)
        elif result == "no_label":
            no_label.append(src)
        elif result == "skipped_collision":
            collisions.append((src, dst))
        elif result == "error":
            errors.append(src)
        else:
            by_person[person].append(src.name)

    # --- Report ---
    print("=" * 64)
    print("RESULTS")
    print("=" * 64)

    total_sorted = sum(len(v) for v in by_person.values())
    print(f"  Sorted into person folders:  {total_sorted}")
    print(f"  Could not parse person:      {len(unparseable)}")
    print(f"  Missing label keyword:       {len(no_label)}")
    print(f"  Collisions (already exist):  {len(collisions)}")
    print(f"  Errors:                      {len(errors)}")
    print(f"  New folders created:         {len(new_folders_created)}")

    if by_person:
        print()
        verb = "Would sort" if args.dry_run else ("Copied" if mode == "copy" else "Moved")
        for person in sorted(by_person):
            marker = " (NEW FOLDER)" if person in new_folders_created else ""
            print(f"  {verb} {len(by_person[person])} file(s) -> "
                  f"{audio_dir}/{person}/{marker}")
            for fname in by_person[person]:
                print(f"    - {fname}")

    if unparseable:
        print(f"\n[!] {len(unparseable)} file(s) had no parseable person name.")
        print(f"    Filenames must start with the person's name followed by "
              f"an underscore,")
        print(f"    e.g. 'Shubhan_lec_focused_1.wav'.")
        print(f"    These were LEFT IN {unsorted_dir} — rename them and re-run:")
        for src in unparseable:
            print(f"      {src.name}")

    if no_label:
        print(f"\n[!] {len(no_label)} file(s) had no recognized label keyword.")
        print(f"    Filenames must contain one of: "
              f"{', '.join(sorted(LABEL_KEYWORDS))}")
        print(f"    (otherwise feature_extractor.py can't label the chunks).")
        print(f"    These were LEFT IN {unsorted_dir} — rename them and re-run:")
        for src in no_label:
            print(f"      {src.name}")

    if collisions:
        print(f"\n[!] {len(collisions)} file(s) skipped — destination already exists:")
        for src, dst in collisions:
            print(f"      {src.name}  (would clobber {dst})")
        print(f"    Rename the source file in {unsorted_dir} (e.g. add '_2') "
              f"and re-run.")

    print()
    print("=" * 64)
    if args.dry_run:
        print("Dry run complete. Re-run without --dry-run to actually move files.")
    elif total_sorted > 0 and not unparseable and not no_label and not collisions and not errors:
        print("All files sorted successfully. Next step: run the pipeline.")
        print("  python run.py train")
    print("=" * 64)


if __name__ == "__main__":
    main()