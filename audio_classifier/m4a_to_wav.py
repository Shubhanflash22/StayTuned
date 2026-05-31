"""
Batch Audio Format Converter — m4a / mp3 → wav
===============================================

Walks the raw audio folder (and all person subfolders) and converts every
.m4a and .mp3 file it finds to .wav. The originals are left untouched.

The main pipeline (audioconverter.py) already converts m4a and mp3 in
Stage 1, so this script is OPTIONAL — it is for pre-converting files
when you want them as .wav before running the main pipeline (e.g. to
listen to them, edit them, or share them in a portable format).

By default this script is non-destructive:
  - originals are kept
  - any .wav that already exists is skipped (so you can re-run safely)

USAGE
  python m4a_to_wav.py                         # scans the default folder
  python m4a_to_wav.py D:/some/other/folder    # scans a specific folder
  python m4a_to_wav.py --delete-originals      # also delete the .m4a/.mp3
                                               # after a successful conversion
"""

from pydub import AudioSegment
from pathlib import Path
import os
import sys


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

# The folder to scan. By default this is the raw input folder of the
# main pipeline — i.e. where teammates drop their recordings.
# (NOT audio_conversion_output/ — that folder already contains WAVs.)
DEFAULT_INPUT_DIR = r"D:\ECE228\Project\audio"

# File extensions we will convert. Case-insensitive.
SOURCE_EXTENSIONS = {".m4a", ".mp3"}

# Folders we should NEVER touch even if they appear under the input dir.
SKIP_DIRS = {
    "audio_conversion_output",   # already WAVs
    "audio_chunks",              # processed output
    "audio_transcripts",         # transcripts, not audio
    "_readable",
    "_metadata",
    "_transcripts",
}


# ─────────────────────────────────────────────────────────────────
# CONVERSION
# ─────────────────────────────────────────────────────────────────

def convert_one(src_path: Path, delete_original: bool = False) -> str:
    """
    Convert one .m4a or .mp3 to .wav next to the original.
    Returns one of: "converted" / "skipped_exists" / "skipped_unsupported" / "error".
    """
    ext = src_path.suffix.lower()
    if ext not in SOURCE_EXTENSIONS:
        return "skipped_unsupported"

    dst_path = src_path.with_suffix(".wav")

    if dst_path.exists():
        return "skipped_exists"

    # pydub uses the extension as a format hint; m4a sometimes needs "m4a"
    # explicitly, mp3 is auto-detected.
    fmt = "m4a" if ext == ".m4a" else "mp3"

    try:
        audio = AudioSegment.from_file(str(src_path), format=fmt)
        audio.export(str(dst_path), format="wav")
    except Exception as e:
        print(f"  [ERROR] {src_path.name}: {e}")
        return "error"

    if delete_original:
        try:
            src_path.unlink()
        except OSError as e:
            print(f"  [WARN] converted but could not delete original "
                  f"{src_path.name}: {e}")

    return "converted"


# ─────────────────────────────────────────────────────────────────
# WALK + REPORT
# ─────────────────────────────────────────────────────────────────

def scan_and_report(input_dir: Path) -> dict:
    """Walk the tree and find every convertible file, grouped by folder."""
    by_folder: dict[Path, list[Path]] = {}

    for root, dirs, files in os.walk(input_dir):
        # Prune skip folders in-place so os.walk does not descend into them
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        root_path = Path(root)
        matches = [root_path / f for f in files
                   if Path(f).suffix.lower() in SOURCE_EXTENSIONS]
        if matches:
            by_folder[root_path] = sorted(matches)

    return by_folder


def main():
    # --- parse args ---
    args = sys.argv[1:]
    delete_originals = False
    if "--delete-originals" in args:
        delete_originals = True
        args.remove("--delete-originals")

    input_dir = Path(args[0] if args else DEFAULT_INPUT_DIR)

    print("=" * 60)
    print("Batch m4a / mp3 -> wav Converter")
    print("=" * 60)
    print(f"Scanning: {input_dir}")
    print(f"Delete originals after convert: {delete_originals}")

    if not input_dir.exists():
        print(f"\n[!] Folder not found: {input_dir}")
        return

    # --- scan ---
    by_folder = scan_and_report(input_dir)

    total_found = sum(len(v) for v in by_folder.values())
    if total_found == 0:
        print(f"\nNo .m4a or .mp3 files found anywhere under {input_dir}.")
        print("Nothing to do.")
        return

    print(f"\nFound {total_found} convertible file(s) across "
          f"{len(by_folder)} folder(s):\n")
    for folder, files in by_folder.items():
        rel = folder.relative_to(input_dir) if folder != input_dir else Path(".")
        print(f"  {rel}/   ({len(files)} file(s))")
        for f in files:
            print(f"    - {f.name}")
    print()

    # --- convert ---
    counts = {"converted": 0, "skipped_exists": 0,
              "skipped_unsupported": 0, "error": 0}

    for folder, files in by_folder.items():
        rel = folder.relative_to(input_dir) if folder != input_dir else Path(".")
        print(f"--- {rel}/ ---")
        for src in files:
            result = convert_one(src, delete_original=delete_originals)
            counts[result] += 1
            mark = {
                "converted":          "[OK]",
                "skipped_exists":     "[skip]",
                "skipped_unsupported": "[skip]",
                "error":              "[FAIL]",
            }[result]
            note = ""
            if result == "skipped_exists":
                note = " (.wav already exists)"
            elif result == "converted" and delete_originals:
                note = " (original deleted)"
            print(f"  {mark} {src.name}{note}")
        print()

    # --- summary ---
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Converted:        {counts['converted']}")
    print(f"  Skipped (exists): {counts['skipped_exists']}")
    print(f"  Errors:           {counts['error']}")
    print()
    if counts["converted"] > 0:
        print("Next step: run the pipeline as usual:")
        print("  python audioconverter.py")
    if counts["error"] > 0:
        print(f"\n{counts['error']} file(s) failed to convert. Check that "
              f"ffmpeg is installed and on your PATH.")
    print("=" * 60)


if __name__ == "__main__":
    main()