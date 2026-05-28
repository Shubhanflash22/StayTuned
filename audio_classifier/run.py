"""
StayTuned Pipeline Orchestrator — Interactive
==============================================

Single entry point for the audio pipeline. Two ways to use it:

  1. INTERACTIVE (just run it, no args):
        python run.py
     → shows a menu, you pick what to do.

  2. COMMAND-LINE (pass args, no prompts):
        python run.py train
        python run.py predict D:/path/to/audio
        python run.py test D:/path/to/labeled_chunks
        python run.py full
        python run.py validate

Each menu option calls the underlying pipeline scripts (audioconverter.py,
feature_extractor.py, etc.). Those scripts still work standalone.

NOTE: Raw audio can be in any format (mp3, m4a, mp4, webm, flac, etc.) —
audioconverter.py Stage 1 uses ffmpeg internally and handles all formats.
No pre-conversion step is needed.

USAGE
  python run.py                          # interactive menu
  python run.py train                    # full training pipeline
  python run.py full                     # train + smooth + report
  python run.py predict <path>           # predict on unlabeled audio
  python run.py test <path>              # evaluate on labeled chunks
  python run.py validate                 # RAVDESS sanity check
  Add --force to re-run completed steps.
"""

import os
import sys
import time
import argparse
import subprocess
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
# CONFIG  — must match the other scripts
# ─────────────────────────────────────────────────────────────────

PROJECT_DIR    = "D:/ECE228/Project"
RAW_DIR        = f"{PROJECT_DIR}/audio"
CHUNKS_DIR     = f"{PROJECT_DIR}/audio_chunks"
FEATURES_CSV   = f"{PROJECT_DIR}/features.csv"
MODEL_PATH     = f"{PROJECT_DIR}/model_output/trained_model.joblib"

UNSORTED_DIR   = f"{PROJECT_DIR}/unsorted_audios"
IGNORE_DIRS = {"_metadata", "_readable", "_transcripts"}


# ─────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────

def banner(text, char="="):
    line = char * 64
    print(f"\n{line}\n{text}\n{line}")


def step(num, total, text):
    print(f"\n[Step {num}/{total}] {text}")
    print("-" * 64)


def info(text):
    print(f"  [info] {text}")


def warn(text):
    print(f"  [warn] {text}")


def status_dot(condition):
    """[YES] / [ no] indicator for the state display."""
    return "[YES]" if condition else "[ no]"


def ask(prompt, default=None):
    """Prompt the user; return their input or default on empty."""
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return ans if ans else default


def confirm(prompt, default_yes=True):
    """Yes/no prompt."""
    suffix = " [Y/n]" if default_yes else " [y/N]"
    try:
        ans = input(f"{prompt}{suffix}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if not ans:
        return default_yes
    return ans in ("y", "yes")


# ─────────────────────────────────────────────────────────────────
# SUBPROCESS RUNNER
# ─────────────────────────────────────────────────────────────────

def run_script(script, args=None, label=None):
    """Run a script, streaming output. Returns True on success."""
    args = args or []
    label = label or script

    if not os.path.exists(script):
        print(f"  [ERROR] {script} not found in current folder.")
        return False

    cmd = [sys.executable, script] + args
    t0 = time.perf_counter()
    print(f"  > {' '.join(cmd)}\n")

    try:
        proc = subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        print(f"\n  [interrupted] {label}")
        return False

    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"\n  [FAIL] {label} exited with code {proc.returncode} "
              f"(after {elapsed:.0f}s)")
        return False

    print(f"\n  [done] {label} finished in {elapsed:.0f}s")
    return True


# ─────────────────────────────────────────────────────────────────
# STATE INSPECTION  — used by the menu to show what's ready
# ─────────────────────────────────────────────────────────────────

def chunks_exist():
    if not os.path.exists(CHUNKS_DIR):
        return False
    for entry in os.listdir(CHUNKS_DIR):
        sub = os.path.join(CHUNKS_DIR, entry)
        if not os.path.isdir(sub) or entry in IGNORE_DIRS:
            continue
        if any(f.endswith(".wav") for f in os.listdir(sub)):
            return True
    return False


def count_chunks():
    """Total chunk WAVs across all person folders."""
    if not os.path.exists(CHUNKS_DIR):
        return 0
    n = 0
    for root, dirs, files in os.walk(CHUNKS_DIR):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        n += sum(1 for f in files if f.endswith(".wav"))
    return n


def features_newer_than_chunks():
    if not os.path.exists(FEATURES_CSV) or not os.path.exists(CHUNKS_DIR):
        return False
    feat_mtime = os.path.getmtime(FEATURES_CSV)
    for root, _, files in os.walk(CHUNKS_DIR):
        for f in files:
            if f.endswith(".wav"):
                if os.path.getmtime(os.path.join(root, f)) > feat_mtime:
                    return False
    return True


def count_unsorted():
    """Number of media files waiting in unsorted_audios/."""
    if not os.path.exists(UNSORTED_DIR):
        return 0
    media_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac",
                  ".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}
    return sum(1 for f in os.listdir(UNSORTED_DIR)
               if os.path.isfile(os.path.join(UNSORTED_DIR, f))
               and Path(f).suffix.lower() in media_exts)


def get_state():
    """Snapshot of what artifacts currently exist."""
    return {
        "raw_audio":  os.path.exists(RAW_DIR) and any(os.scandir(RAW_DIR)) if os.path.exists(RAW_DIR) else False,
        "unsorted":   count_unsorted(),
        "chunks":     chunks_exist(),
        "n_chunks":   count_chunks(),
        "features":   os.path.exists(FEATURES_CSV),
        "features_fresh": features_newer_than_chunks(),
        "model":      os.path.exists(MODEL_PATH),
    }


# ─────────────────────────────────────────────────────────────────
# WORKFLOWS  (each menu option calls one of these)
# ─────────────────────────────────────────────────────────────────

def workflow_train(raw_dir=None, force=False, include_smooth_report=False):
    """Training pipeline. Optionally also runs smoothing + report.

    audioconverter.py handles every audio/video format internally via
    ffmpeg, so no separate format-conversion step is needed.
    """
    raw_dir = raw_dir or RAW_DIR

    steps = [("validate", "Validate folder structure and filenames")]

    if chunks_exist() and not force:
        info("Chunks already exist — audioconverter.py will skip "
             "completed work (use --force to redo everything).")
    steps.append(("convert", "Run audioconverter.py (handles any audio/video format)"))

    if features_newer_than_chunks() and not force:
        info("features.csv is newer than all chunks — feature extraction "
             "may not be strictly needed (use --force to re-extract).")
    steps.append(("features", "Extract ~75 features per chunk"))

    steps.append(("train", "Train classifier with GroupKFold cross-validation"))

    if include_smooth_report:
        steps.append(("smooth", "Apply temporal smoothing"))
        steps.append(("report", "Generate writeup-ready report"))

    banner(f"TRAINING PIPELINE  ({'full' if include_smooth_report else 'train-only'})")
    print(f"Raw audio:  {raw_dir}")
    print(f"Force re-run: {force}")
    print(f"{len(steps)} step(s) to run.")

    total = len(steps)
    for i, (key, desc) in enumerate(steps, 1):
        step(i, total, desc)

        if key == "validate":
            if not run_script("test_setup_helper.py", ["check"], "setup check"):
                print("\n[!] Validation failed. Fix issues above and re-run.")
                return False
        elif key == "convert":
            if not run_script("audioconverter.py"):
                return False
        elif key == "features":
            if not run_script("feature_extractor.py"):
                return False
        elif key == "train":
            if not run_script("train_model.py"):
                return False
        elif key == "smooth":
            if not run_script("temporal_smoothing.py"):
                warn("Smoothing failed — training results still valid.")
        elif key == "report":
            if not run_script("generate_report.py"):
                warn("Report generation failed — model outputs are still in model_output/")

    banner("TRAINING PIPELINE COMPLETE")
    print(f"  Trained model:   {MODEL_PATH}")
    print(f"  Features:        {FEATURES_CSV}")
    print(f"  Full results:    {Path(MODEL_PATH).parent}/")
    if include_smooth_report:
        print(f"  Final report:    {Path(MODEL_PATH).parent}/FINAL_REPORT.md")
    return True


def workflow_predict(target):
    """Run the trained model on unlabeled audio."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[!] No trained model found at {MODEL_PATH}")
        print(f"    Train first.")
        return False
    if not target:
        print("[!] predict mode needs a target path.")
        return False
    banner(f"PREDICT — {target}")
    return run_script("predict_audio.py", [target])


def workflow_test(target):
    """Evaluate the model on labeled test chunks."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[!] No trained model found at {MODEL_PATH}")
        print(f"    Train first.")
        return False
    if not target:
        print("[!] test mode needs a target path containing labeled chunks.")
        return False
    banner(f"TEST — {target}")
    return run_script("test_classifier.py", ["--dir", target])


def workflow_validate():
    """RAVDESS feature-pipeline check."""
    banner("VALIDATE — RAVDESS feature-pipeline check")
    return run_script("ravdness_verify.py")


def workflow_smooth_only():
    """Just the smoothing pass (assumes model already exists)."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[!] No trained model found at {MODEL_PATH}. Train first.")
        return False
    banner("TEMPORAL SMOOTHING")
    return run_script("temporal_smoothing.py")


def workflow_report_only():
    """Just the report generation (assumes model already exists)."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[!] No trained model found at {MODEL_PATH}. Train first.")
        return False
    banner("GENERATE REPORT")
    return run_script("generate_report.py")


def workflow_features_only():
    """Just the feature extraction (assumes chunks exist)."""
    if not chunks_exist():
        print(f"\n[!] No chunks found in {CHUNKS_DIR}.")
        print(f"    Run training pipeline first to chunk audio.")
        return False
    banner("FEATURE EXTRACTION")
    return run_script("feature_extractor.py")


def workflow_preprocess_only():
    """Just the preprocessing (convert + chunk + filter) — stops before features."""
    banner("PREPROCESS ONLY  (convert + transcribe + chunk + filter)")
    if not run_script("test_setup_helper.py", ["check"], "setup check"):
        return False
    return run_script("audioconverter.py")


def workflow_sort_unsorted():
    """Sort files from unsorted_audios/ into per-person folders."""
    banner("SORT UNSORTED AUDIOS  (unsorted_audios/ -> audio/<Person>/)")
    return run_script("sort_unsorted.py")


# ─────────────────────────────────────────────────────────────────
# INTERACTIVE MENU
# ─────────────────────────────────────────────────────────────────

def show_state():
    """Print current state of artifacts."""
    s = get_state()
    print("\nCurrent state of the project:")
    if s['unsorted'] > 0:
        print(f"  [{s['unsorted']:>3}]  Files waiting in unsorted_audios/")
    print(f"  {status_dot(s['raw_audio'])}  Raw audio in {RAW_DIR}")
    if s['chunks']:
        print(f"  {status_dot(s['chunks'])}  Chunks generated  ({s['n_chunks']} total)")
    else:
        print(f"  {status_dot(s['chunks'])}  Chunks generated")
    print(f"  {status_dot(s['features'])}  features.csv exists")
    print(f"  {status_dot(s['model'])}  Trained model exists")


def show_menu():
    """Print the menu."""
    print()
    print("+" + "-" * 62 + "+")
    print("|  StayTuned -- Audio Pipeline                                 |")
    print("+" + "-" * 62 + "+")
    show_state()
    print("""
What would you like to do?

  PREPARING DATA
    0. Sort unsorted_audios into per-person folders

  TRAINING
    1. Train the classifier             (full training pipeline)
    2. Train + smooth + report          (everything)

  USING THE MODEL
    3. Predict on unlabeled audio       (asks for a path)
    4. Test on labeled chunks           (asks for a path)

  INDIVIDUAL STEPS
    5. Preprocess only                  (convert + chunk, no features/training)
    6. Extract features only            (chunks already exist)
    7. Apply temporal smoothing         (model already trained)
    8. Generate report only             (model already trained)

  VALIDATION
    9. Run RAVDESS feature-pipeline check

  q. Quit
""")


def interactive_loop():
    """Main interactive menu loop."""
    while True:
        show_menu()
        choice = ask("Choose an option", default="q")

        if choice is None or choice.lower() in ("q", "quit", "exit"):
            print("Bye!")
            return

        if choice == "0":
            workflow_sort_unsorted()

        elif choice == "1":
            force = confirm("Force re-run of completed steps?", default_yes=False)
            workflow_train(force=force, include_smooth_report=False)

        elif choice == "2":
            force = confirm("Force re-run of completed steps?", default_yes=False)
            workflow_train(force=force, include_smooth_report=True)

        elif choice == "3":
            target = ask("Path to audio file or folder to predict on")
            if target:
                workflow_predict(target)

        elif choice == "4":
            target = ask("Path to folder of LABELED test chunks")
            if target:
                workflow_test(target)

        elif choice == "5":
            workflow_preprocess_only()

        elif choice == "6":
            workflow_features_only()

        elif choice == "7":
            workflow_smooth_only()

        elif choice == "8":
            workflow_report_only()

        elif choice == "9":
            workflow_validate()

        else:
            print(f"  Unknown option: '{choice}'. Try a number from the menu, or 'q' to quit.")

        # Pause before showing menu again so the user can read results
        print()
        try:
            input("Press Enter to return to the menu...")
        except (EOFError, KeyboardInterrupt):
            print()
            return


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    # If no args, drop into interactive mode
    if len(sys.argv) == 1:
        interactive_loop()
        return

    # Otherwise parse CLI args (preserves non-interactive mode)
    ap = argparse.ArgumentParser(
        description="StayTuned pipeline orchestrator. Run with no arguments "
                    "for an interactive menu.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Modes:
  sort      Sort files from unsorted_audios/ into per-person folders
  train     Full training pipeline (preprocess + features + train)
  full      train + temporal_smoothing + generate_report
  predict   Run trained model on unlabeled audio
  test      Evaluate trained model on labeled chunks
  validate  RAVDESS feature-pipeline check

Examples:
  python run.py                         # interactive menu
  python run.py sort                    # sort unsorted_audios into folders
  python run.py train
  python run.py full
  python run.py predict D:/path/to/audio
  python run.py test D:/path/to/labeled_chunks
  python run.py validate
  python run.py train --force
""")

    ap.add_argument("mode",
                    choices=["train", "full", "predict", "test", "validate", "sort"],
                    help="Which workflow to run.")
    ap.add_argument("target", nargs="?",
                    help="Path argument for predict/test modes.")
    ap.add_argument("--raw-dir", default=None,
                    help="Override the raw audio folder.")
    ap.add_argument("--force", action="store_true",
                    help="Re-run steps even if outputs exist.")
    args = ap.parse_args()

    t0 = time.perf_counter()

    if args.mode == "train":
        ok = workflow_train(raw_dir=args.raw_dir, force=args.force,
                            include_smooth_report=False)
    elif args.mode == "full":
        ok = workflow_train(raw_dir=args.raw_dir, force=args.force,
                            include_smooth_report=True)
    elif args.mode == "predict":
        ok = workflow_predict(args.target)
    elif args.mode == "test":
        ok = workflow_test(args.target)
    elif args.mode == "validate":
        ok = workflow_validate()
    elif args.mode == "sort":
        ok = workflow_sort_unsorted()
    else:
        ap.print_help()
        return

    total = time.perf_counter() - t0
    banner(f"TOTAL TIME: {total:.0f}s ({total/60:.1f} min)")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()