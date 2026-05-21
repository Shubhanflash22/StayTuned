"""
Pipeline Test Runner — StayTuned Audio
=======================================

Runs the three pipeline scripts in order and verifies each one produced
the correct output. Use this to confirm the pipeline works before real
data collection.

It does NOT judge attention-detection accuracy — it checks that the code
runs end-to-end and the output files are structurally correct.

WHAT IT RUNS
  1. audioconverter.py        -> converted WAVs, chunks, train/test CSVs
  2. feature_extractor.py     -> features.csv
  3. train_model.py           -> model_output/ (report, plots, model)

For each, it then runs a set of PASS/FAIL checks on the output.

SETUP
  Make sure these are in the same folder:
    audioconverter.py, feature_extractor.py, train_model.py
  And that you've already placed test recordings via test_setup_helper.py.

RUN
  python run_all_test.py
"""

import os
import sys
import glob
import subprocess
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
# CONFIG  — must match the other scripts
# ─────────────────────────────────────────────────────────────────

PROJECT_DIR    = "D:/ECE228/Project"
RAW_DIR        = f"{PROJECT_DIR}/audio"
CONVERTED_DIR  = f"{PROJECT_DIR}/audio_conversion_output"
CHUNKS_DIR     = f"{PROJECT_DIR}/audio_chunks"
TRANSCRIPT_DIR = f"{PROJECT_DIR}/audio_transcripts"
FEATURES_CSV   = f"{PROJECT_DIR}/features.csv"
MODEL_OUT      = f"{PROJECT_DIR}/model_output"

# Script filenames (in the current folder)
SCRIPT_CONVERT = "audioconverter.py"
SCRIPT_FEATURE = "feature_extractor.py"
SCRIPT_TRAIN   = "train_model.py"

IGNORE_DIRS = {"_metadata", "_readable", "_transcripts"}


# ─────────────────────────────────────────────────────────────────
# OUTPUT HELPERS
# ─────────────────────────────────────────────────────────────────

PASS = "[PASS]"
FAIL = "[FAIL]"
INFO = "[ .. ]"

results = []  # (stage, ok, message)

def check(stage, condition, ok_msg, fail_msg):
    """Record a PASS/FAIL check."""
    if condition:
        print(f"  {PASS} {ok_msg}")
        results.append((stage, True, ok_msg))
    else:
        print(f"  {FAIL} {fail_msg}")
        results.append((stage, False, fail_msg))
    return condition


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


# ─────────────────────────────────────────────────────────────────
# RUN A SCRIPT
# ─────────────────────────────────────────────────────────────────

def run_script(script_name):
    """Run a pipeline script. Returns (success, stdout_tail)."""
    if not os.path.exists(script_name):
        print(f"  {FAIL} script not found: {script_name}")
        return False, ""

    print(f"  {INFO} running {script_name} ... (this may take a while)")
    try:
        proc = subprocess.run(
            [sys.executable, script_name],
            capture_output=True, text=True, timeout=3600,
        )
    except subprocess.TimeoutExpired:
        print(f"  {FAIL} {script_name} timed out after 1 hour")
        return False, ""

    tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
    if proc.returncode != 0:
        print(f"  {FAIL} {script_name} crashed (exit {proc.returncode})")
        err_tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        print("  --- error output ---")
        for line in err_tail.splitlines():
            print(f"    {line}")
        return False, tail

    print(f"  {INFO} {script_name} finished. Last lines:")
    for line in tail.splitlines():
        print(f"    | {line}")
    return True, tail


# ─────────────────────────────────────────────────────────────────
# STAGE CHECKS
# ─────────────────────────────────────────────────────────────────

def list_audio(folder):
    if not os.path.exists(folder):
        return []
    return [f for f in glob.glob(os.path.join(folder, "*.wav"))]


def check_converter():
    banner("STAGE 1 — audioconverter.py")
    ok, _ = run_script(SCRIPT_CONVERT)
    if not ok:
        results.append(("converter", False, "script crashed"))
        return False

    print("\n  Verifying outputs:")

    # converted WAVs exist
    conv_people = []
    if os.path.exists(CONVERTED_DIR):
        conv_people = [d for d in os.listdir(CONVERTED_DIR)
                       if os.path.isdir(os.path.join(CONVERTED_DIR, d))
                       and d not in IGNORE_DIRS]
    conv_wavs = []
    for p in conv_people:
        conv_wavs += list_audio(os.path.join(CONVERTED_DIR, p))
    check("converter", len(conv_wavs) > 0,
          f"converted 16k WAVs created ({len(conv_wavs)} files across {len(conv_people)} people)",
          f"no converted WAVs found in {CONVERTED_DIR}")

    # chunks exist
    chunk_people = []
    if os.path.exists(CHUNKS_DIR):
        chunk_people = [d for d in os.listdir(CHUNKS_DIR)
                        if os.path.isdir(os.path.join(CHUNKS_DIR, d))
                        and d not in IGNORE_DIRS]
    chunk_wavs = []
    for p in chunk_people:
        chunk_wavs += glob.glob(os.path.join(CHUNKS_DIR, p, "*_chunk_*.wav"))
    check("converter", len(chunk_wavs) > 0,
          f"audio chunks created ({len(chunk_wavs)} chunks)",
          f"no chunk files found in {CHUNKS_DIR} — clips may be too short")

    # at least 2 people (needed for the model later)
    check("converter", len(chunk_people) >= 2,
          f"chunks span {len(chunk_people)} people (>=2 needed for train/test split)",
          f"only {len(chunk_people)} person folder(s) with chunks — need 2+")

    return all(r[1] for r in results if r[0] == "converter")


def check_features():
    banner("STAGE 2 — feature_extractor.py")
    ok, _ = run_script(SCRIPT_FEATURE)
    if not ok:
        results.append(("features", False, "script crashed"))
        return False

    print("\n  Verifying outputs:")

    if not check("features", os.path.exists(FEATURES_CSV),
                 f"features.csv was created",
                 f"features.csv not found at {FEATURES_CSV}"):
        return False

    # Inspect the CSV
    try:
        import pandas as pd
        df = pd.read_csv(FEATURES_CSV)
    except Exception as e:
        check("features", False, "", f"could not read features.csv: {e}")
        return False

    check("features", len(df) > 0,
          f"features.csv has {len(df)} rows (chunks)",
          "features.csv is empty")

    meta = {"file", "person", "label"}
    feat_cols = [c for c in df.columns if c not in meta]
    check("features", len(feat_cols) >= 20,
          f"{len(feat_cols)} feature columns present",
          f"only {len(feat_cols)} feature columns — expected ~75")

    check("features", meta.issubset(set(df.columns)),
          "metadata columns present (file, person, label)",
          "missing one of: file, person, label")

    # both labels present
    if "label" in df.columns:
        labels = df["label"].value_counts().to_dict()
        check("features", len(labels) >= 2,
              f"both labels present: {labels}",
              f"only one label present: {labels} — model cannot learn")

    # no all-empty feature columns
    empty_cols = [c for c in feat_cols if df[c].isna().all()]
    check("features", len(empty_cols) == 0,
          "no completely-empty feature columns",
          f"empty feature columns found: {empty_cols[:5]}")

    # multiple people
    if "person" in df.columns:
        npeople = df["person"].nunique()
        check("features", npeople >= 2,
              f"features span {npeople} people",
              f"features only cover {npeople} person — need 2+")

    return all(r[1] for r in results if r[0] == "features")


def check_model():
    banner("STAGE 3 — train_model.py")
    ok, tail = run_script(SCRIPT_TRAIN)
    if not ok:
        results.append(("model", False, "script crashed"))
        return False

    print("\n  Verifying outputs:")

    report = os.path.join(MODEL_OUT, "model_results.txt")
    cm     = os.path.join(MODEL_OUT, "confusion_matrix.png")
    model  = os.path.join(MODEL_OUT, "trained_model.joblib")

    check("model", os.path.exists(report),
          "model_results.txt created", f"missing {report}")
    check("model", os.path.exists(cm),
          "confusion_matrix.png created", f"missing {cm}")
    check("model", os.path.exists(model),
          "trained_model.joblib created", f"missing {model}")

    # Pull the F1 from the report and sanity-check it
    if os.path.exists(report):
        try:
            text = open(report).read()
            f1_vals = []
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("F1"):
                    # format: "F1       : 0.873 +/- 0.041"
                    part = line.split(":")[1].strip().split()[0]
                    f1_vals.append(float(part))
            if f1_vals:
                best_f1 = max(f1_vals)
                print(f"  {INFO} best F1 reported: {best_f1:.3f}")
                # On obviously-different test clips (silent vs talking),
                # a working pipeline should separate them well.
                if best_f1 >= 0.75:
                    check("model", True,
                          f"model separates the test classes well (F1={best_f1:.3f}) "
                          f"— feature extraction is capturing real signal", "")
                else:
                    print(f"  {INFO} F1={best_f1:.3f} is low. If your test clips were "
                          f"obviously different (silent vs talking),")
                    print(f"       this suggests a feature or label problem worth "
                          f"investigating. Not a hard failure.")
                    results.append(("model", True,
                          f"ran OK but F1={best_f1:.3f} is low — inspect features.csv"))
        except Exception as e:
            print(f"  {INFO} could not parse F1 from report: {e}")

    return all(r[1] for r in results if r[0] == "model")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    banner("StayTuned Pipeline Test Runner")
    print("This runs the 3 pipeline scripts and verifies their outputs.")
    print("It checks that the CODE works — not that attention detection is accurate.")

    # Pre-flight: do the scripts and raw audio exist?
    missing = [s for s in (SCRIPT_CONVERT, SCRIPT_FEATURE, SCRIPT_TRAIN)
               if not os.path.exists(s)]
    if missing:
        print(f"\n[!] These scripts are missing from the current folder: {missing}")
        print(f"    Put all pipeline scripts in the same folder and re-run.")
        return

    if not os.path.exists(RAW_DIR) or not any(
            os.path.isdir(os.path.join(RAW_DIR, d)) for d in os.listdir(RAW_DIR)):
        print(f"\n[!] No raw audio found in {RAW_DIR}.")
        print(f"    Run:  python test_setup_helper.py setup")
        print(f"    then place recordings and run: python test_setup_helper.py check")
        return

    s1 = check_converter()
    if not s1:
        print("\n[!] Stage 1 failed — fix it before continuing. Stopping here.")
        final_summary()
        return

    s2 = check_features()
    if not s2:
        print("\n[!] Stage 2 failed — fix it before continuing. Stopping here.")
        final_summary()
        return

    check_model()
    final_summary()


def final_summary():
    banner("FINAL SUMMARY")
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    failed = total - passed

    by_stage = {}
    for stage, ok, msg in results:
        by_stage.setdefault(stage, []).append((ok, msg))

    for stage in ["converter", "features", "model"]:
        if stage not in by_stage:
            continue
        checks = by_stage[stage]
        sp = sum(1 for ok, _ in checks if ok)
        print(f"\n  {stage}:  {sp}/{len(checks)} checks passed")
        for ok, msg in checks:
            mark = PASS if ok else FAIL
            print(f"    {mark} {msg}")

    print("\n" + "-" * 64)
    print(f"  TOTAL: {passed}/{total} checks passed")
    if failed == 0:
        print("\n  ALL CHECKS PASSED — the pipeline is working correctly.")
        print("  You can now collect real multi-person data and re-run the")
        print("  same scripts on it.")
    else:
        print(f"\n  {failed} check(s) failed — see the [FAIL] lines above.")
        print("  Fix those, then run this test again.")
    print("=" * 64)


if __name__ == "__main__":
    main()