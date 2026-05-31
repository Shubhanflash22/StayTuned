"""
Results Report Generator — StayTuned Audio Attention Model
===========================================================

Collects every output the pipeline produced and assembles a single,
clean, writeup-ready summary: a Markdown report plus a combined results
figure. Run this LAST, after train_model.py (and optionally
temporal_smoothing.py).

WHAT IT GATHERS
  - dataset stats from features.csv
  - per-model + per-fold metrics from model_output/model_results.txt
  - the confusion matrix and feature-importance plots (referenced)
  - smoothing comparison, if temporal_smoothing.py was run

WHAT IT PRODUCES
  model_output/FINAL_REPORT.md     — paste-ready results section
  model_output/results_summary.png — one combined figure for the report

SETUP
  pip install pandas numpy matplotlib

RUN
  python generate_report.py
"""

import os
import re
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

FEATURES_CSV   = "D:/ECE228/Project/features.csv"
MODEL_OUT      = "D:/ECE228/Project/model_output"
RESULTS_TXT    = f"{MODEL_OUT}/model_results.txt"
SMOOTHING_TXT  = f"{MODEL_OUT}/smoothing_results.txt"


# ─────────────────────────────────────────────────────────────────
# DATASET SUMMARY
# ─────────────────────────────────────────────────────────────────

def summarise_dataset():
    if not os.path.exists(FEATURES_CSV):
        return None
    df = pd.read_csv(FEATURES_CSV)
    meta = {"file", "person", "label"}
    feat_cols = [c for c in df.columns if c not in meta]
    return {
        "n_chunks": len(df),
        "n_features": len(feat_cols),
        "n_people": df["person"].nunique() if "person" in df else 0,
        "label_counts": df["label"].value_counts().to_dict() if "label" in df else {},
        "person_counts": df["person"].value_counts().to_dict() if "person" in df else {},
    }


# ─────────────────────────────────────────────────────────────────
# PARSE model_results.txt
# ─────────────────────────────────────────────────────────────────

def parse_model_results():
    """Pull the per-model summary metrics out of model_results.txt."""
    if not os.path.exists(RESULTS_TXT):
        return None
    text = open(RESULTS_TXT).read()

    models = {}
    current = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"\[(.+)\]$", s)
        if m:
            current = m.group(1)
            models[current] = {}
            continue
        if current:
            for key in ["Accuracy", "Precision", "Recall", "F1"]:
                if s.startswith(key):
                    # e.g. "F1       : 0.842 +/- 0.031"
                    val = s.split(":")[1].strip().split()[0]
                    try:
                        models[current][key.lower()] = float(val)
                    except ValueError:
                        pass

    # Best model line
    best = None
    bm = re.search(r"BEST MODEL:\s*(\S+)", text)
    if bm:
        best = bm.group(1)
    return {"models": models, "best": best, "raw_text": text}


def parse_smoothing():
    if not os.path.exists(SMOOTHING_TXT):
        return None
    text = open(SMOOTHING_TXT).read()
    rows = {}
    for line in text.splitlines():
        s = line.strip()
        for key in ["accuracy", "precision", "recall", "f1"]:
            if s.startswith(key):
                nums = re.findall(r"[\d.]+", s)
                if len(nums) >= 2:
                    rows[key] = (float(nums[-2]), float(nums[-1]))  # (raw, smoothed)
    return rows if rows else None


# ─────────────────────────────────────────────────────────────────
# COMBINED FIGURE
# ─────────────────────────────────────────────────────────────────

def make_summary_figure(dataset, model_results, smoothing, out_path):
    panels = 2 + (1 if smoothing else 0)
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 4.3))
    if panels == 1:
        axes = [axes]

    # Panel 1 — label balance
    ax = axes[0]
    if dataset and dataset["label_counts"]:
        labels = list(dataset["label_counts"].keys())
        counts = list(dataset["label_counts"].values())
        ax.bar(labels, counts, color=["#0288D1", "#7B1FA2", "#00897B", "#F9A825"][:len(labels)])
        ax.set_title("Dataset — chunks per label")
        ax.set_ylabel("Chunks")
        for i, c in enumerate(counts):
            ax.text(i, c + max(counts) * 0.02, str(c), ha="center", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no dataset info", ha="center")
        ax.set_axis_off()

    # Panel 2 — model comparison
    ax = axes[1]
    if model_results and model_results["models"]:
        models = list(model_results["models"].keys())
        metrics = ["precision", "recall", "f1"]
        x = np.arange(len(metrics))
        w = 0.8 / max(len(models), 1)
        colors = ["#90CAF9", "#0288D1", "#1A237E"]
        for i, mdl in enumerate(models):
            vals = [model_results["models"][mdl].get(k, 0) for k in metrics]
            ax.bar(x + i * w, vals, w, label=mdl, color=colors[i % len(colors)])
        ax.set_xticks(x + w * (len(models) - 1) / 2)
        ax.set_xticklabels([m.capitalize() for m in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_title("Model comparison")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "no model results", ha="center")
        ax.set_axis_off()

    # Panel 3 — smoothing (optional)
    if smoothing:
        ax = axes[2]
        keys = ["accuracy", "precision", "recall", "f1"]
        keys = [k for k in keys if k in smoothing]
        x = np.arange(len(keys))
        w = 0.35
        raw = [smoothing[k][0] for k in keys]
        smo = [smoothing[k][1] for k in keys]
        ax.bar(x - w/2, raw, w, label="Raw", color="#90CAF9")
        ax.bar(x + w/2, smo, w, label="Smoothed", color="#0288D1")
        ax.set_xticks(x)
        ax.set_xticklabels([k.capitalize() for k in keys])
        ax.set_ylim(0, 1.05)
        ax.set_title("Temporal smoothing effect")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# MARKDOWN REPORT
# ─────────────────────────────────────────────────────────────────

def write_markdown(dataset, model_results, smoothing, out_path):
    L = []
    L.append("# StayTuned — Audio Attention Model: Results\n")
    L.append("_Auto-generated results summary. Paste into the project report "
             "and edit as needed._\n")

    # Dataset
    L.append("## Dataset\n")
    if dataset:
        L.append(f"- Total chunks: **{dataset['n_chunks']}**")
        L.append(f"- Features per chunk: **{dataset['n_features']}**")
        L.append(f"- Participants: **{dataset['n_people']}**")
        if dataset["label_counts"]:
            bal = ", ".join(f"{k}: {v}" for k, v in dataset["label_counts"].items())
            L.append(f"- Label balance: {bal}")
        if dataset["person_counts"]:
            pc = ", ".join(f"{k}: {v}" for k, v in dataset["person_counts"].items())
            L.append(f"- Chunks per participant: {pc}")
    else:
        L.append("_features.csv not found._")
    L.append("")

    # Model results
    L.append("## Model Performance\n")
    L.append("Evaluation uses **GroupKFold cross-validation grouped by "
             "participant** — every participant is held out as the test set "
             "once. This prevents the model from memorising voices and gives "
             "an averaged, reliable score.\n")
    if model_results and model_results["models"]:
        L.append("| Model | Accuracy | Precision | Recall | F1 |")
        L.append("|-------|----------|-----------|--------|----|")
        for mdl, m in model_results["models"].items():
            L.append(f"| {mdl} | {m.get('accuracy', 0):.3f} | "
                     f"{m.get('precision', 0):.3f} | {m.get('recall', 0):.3f} | "
                     f"{m.get('f1', 0):.3f} |")
        L.append("")
        if model_results["best"]:
            L.append(f"**Best model: {model_results['best']}**\n")
        L.append("_Recall is the priority metric: missing a distracted "
                 "student (false negative) is a more serious failure than a "
                 "false alarm._\n")
    else:
        L.append("_model_results.txt not found — run train_model.py._\n")

    # Smoothing
    if smoothing:
        L.append("## Temporal Smoothing\n")
        L.append("Per-chunk predictions were smoothed over consecutive "
                 "chunks (majority vote), reflecting the temporal-hysteresis "
                 "idea in the proposal.\n")
        L.append("| Metric | Raw | Smoothed |")
        L.append("|--------|-----|----------|")
        for k, (raw, smo) in smoothing.items():
            L.append(f"| {k.capitalize()} | {raw:.3f} | {smo:.3f} |")
        L.append("")

    # Figures
    L.append("## Figures\n")
    L.append("- `confusion_matrix.png` — confusion matrix of the best model")
    L.append("- `feature_importance.png` — most informative audio features")
    L.append("- `results_summary.png` — combined results figure")
    if smoothing:
        L.append("- `smoothing_comparison.png` — raw vs smoothed predictions")
    L.append("")

    # Limitations
    L.append("## Limitations (state these honestly in the report)\n")
    L.append("- Small participant pool — results are a proof-of-concept, "
             "not a generalisation claim.")
    L.append("- Audio-only — visual modality (gaze, head pose) is future work.")
    L.append("- Binary classification — the recorded states were collapsed "
             "to attentive vs distracted.")
    L.append("- Audio alone cannot perfectly separate a brief on-topic "
             "exchange from genuine disengagement; mitigated with temporal "
             "smoothing and a brief-interruption recording category.")
    L.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("Results Report Generator")
    print("=" * 64)

    dataset       = summarise_dataset()
    model_results = parse_model_results()
    smoothing     = parse_smoothing()

    if dataset is None and model_results is None:
        print("[!] Nothing to report — run feature_extractor.py and "
              "train_model.py first.")
        return

    os.makedirs(MODEL_OUT, exist_ok=True)

    fig_path = os.path.join(MODEL_OUT, "results_summary.png")
    make_summary_figure(dataset, model_results, smoothing, fig_path)
    print(f"  Summary figure -> {fig_path}")

    md_path = os.path.join(MODEL_OUT, "FINAL_REPORT.md")
    write_markdown(dataset, model_results, smoothing, md_path)
    print(f"  Markdown report -> {md_path}")

    # Console preview
    print("\n--- quick summary ---")
    if dataset:
        print(f"  {dataset['n_chunks']} chunks, {dataset['n_people']} people, "
              f"{dataset['n_features']} features")
    if model_results and model_results["best"]:
        b = model_results["models"].get(model_results["best"], {})
        print(f"  best model: {model_results['best']}  "
              f"F1={b.get('f1', 0):.3f}  recall={b.get('recall', 0):.3f}")
    if smoothing and "f1" in smoothing:
        print(f"  smoothing: F1 {smoothing['f1'][0]:.3f} -> {smoothing['f1'][1]:.3f}")
    print("=" * 64)


if __name__ == "__main__":
    main()