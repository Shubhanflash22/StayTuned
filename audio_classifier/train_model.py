"""
Model Trainer — StayTuned Audio Attention Model
================================================

Trains a binary attention classifier (attentive vs distracted) on the
feature CSV produced by feature_extractor.py.

KEY DESIGN: evaluation uses GroupKFold cross-validation grouped by PERSON.
Every participant takes a turn as the held-out test set. This prevents the
model from "cheating" by memorising voices, and gives a reliable averaged
score instead of one lucky/unlucky split.

INPUT
  features.csv   (from feature_extractor.py)

OUTPUT
  model_results.txt          — full metrics report
  confusion_matrix.png       — confusion matrix plot
  feature_importance.png     — which features mattered most
  trained_model.joblib       — the final model (trained on all data)

SETUP
  pip install scikit-learn pandas numpy matplotlib joblib

RUN
  python train_model.py
"""

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

FEATURES_CSV = "E:/Project/features.csv"
OUT_DIR      = "E:/Project/model_output"

# "distracted" is the positive class for precision/recall —
# catching distraction is the goal of the system.
POSITIVE_LABEL = "distracted"

# Which models to compare. The script trains both and reports both.
MODELS = {
    "LogisticRegression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]),
    "RandomForest": Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42)),
    ]),
}


# ─────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────

def load_data():
    if not os.path.exists(FEATURES_CSV):
        print(f"[!] {FEATURES_CSV} not found. Run feature_extractor.py first.")
        return None, None, None, None

    df = pd.read_csv(FEATURES_CSV)

    meta_cols = ["file", "person", "label"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].fillna(0.0).values
    # Clean numpy array conversion to avoid pyarrow indexing TypeError
    y = np.array(df["label"].tolist())
    groups = np.array(df["person"].tolist())

    return X, y, groups, feature_cols


# ─────────────────────────────────────────────────────────────────
# CROSS-VALIDATED EVALUATION
# ─────────────────────────────────────────────────────────────────

def evaluate_model(name, model, X, y, groups):
    """Run GroupKFold CV. Returns per-fold metrics and pooled predictions."""
    n_groups = len(np.unique(groups))
    n_splits = min(n_groups, 5)  # at most 5 folds, at most one-per-person

    if n_splits < 2:
        print(f"  [!] Only {n_groups} person(s) — need at least 2 for CV.")
        return None

    gkf = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    all_true, all_pred = [], []

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])

        all_true.extend(y[te])
        all_pred.extend(pred)

        fold_metrics.append({
            "fold": fold,
            "test_person": np.unique(groups[te]).tolist(),
            "accuracy":  accuracy_score(y[te], pred),
            "precision": precision_score(y[te], pred, pos_label=POSITIVE_LABEL, zero_division=0),
            "recall":    recall_score(y[te], pred, pos_label=POSITIVE_LABEL, zero_division=0),
            "f1":        f1_score(y[te], pred, pos_label=POSITIVE_LABEL, zero_division=0),
        })

    return {
        "name": name,
        "n_splits": n_splits,
        "folds": fold_metrics,
        "all_true": all_true,
        "all_pred": all_pred,
    }


def summarise(results):
    """Average the per-fold metrics."""
    folds = results["folds"]
    return {
        "accuracy":  np.mean([f["accuracy"]  for f in folds]),
        "precision": np.mean([f["precision"] for f in folds]),
        "recall":    np.mean([f["recall"]    for f in folds]),
        "f1":        np.mean([f["f1"]        for f in folds]),
        "accuracy_std":  np.std([f["accuracy"]  for f in folds]),
        "f1_std":        np.std([f["f1"]        for f in folds]),
    }


# ─────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────

def plot_confusion(results, labels, out_path):
    cm = confusion_matrix(results["all_true"], results["all_pred"], labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {results['name']}\n(pooled across CV folds)")
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=14)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_feature_importance(model, feature_cols, out_path, top_n=20):
    """Only works for tree models that expose feature_importances_."""
    clf = model.named_steps.get("clf")
    if not hasattr(clf, "feature_importances_"):
        return False
    imp = clf.feature_importances_
    order = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(order)), imp[order][::-1], color="#0288D1")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feature_cols[i] for i in order][::-1], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Features (Random Forest)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("Model Trainer — Student Audio Attention Model")
    print("=" * 64)

    X, y, groups, feature_cols = load_data()
    if X is None:
        return

    labels = sorted(np.unique(y).tolist())
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\nDataset: {len(X)} chunks, {len(feature_cols)} features, "
          f"{len(np.unique(groups))} participants")
    print(f"Labels: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"Positive class (for precision/recall): '{POSITIVE_LABEL}'\n")

    report_lines = []
    report_lines.append("StayTuned — Audio Attention Model Results")
    report_lines.append("=" * 50)
    report_lines.append(f"Dataset: {len(X)} chunks, {len(feature_cols)} features, "
                        f"{len(np.unique(groups))} participants")
    report_lines.append(f"Evaluation: GroupKFold cross-validation (split by person)")
    report_lines.append("")

    best = None
    all_results = {}

    for name, model in MODELS.items():
        print(f"--- {name} ---")
        res = evaluate_model(name, model, X, y, groups)
        if res is None:
            continue
        all_results[name] = res
        summary = summarise(res)

        print(f"  CV folds: {res['n_splits']}")
        print(f"  Accuracy : {summary['accuracy']:.3f} (+/- {summary['accuracy_std']:.3f})")
        print(f"  Precision: {summary['precision']:.3f}")
        print(f"  Recall   : {summary['recall']:.3f}   <- priority metric")
        print(f"  F1       : {summary['f1']:.3f} (+/- {summary['f1_std']:.3f})\n")

        report_lines.append(f"[{name}]")
        report_lines.append(f"  CV folds: {res['n_splits']}")
        report_lines.append(f"  Accuracy : {summary['accuracy']:.3f} +/- {summary['accuracy_std']:.3f}")
        report_lines.append(f"  Precision: {summary['precision']:.3f}")
        report_lines.append(f"  Recall   : {summary['recall']:.3f}  (priority metric)")
        report_lines.append(f"  F1       : {summary['f1']:.3f} +/- {summary['f1_std']:.3f}")
        report_lines.append("  Per-fold:")
        for f in res["folds"]:
            report_lines.append(
                f"    fold {f['fold']} (test={f['test_person']}): "
                f"acc={f['accuracy']:.3f} prec={f['precision']:.3f} "
                f"rec={f['recall']:.3f} f1={f['f1']:.3f}")
        report_lines.append("")

        # Track the best model by F1
        if best is None or summary["f1"] > best[1]:
            best = (name, summary["f1"], res)

    if best is None:
        print("[!] No model could be evaluated (need >=2 participants).")
        return

    # --- Confusion matrix for the best model ---
    best_name, best_f1, best_res = best
    print(f"Best model: {best_name} (F1 = {best_f1:.3f})")
    report_lines.append(f"BEST MODEL: {best_name} (F1 = {best_f1:.3f})")
    report_lines.append("")
    report_lines.append("Pooled classification report (best model):")
    report_lines.append(classification_report(
        best_res["all_true"], best_res["all_pred"], zero_division=0))

    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plot_confusion(best_res, labels, cm_path)
    print(f"  Confusion matrix -> {cm_path}")

    # --- Train final model on ALL data + feature importance ---
    final_model = MODELS[best_name]
    final_model.fit(X, y)
    model_path = os.path.join(OUT_DIR, "trained_model.joblib")
    joblib.dump({"model": final_model, "features": feature_cols, "labels": labels},
                model_path)
    print(f"  Final model      -> {model_path}")

    fi_path = os.path.join(OUT_DIR, "feature_importance.png")
    if plot_feature_importance(final_model, feature_cols, fi_path):
        print(f"  Feature importance -> {fi_path}")

    # --- Write the text report ---
    report_path = os.path.join(OUT_DIR, "model_results.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"  Full report      -> {report_path}")

    print("\n" + "=" * 64)
    print("Done. All outputs in:", OUT_DIR)
    print("=" * 64)


if __name__ == "__main__":
    main()