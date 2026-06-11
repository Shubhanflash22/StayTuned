import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, balanced_accuracy_score,
    matthews_corrcoef
)

# ─── CONFIGURATION ────────────────────────────────────────────────────────────

# ── Output files produced by multimodal_attention_detector.py --fusion-mode all ──
# The detector names them:  <base>_<mode_key>.xlsx
# e.g.  attention_report_case1_audio_only.xlsx, attention_report_case2_video_only.xlsx ...
#
# If you ran with a custom --output-excel path, update BASE_REPORT_PATH below.
BASE_REPORT_PATH = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\attention_report"

CASES = {
    "Case 1\nFull Audio\nNo Video":  BASE_REPORT_PATH + "_case1_audio_only.xlsx",
    "Case 2\nFull Video\nNo Audio":  BASE_REPORT_PATH + "_case2_video_only.xlsx",
    "Case 3\n50/50 Weights":         BASE_REPORT_PATH + "_case3_equal.xlsx",
    "Case 4\nOur Weights\n(85/15)":  BASE_REPORT_PATH + "_case4_our_weights.xlsx",
}

GT_PATH = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\Ground truth.xlsx"

OUTPUT_PLOT = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y1Q3\ECE 228 - Machine Learning for Physical Applications\Project\Codes\Combined\metrics_comparison.png"

# ─── COLOUR PALETTE ────────────────────────────────────────────────────────────
# Four distinct, accessible colours for the four cases
CASE_COLORS = ["#4A90D9", "#E07B54", "#5CB87A", "#9B6DD1"]

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def normalize_label(val):
    if pd.isna(val):
        return None
    val_str = str(val).strip().lower()
    if val_str in ("yes", "y", "attention", "paying attention", "attentive",
                   "1", "1.0", "true", "focused"):
        return 1
    if val_str in ("no", "n", "no attention", "distracted", "0", "0.0",
                   "false", "inattentive", "disengaged"):
        return 0
    try:
        fval = float(val_str)
        return 1 if fval >= 0.5 else 0
    except ValueError:
        pass
    return None


def normalize_time(val):
    if pd.isna(val):
        return ""
    val_str = str(val).strip()
    val_str = re.sub(r"\s*\(\d+\.?\d*s?\)", "", val_str, flags=re.IGNORECASE)

    def to_seconds(token):
        token = token.strip().lower().rstrip("s")
        if ":" in token:
            parts = token.split(":")
            return int(parts[0]) * 60 + int(parts[1])
        try:
            return int(float(token))
        except ValueError:
            return None

    parts = re.split(r"\s*-\s*", val_str)
    if len(parts) == 2:
        s, e = to_seconds(parts[0]), to_seconds(parts[1])
        if s is not None and e is not None:
            return f"{s}-{e}"
    return val_str.strip().lower()


def find_column(df, keywords):
    for col in df.columns:
        if any(kw in str(col).lower() for kw in keywords):
            return col
    return None


def load_and_align(gen_path, df_gt_clean):
    """Load a generated predictions file and align it with the ground truth."""
    if not os.path.exists(gen_path):
        print(f"  [!] File not found: {gen_path}")
        return None

    try:
        df_gen = pd.read_excel(gen_path)
    except Exception as e:
        print(f"  [!] Error reading {gen_path}: {e}")
        return None

    file_kw  = ["name", "file", "video", "clip"]
    time_kw  = ["interval", "time", "second", "range"]
    label_kw = ["status", "attention", "label", "state", "truth", "ground", "pred"]

    col_file  = find_column(df_gen, file_kw)
    col_time  = find_column(df_gen, time_kw)
    col_label = find_column(df_gen, label_kw)

    if not (col_file and col_time and col_label):
        print(f"  [!] Could not detect required columns in: {gen_path}")
        return None

    df_gen_clean = pd.DataFrame({
        "file": df_gen[col_file].apply(lambda x: os.path.basename(str(x).strip().lower())),
        "time": df_gen[col_time].apply(normalize_time),
        "pred": df_gen[col_label].apply(normalize_label),
    }).dropna()

    merged = pd.merge(df_gen_clean, df_gt_clean, on=["file", "time"], how="inner")
    if merged.empty:
        print(f"  [!] No matching (file, time) pairs for: {gen_path}")
        return None

    y_true = merged["true"].astype(int).values
    y_pred = merged["pred"].astype(int).values
    return y_true, y_pred


def compute_metrics(y_true, y_pred):
    """Return a dict of all metrics we want to report."""
    # ROC-AUC: requires at least two classes present
    try:
        auc = roc_auc_score(y_true, y_pred)
    except ValueError:
        auc = float("nan")

    return {
        "Accuracy":          accuracy_score(y_true, y_pred),
        "F1 Score\n(Attentive)": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Macro F1":          f1_score(y_true, y_pred, average="macro", zero_division=0),
        "ROC-AUC":           auc,
        # ─── additional informative metrics ───────────────────────────────
        "Balanced\nAccuracy":balanced_accuracy_score(y_true, y_pred),
        "Precision\n(Attentive)":precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall\n(Attentive)":recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "MCC":               matthews_corrcoef(y_true, y_pred),
    }

# ─── PLOTTING HELPERS ─────────────────────────────────────────────────────────

def _style_ax(ax):
    """Shared axis polish: remove top/right spines, light grid."""
    ax.set_facecolor("#ffffff")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.tick_params(labelsize=8)


def plot_grouped_bar(ax, all_metrics, short_labels, metric_key, colors, title):
    """Classic grouped bar — one cluster per case."""
    vals = [m.get(metric_key, float("nan")) for m in all_metrics]
    x = np.arange(len(short_labels))
    bars = ax.bar(x, vals, color=colors, width=0.58, zorder=3,
                  edgecolor="white", linewidth=0.7)
    for bar, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="#333333")
    ax.set_ylim(0, 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    _style_ax(ax)


def plot_horizontal_bar(ax, all_metrics, short_labels, metric_keys, colors, title):
    """Horizontal grouped bar — metrics on Y, one bar per case."""
    n_metrics = len(metric_keys)
    n_cases   = len(all_metrics)
    bar_h     = 0.18
    group_gap = 0.12
    group_h   = n_cases * bar_h + group_gap

    y_ticks = []
    for mi, key in enumerate(metric_keys):
        base = mi * group_h
        for ci, (m, color, slabel) in enumerate(zip(all_metrics, colors, short_labels)):
            v = m.get(key, float("nan"))
            y = base + ci * bar_h
            if not np.isnan(v):
                ax.barh(y, v, height=bar_h * 0.85, color=color,
                        zorder=3, edgecolor="white", linewidth=0.5)
                ax.text(v + 0.008, y, f"{v:.3f}",
                        va="center", fontsize=7, color="#333333")
        y_ticks.append(base + (n_cases - 1) * bar_h / 2)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels([k.replace("\n", " ") for k in metric_keys], fontsize=8)
    ax.set_xlim(0, 1.18)
    ax.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    _style_ax(ax)


def plot_line_dot(ax, all_metrics, short_labels, metric_keys, colors, title):
    """Line + dot chart — each metric is a line across cases."""
    x = np.arange(len(short_labels))
    line_styles = ["-", "--", "-.", ":"]
    markers     = ["o", "s", "D", "^", "v", "P"]
    for ki, key in enumerate(metric_keys):
        vals = np.array([m.get(key, float("nan")) for m in all_metrics],
                        dtype=float)
        label = key.replace("\n", " ")
        color = plt.cm.tab10(ki / max(len(metric_keys) - 1, 1))
        ax.plot(x, vals,
                linestyle=line_styles[ki % len(line_styles)],
                marker=markers[ki % len(markers)],
                color=color, linewidth=1.6, markersize=7,
                label=label, zorder=3)
        for xi, v in zip(x, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.018, f"{v:.3f}",
                        ha="center", fontsize=7, color=color)
    ax.set_ylim(0, 1.16)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.85,
              edgecolor="#cccccc", ncol=2)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    _style_ax(ax)


def plot_lollipop(ax, all_metrics, short_labels, metric_key, colors, title):
    """Lollipop chart for a single metric."""
    vals = [m.get(metric_key, float("nan")) for m in all_metrics]
    x    = np.arange(len(short_labels))
    for xi, (v, color) in enumerate(zip(vals, colors)):
        if not np.isnan(v):
            ax.vlines(xi, 0, v, colors=color, linewidth=2.5, zorder=2)
            ax.plot(xi, v, "o", color=color, markersize=11,
                    zorder=3, markeredgecolor="white", markeredgewidth=1.2)
            ax.text(xi, v + 0.022, f"{v:.3f}",
                    ha="center", fontsize=8, fontweight="bold", color=color)
    ax.set_ylim(0, 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    _style_ax(ax)


def plot_stacked_bar(ax, all_metrics, short_labels, metric_keys, colors_metrics,
                     case_colors, title):
    """Stacked bar — shows how each metric contributes to a total per case.
    Each stack segment is one metric, normalised so the bar always reaches 1.
    Colour is per-metric (not per-case) so segments are distinguishable.
    """
    n = len(short_labels)
    x = np.arange(n)
    raw = np.array([[m.get(k, 0.0) for k in metric_keys]
                    for m in all_metrics], dtype=float)
    # Normalise rows so each bar sums to 1
    row_sum = raw.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    normed = raw / row_sum

    bottoms = np.zeros(n)
    for ki, (key, mc) in enumerate(zip(metric_keys, colors_metrics)):
        ax.bar(x, normed[:, ki], bottom=bottoms, color=mc,
               width=0.55, zorder=3, edgecolor="white", linewidth=0.5,
               label=key.replace("\n", " "))
        # Place label in segment if tall enough
        for xi, (b, h) in enumerate(zip(bottoms, normed[:, ki])):
            if h > 0.04:
                ax.text(xi, b + h / 2, f"{raw[xi, ki]:.2f}",
                        ha="center", va="center", fontsize=6.5,
                        color="white", fontweight="bold")
        bottoms += normed[:, ki]

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8, fontweight="bold")
    ax.set_ylabel("Proportional share", fontsize=7)
    ax.legend(fontsize=6.5, loc="upper right", framealpha=0.85,
              edgecolor="#cccccc", ncol=2)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    _style_ax(ax)


def plot_heatmap(ax, all_metrics, short_labels, metric_keys, title):
    """Heatmap — cases × metrics, colour = value."""
    data = np.array([[m.get(k, float("nan")) for k in metric_keys]
                     for m in all_metrics], dtype=float)
    im = ax.imshow(data, aspect="auto", cmap="YlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(metric_keys)))
    ax.set_xticklabels([k.replace("\n", " ") for k in metric_keys],
                       rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(short_labels)))
    ax.set_yticklabels(short_labels, fontsize=8, fontweight="bold")
    for ri in range(len(short_labels)):
        for ci in range(len(metric_keys)):
            v = data[ri, ci]
            if not np.isnan(v):
                txt_color = "white" if v < 0.45 else "#1a1a2e"
                ax.text(ci, ri, f"{v:.3f}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color=txt_color)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=5, color="#1a1a2e")
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def plot_summary_table(ax, all_metrics, short_labels, metric_keys, row_labels,
                       case_colors, title):
    """Styled summary table with best-value highlighting."""
    ax.axis("off")
    cell_text = []
    for key in metric_keys:
        row = []
        for m in all_metrics:
            v = m.get(key, float("nan"))
            row.append("—" if np.isnan(v) else f"{v:.3f}")
        cell_text.append(row)

    tbl = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=short_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.1, 1.6)

    for j, color in enumerate(case_colors):
        cell = tbl[(0, j)]
        cell.set_facecolor(color)
        cell.set_text_props(color="white", fontweight="bold")

    for ri, key in enumerate(metric_keys):
        vals = [m.get(key, float("nan")) for m in all_metrics]
        if all(np.isnan(v) for v in vals):
            continue
        best_j = int(np.nanargmax(vals))
        tbl[(ri + 1, best_j)].set_facecolor("#c8f0d4")
        tbl[(ri + 1, best_j)].set_text_props(fontweight="bold")

    ax.set_title(title, fontsize=10, fontweight="bold", pad=8, color="#1a1a2e")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("  ATTENTION PREDICTION VALIDATION — MULTI-CASE COMPARISON")
    print("=" * 64)

    # ── Load ground truth ──────────────────────────────────────────────────
    if not os.path.exists(GT_PATH):
        print(f"[!] Ground truth file not found: {GT_PATH}")
        return

    try:
        df_gt = pd.read_excel(GT_PATH)
    except Exception as e:
        print(f"[!] Error loading ground truth: {e}")
        return

    file_kw  = ["name", "file", "video", "clip"]
    time_kw  = ["interval", "time", "second", "range"]
    label_kw = ["status", "attention", "label", "state", "truth", "ground"]

    col_gt_file  = find_column(df_gt, file_kw)
    col_gt_time  = find_column(df_gt, time_kw)
    col_gt_label = find_column(df_gt, label_kw)

    if not (col_gt_file and col_gt_time and col_gt_label):
        print("[!] Ground truth column detection failed.")
        return

    df_gt_clean = pd.DataFrame({
        "file": df_gt[col_gt_file].apply(lambda x: os.path.basename(str(x).strip().lower())),
        "time": df_gt[col_gt_time].apply(normalize_time),
        "true": df_gt[col_gt_label].apply(normalize_label),
    }).dropna()

    # ── Load each case ─────────────────────────────────────────────────────
    case_labels  = list(CASES.keys())
    all_metrics  = []

    for label, path in CASES.items():
        print(f"\n  Processing: {label.replace(chr(10), ' ')}")
        result = load_and_align(path, df_gt_clean)
        if result is None:
            all_metrics.append({k: float("nan") for k in [
                "Accuracy", "F1 Score\n(Attentive)", "Macro F1", "ROC-AUC",
                "Balanced\nAccuracy", "Precision\n(Attentive)",
                "Recall\n(Attentive)", "MCC"
            ]})
        else:
            y_true, y_pred = result
            m = compute_metrics(y_true, y_pred)
            all_metrics.append(m)
            print(f"    Aligned {len(y_true)} intervals  |  "
                  f"Acc={m['Accuracy']:.4f}  MacroF1={m['Macro F1']:.4f}  "
                  f"ROC-AUC={m['ROC-AUC']:.4f}")

    # ── Compulsory metrics ─────────────────────────────────────────────────
    compulsory = [
        "Accuracy",
        "F1 Score\n(Attentive)",
        "Macro F1",
        "ROC-AUC",
    ]
    extra = [
        "Balanced\nAccuracy",
        "Precision\n(Attentive)",
        "Recall\n(Attentive)",
        "MCC",
    ]
    all_metric_keys = compulsory + extra
    all_row_labels  = ["Accuracy", "F1 (att)", "Macro F1", "ROC-AUC",
                       "Bal. Acc", "Precision", "Recall", "MCC"]

    short_labels = [f"C{i+1}" for i in range(len(case_labels))]

    # Colours for stacked-bar segments (one per metric)
    metric_colors = [
        "#4A90D9", "#E07B54", "#5CB87A", "#9B6DD1",
        "#F0B429", "#E05C94", "#3DBFBF", "#8B8B8B",
    ]

    # ── Figure layout  (4 rows × 4 cols) ──────────────────────────────────
    fig = plt.figure(figsize=(22, 28), facecolor="#f4f6f9")
    fig.suptitle(
        "Attention Detection — Multi-Modal Fusion Strategy Comparison",
        fontsize=17, fontweight="bold", color="#1a1a2e", y=0.997, va="top",
    )

    gs = GridSpec(
        4, 4,
        figure=fig,
        hspace=0.55, wspace=0.40,
        top=0.965, bottom=0.04,
        left=0.06, right=0.97,
        height_ratios=[1, 1, 1.1, 1.1],
    )

    # ── Row 0: Grouped bar — one panel per compulsory metric ──────────────
    for ci, key in enumerate(compulsory):
        ax = fig.add_subplot(gs[0, ci])
        plot_grouped_bar(ax, all_metrics, short_labels, key,
                         CASE_COLORS, key.replace("\n", " "))

    # ── Row 1: Grouped bar — one panel per extra metric ───────────────────
    for ci, key in enumerate(extra):
        ax = fig.add_subplot(gs[1, ci])
        plot_grouped_bar(ax, all_metrics, short_labels, key,
                         CASE_COLORS, key.replace("\n", " "))

    # ── Row 2, cols 0-1: Horizontal grouped bar (all 8 metrics) ──────────
    ax_hbar = fig.add_subplot(gs[2, :2])
    plot_horizontal_bar(ax_hbar, all_metrics, short_labels,
                        all_metric_keys, CASE_COLORS,
                        "All Metrics — Horizontal Comparison")

    # ── Row 2, cols 2-3: Line + dot (compulsory metrics across cases) ─────
    ax_line = fig.add_subplot(gs[2, 2:])
    plot_line_dot(ax_line, all_metrics, short_labels,
                  compulsory,
                  CASE_COLORS,
                  "Compulsory Metrics — Trend Across Cases")

    # ── Row 3, col 0: Lollipop — Macro F1 ────────────────────────────────
    ax_lol = fig.add_subplot(gs[3, 0])
    plot_lollipop(ax_lol, all_metrics, short_labels,
                  "Macro F1", CASE_COLORS, "Macro F1 — Lollipop")

    # ── Row 3, col 1: Stacked bar (proportional) ─────────────────────────
    ax_stack = fig.add_subplot(gs[3, 1])
    plot_stacked_bar(ax_stack, all_metrics, short_labels,
                     compulsory, metric_colors[:4],
                     CASE_COLORS, "Proportional Metric Share\n(Compulsory)")

    # ── Row 3, col 2: Heatmap ─────────────────────────────────────────────
    ax_heat = fig.add_subplot(gs[3, 2])
    plot_heatmap(ax_heat, all_metrics, short_labels,
                 all_metric_keys, "Metric Heatmap")

    # ── Row 3, col 3: Summary table ───────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[3, 3])
    plot_summary_table(ax_tbl, all_metrics, short_labels,
                       all_metric_keys, all_row_labels,
                       CASE_COLORS, "Summary (green = best)")

    # ── Legend ─────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=c,
                       label=f"C{i+1}: {lbl.replace(chr(10), ' ').strip()}")
        for i, (lbl, c) in enumerate(zip(case_labels, CASE_COLORS))
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=9,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.001),
        title="Cases",
        title_fontsize=9,
    )

    # ── Save ───────────────────────────────────────────────────────────────
    plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n{'=' * 64}")
    print(f"  Plot saved → {OUTPUT_PLOT}")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()