"""
FraudGuard AI - Performance Report Generator

Generates model evaluation visualizations using the saved
V2 and V3 evaluation reports.

No model retraining or original transaction dataset is required.

Usage:
    python generate_performance_report.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Use a non-interactive backend for local and CI execution.
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. Project paths and visualization settings
# ============================================================

ROOT = Path(__file__).resolve().parent

V2_REPORTS = ROOT / "reports"
V3_REPORTS = ROOT / "reports_v3"

OUTPUT = ROOT / "assets" / "performance"

OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563EB"
GREEN = "#059669"
RED = "#DC2626"
ORANGE = "#D97706"
DARK = "#0F172A"
GRAY = "#64748B"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelcolor": DARK,
    "axes.edgecolor": GRID,
    "text.color": DARK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


# ============================================================
# 2. Helper functions
# ============================================================

def load_json(path):
    """Read a saved JSON evaluation report."""

    if not path.exists():
        raise FileNotFoundError(f"Missing report: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    """Read a saved CSV evaluation report."""

    if not path.exists():
        raise FileNotFoundError(f"Missing report: {path}")

    return pd.read_csv(path)


def save_chart(fig, filename):
    """Save a chart and release its memory."""

    path = OUTPUT / filename

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[OK] {filename}")


def annotate_bars(ax, bars, decimals=2):
    """Display numerical values above vertical bars."""

    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{height:.{decimals}f}",
            (
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10
        )


def validate_metrics(metrics):
    """Check that required metrics exist and are valid."""

    required = [
        "test_average_precision",
        "test_roc_auc",
        "test_precision",
        "test_recall",
        "test_f1",
        "confusion_matrix",
        "split_sizes",
        "threshold"
    ]

    for key in required:
        if key not in metrics:
            raise ValueError(f"Missing metric: {key}")

    for key in required[:5]:
        value = float(metrics[key])

        if not 0 <= value <= 1:
            raise ValueError(f"Invalid metric: {key}")

    matrix = np.asarray(metrics["confusion_matrix"])

    if matrix.shape != (2, 2):
        raise ValueError("Confusion matrix must be 2 x 2.")

    if np.any(matrix < 0):
        raise ValueError("Negative confusion matrix count.")

    if matrix.sum() != metrics["split_sizes"][-1]:
        raise ValueError(
            "Confusion matrix total does not match test size."
        )


# ============================================================
# 3. Model performance comparison
# ============================================================

def plot_model_comparison(v2, v3):

    metrics = {
        "Average\nPrecision": "test_average_precision",
        "ROC-AUC": "test_roc_auc",
        "Precision": "test_precision",
        "Recall": "test_recall",
        "F1-score": "test_f1"
    }

    labels = list(metrics.keys())

    values_v2 = [
        v2[key] * 100 for key in metrics.values()
    ]

    values_v3 = [
        v3[key] * 100 for key in metrics.values()
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(11, 6))

    bars_v2 = ax.bar(
        x - width / 2,
        values_v2,
        width,
        label="V2 Baseline",
        color=BLUE
    )

    bars_v3 = ax.bar(
        x + width / 2,
        values_v3,
        width,
        label="V3 Calibrated",
        color=GREEN
    )

    annotate_bars(ax, bars_v2, 1)
    annotate_bars(ax, bars_v3, 1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")

    ax.set_title("FraudGuard AI - Model Performance")

    ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=2,
    frameon=False
)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "model_comparison.png")


# ============================================================
# 4. Confusion matrices
# ============================================================

def plot_confusion_matrices(v2, v3):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = [
        ("V2 Baseline Ensemble", v2),
        ("V3 Calibrated Ensemble", v3)
    ]

    for ax, (title, metrics) in zip(axes, models):

        matrix = np.asarray(
            metrics["confusion_matrix"]
        )

        # Normalize each row to make minority-class
        # performance visible despite class imbalance.
        normalized = matrix / matrix.sum(
            axis=1,
            keepdims=True
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(2):
            for j in range(2):

                value = matrix[i, j]
                percentage = normalized[i, j] * 100

                color = (
                    "white"
                    if normalized[i, j] > 0.5
                    else DARK
                )

                ax.text(
                    j,
                    i,
                    f"{value:,}\n({percentage:.2f}%)",
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color=color
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Legitimate", "Fraud"])
        ax.set_yticklabels(["Legitimate", "Fraud"])

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(title)

    fig.suptitle(
        "Test Set Confusion Matrices",
        fontsize=17,
        fontweight="bold"
    )

    save_chart(fig, "confusion_matrices.png")


# ============================================================
# 5. Classification error comparison
# ============================================================

def plot_error_comparison(v2, v3):

    _, fp2, fn2, _ = np.asarray(
        v2["confusion_matrix"]
    ).ravel()

    _, fp3, fn3, _ = np.asarray(
        v3["confusion_matrix"]
    ).ravel()

    labels = ["False Positives", "False Negatives"]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(9, 5))

    bars_v2 = ax.bar(
        x - width / 2,
        [fp2, fn2],
        width,
        color=BLUE,
        label="V2 Baseline"
    )

    bars_v3 = ax.bar(
        x + width / 2,
        [fp3, fn3],
        width,
        color=GREEN,
        label="V3 Calibrated"
    )

    annotate_bars(ax, bars_v2, 0)
    annotate_bars(ax, bars_v3, 0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Number of transactions")
    ax.set_title("Classification Error Comparison")

    ax.set_ylim(
        0,
        max(fp2, fp3, fn2, fn3) * 1.25
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "error_comparison.png")


# ============================================================
# 6. Business cost comparison
# ============================================================

def plot_cost_comparison(v2, v3):

    _, fp2, fn2, _ = np.asarray(
        v2["confusion_matrix"]
    ).ravel()

    _, fp3, fn3, _ = np.asarray(
        v3["confusion_matrix"]
    ).ravel()

    # False-positive cost is fixed at one cost unit.
    fp_cost = 1

    fn_costs = np.linspace(0, 20, 201)

    cost_v2 = fp2 * fp_cost + fn2 * fn_costs
    cost_v3 = fp3 * fp_cost + fn3 * fn_costs

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        fn_costs,
        cost_v2,
        color=BLUE,
        linewidth=2.5,
        label="V2 Baseline"
    )

    ax.plot(
        fn_costs,
        cost_v3,
        color=GREEN,
        linewidth=2.5,
        label="V3 Calibrated"
    )

    # Calculate the point where both models have equal cost.
    if fn2 != fn3:

        break_even = (
            (fp2 - fp3) * fp_cost
            / (fn3 - fn2)
        )

        if 0 <= break_even <= 20:

            ax.axvline(
                break_even,
                color=ORANGE,
                linestyle="--",
                label=f"Break-even ratio: {break_even:.2f}"
            )

    ax.set_xlabel("False-negative cost (cost units)")
    ax.set_ylabel("Total classification cost (cost units)")

    ax.set_title(
        "Illustrative Business Cost Analysis\n"
        "False-positive cost = 1; fixed decision thresholds"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_chart(fig, "cost_comparison.png")


# ============================================================
# 7. Model improvement summary
# ============================================================

def plot_improvement_summary(v2, v3):

    metrics = [
        ("Average Precision", "test_average_precision"),
        ("ROC-AUC", "test_roc_auc"),
        ("Precision", "test_precision"),
        ("Recall", "test_recall"),
        ("F1-score", "test_f1")
    ]

    labels = [name for name, _ in metrics]

    changes = [
        (v3[key] - v2[key]) * 100
        for _, key in metrics
    ]

    colors = [
        GREEN if change >= 0 else RED
        for change in changes
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        labels,
        changes,
        color=colors
    )

    ax.axvline(0, color=GRAY, linewidth=1)

    for bar, change in zip(bars, changes):

        ax.annotate(
            f"{change:+.2f} pp",
            (
                change,
                bar.get_y() + bar.get_height() / 2
            ),
            xytext=(6 if change >= 0 else -6, 0),
            textcoords="offset points",
            ha="left" if change >= 0 else "right",
            va="center",
            fontweight="bold"
        )

    ax.set_xlim(
        min(changes) - 4,
        max(changes) + 4
    )

    ax.set_xlabel("Change in percentage points (V3 - V2)")
    ax.set_title("Model Performance Changes")

    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "improvement_summary.png")


# ============================================================
# 8. Global feature importance
# ============================================================

def plot_feature_importance():

    df = load_csv(
        V3_REPORTS / "global_importance.csv"
    )

    # Select the 15 largest importance magnitudes,
    # retaining both positive and negative values.
    df = (
        df.assign(magnitude=df["importance"].abs())
        .nlargest(15, "magnitude")
        .sort_values("importance")
    )

    colors = [
        BLUE if value >= 0 else RED
        for value in df["importance"]
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        df["feature"],
        df["importance"],
        color=colors
    )

    ax.axvline(0, color=GRAY, linewidth=1)

    ax.set_xlabel("Permutation importance")
    ax.set_title(
    "V3 - Global Feature Importance\n"
    "Top 15 Features by Absolute Permutation Importance"
)

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "feature_importance.png")


# ============================================================
# 9. Probability calibration comparison
# ============================================================

def plot_calibration_comparison():

    df = load_csv(
        V3_REPORTS / "validation_comparison.csv"
    ).set_index("model")

    before = df.loc["Weighted voting", "brier"]

    after = df.loc[
        "Calibrated weighted voting",
        "brier"
    ]

    reduction = (before - after) / before * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Before calibration", "After calibration"],
        [before, after],
        color=[BLUE, GREEN],
        width=0.5
    )

    annotate_bars(ax, bars, 6)

    ax.set_ylim(0, max(before, after) * 1.3)

    ax.set_ylabel("Validation Brier score (lower is better)")

    ax.set_title(
        "Probability Calibration\n"
        f"Brier score reduction: {reduction:.2f}%"
    )

    ax.ticklabel_format(
        axis="y",
        style="plain"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "calibration_comparison.png")


# ============================================================
# 10. Validation model comparison
# ============================================================

def plot_validation_comparison():

    v2 = load_csv(
        V2_REPORTS / "validation_comparison.csv"
    )

    v3 = load_csv(
        V3_REPORTS / "validation_comparison.csv"
    )

    v2["version"] = "V2"
    v3["version"] = "V3"

    df = pd.concat(
        [v2, v3],
        ignore_index=True
    )

    df["label"] = (
        df["version"] + " - " + df["model"]
    )

    df = df.sort_values("validation_ap")

    colors = [
        BLUE if version == "V2" else GREEN
        for version in df["version"]
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        df["label"],
        df["validation_ap"],
        color=colors
    )

    for bar, value in zip(
        bars,
        df["validation_ap"]
    ):

        ax.annotate(
            f"{value:.4f}",
            (
                value,
                bar.get_y() + bar.get_height() / 2
            ),
            xytext=(5, 0),
            textcoords="offset points",
            va="center"
        )

    ax.set_xlim(0, 1.05)

    ax.set_xlabel("Validation Average Precision")
    ax.set_title("Validation Model Selection")

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "validation_comparison.png")


# ============================================================
# 11. Cross-validation performance
# ============================================================

def plot_cross_validation():

    df = load_csv(
        V3_REPORTS / "cv_comparison.csv"
    )

    model_names = {
        "rf": "Random Forest",
        "xgb": "XGBoost",
        "lgb": "LightGBM"
    }

    labels = df["model"].map(model_names)

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        labels,
        df["cv_ap"],
        yerr=df["cv_std"],
        capsize=7,
        color=[BLUE, ORANGE, GREEN],
        width=0.5
    )

    for bar, mean, std in zip(
        bars,
        df["cv_ap"],
        df["cv_std"]
    ):

        ax.annotate(
            f"{mean:.4f}",
            (
                bar.get_x() + bar.get_width() / 2,
                mean + std
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center"
        )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Mean Average Precision")

    ax.set_title(
        "V3 - Cross-Validation Performance\n"
        "Error bars represent one standard deviation"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "cross_validation.png")


# ============================================================
# 12. Test set class distribution
# ============================================================

def plot_class_distribution(v2):

    tn, fp, fn, tp = np.asarray(
        v2["confusion_matrix"]
    ).ravel()

    counts = [tn + fp, fn + tp]
    total = sum(counts)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Legitimate", "Fraud"],
        counts,
        color=[BLUE, RED],
        width=0.5
    )

    ax.set_yscale("log")

    for bar, count in zip(bars, counts):

        percentage = count / total * 100

        ax.annotate(
            f"{count:,}\n({percentage:.3f}%)",
            (
                bar.get_x() + bar.get_width() / 2,
                count
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    ax.set_ylim(1, max(counts) * 5)

    ax.set_ylabel("Number of transactions (log scale)")
    ax.set_title("Test Set Class Imbalance")

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_chart(fig, "class_distribution.png")


# ============================================================
# 13. Main execution
# ============================================================

def main():

    print("=" * 60)
    print("FraudGuard AI - Performance Report Generator")
    print("=" * 60)

    v2 = load_json(
        V2_REPORTS / "test_metrics.json"
    )

    v3 = load_json(
        V3_REPORTS / "test_metrics.json"
    )

    validate_metrics(v2)
    validate_metrics(v3)

    if v2["split_sizes"] != v3["split_sizes"]:
        raise ValueError(
            "V2 and V3 report different dataset split sizes."
        )

    # Confirm both reports contain identical test class totals.
    counts_v2 = np.asarray(
        v2["confusion_matrix"]
    ).sum(axis=1)

    counts_v3 = np.asarray(
        v3["confusion_matrix"]
    ).sum(axis=1)

    if not np.array_equal(counts_v2, counts_v3):
        raise ValueError(
            "V2 and V3 test class totals do not match."
        )

    print("\nEvaluation reports validated.")
    print("\nGenerating visualizations...\n")

    plot_model_comparison(v2, v3)
    plot_confusion_matrices(v2, v3)
    plot_error_comparison(v2, v3)
    plot_cost_comparison(v2, v3)
    plot_improvement_summary(v2, v3)
    plot_feature_importance()
    plot_calibration_comparison()
    plot_validation_comparison()
    plot_cross_validation()
    plot_class_distribution(v2)

    print("\n" + "=" * 60)
    print("All 10 performance charts generated successfully.")
    print(f"Output directory: {OUTPUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()