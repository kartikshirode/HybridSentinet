"""
Visualization helpers for training curves, confusion matrices, ROC,
model comparisons, word-clouds, etc.
Author: Kartik
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

import config

sns.set_style("whitegrid")


def _save(fig, name, dpi=150):
    path = os.path.join(config.FIGURES_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {path}")

def plot_training_curves(results):
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (name, r) in enumerate(results.items()):
        h = r["history"].history
        axes[i, 0].plot(h["accuracy"], label="train")
        axes[i, 0].plot(h["val_accuracy"], label="val")
        axes[i, 0].set_title(f"{name} — Accuracy")
        axes[i, 0].legend()

        axes[i, 1].plot(h["loss"], label="train")
        axes[i, 1].plot(h["val_loss"], label="val")
        axes[i, 1].set_title(f"{name} — Loss")
        axes[i, 1].legend()

    fig.suptitle("Training Curves", fontsize=16, y=1.01)
    fig.tight_layout()
    _save(fig, "training_curves.png")

def plot_confusion_matrices(evals):
    n = len(evals)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for ax, (name, ev) in zip(axes, evals.items()):
        sns.heatmap(ev["confusion_matrix"], annot=True, fmt="d",
                    cmap="Blues", xticklabels=["Neg", "Pos"],
                    yticklabels=["Neg", "Pos"], ax=ax)
        ax.set_title(name)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices", fontsize=16)
    fig.tight_layout()
    _save(fig, "confusion_matrices.png")


def plot_roc_curves(evals, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, ev in evals.items():
        fpr, tpr, _ = roc_curve(y_test, ev["y_prob"])
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc(fpr, tpr):.3f})')

    ax.plot([0, 1], [0, 1], "k--", alpha=.4)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC Curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "roc_curves.png")


def plot_metric_comparison(evals):
    metrics = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    names = list(evals.keys())
    data = {m: [evals[n]["metrics"][m] for n in names] for m in metrics}

    x = np.arange(len(names))
    w = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, m in enumerate(metrics):
        ax.bar(x + i * w, data[m], w, label=m.upper())

    ax.set_xticks(x + w * 2)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Metric Comparison")
    ax.legend()
    fig.tight_layout()
    _save(fig, "metric_comparison.png")


def plot_training_time(results):
    names = list(results.keys())
    times = [results[n]["train_time"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, times, color=sns.color_palette("viridis", len(names)))
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{t:.1f}s", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Seconds")
    ax.set_title("Training Time")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    _save(fig, "training_time.png")


def plot_model_complexity(complexity_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.barh(complexity_df["Model"], complexity_df["Trainable Params"],
             color="steelblue")
    ax1.set_xlabel("Trainable Parameters")
    ax1.set_title("Parameter Count")

    ax2.scatter(complexity_df["Trainable Params"],
                complexity_df["Train Time (s)"], s=100, c="coral")
    for _, row in complexity_df.iterrows():
        ax2.annotate(row["Model"],
                     (row["Trainable Params"], row["Train Time (s)"]),
                     fontsize=8, ha="left")
    ax2.set_xlabel("Trainable Params")
    ax2.set_ylabel("Train Time (s)")
    ax2.set_title("Complexity vs Training Time")

    fig.tight_layout()
    _save(fig, "model_complexity.png")



def plot_learning_rate_schedule(results):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, r in results.items():
        lr = r["history"].history.get("lr")
        if lr:
            ax.plot(lr, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    fig.tight_layout()
    _save(fig, "learning_rate_schedule.png")




def plot_error_analysis(evals, y_test, proposed=config.PROPOSED_MODEL):
    if proposed not in evals:
        return
    ev = evals[proposed]
    preds = ev["y_pred"]

    fp = np.where((preds == 1) & (y_test == 0))[0]
    fn = np.where((preds == 0) & (y_test == 1))[0]

    # confidence distribution for FP/FN
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    if len(fp):
        ax1.hist(ev["y_prob"][fp], bins=20, color="salmon", edgecolor="black")
    ax1.set_title(f"False Positives (n={len(fp)})")
    ax1.set_xlabel("P(Positive)")

    if len(fn):
        ax2.hist(ev["y_prob"][fn], bins=20, color="skyblue", edgecolor="black")
    ax2.set_title(f"False Negatives (n={len(fn)})")
    ax2.set_xlabel("P(Positive)")

    fig.suptitle(f"Error Analysis — {proposed}", fontsize=14)
    fig.tight_layout()
    _save(fig, "error_analysis.png")




def plot_prediction_distribution(evals):
    n = len(evals)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, ev) in zip(axes, evals.items()):
        ax.hist(ev["y_prob"], bins=50, edgecolor="black", alpha=.7)
        ax.axvline(0.5, color="red", ls="--")
        ax.set_title(name)
        ax.set_xlabel("P(Positive)")

    fig.suptitle("Prediction Distributions", fontsize=14)
    fig.tight_layout()
    _save(fig, "prediction_distribution.png")


def generate_all_visualizations(results, evals, y_test,
                                complexity_df=None):
    print("\nGenerating visualizations")
    plot_training_curves(results)
    plot_confusion_matrices(evals)
    plot_roc_curves(evals, y_test)
    plot_metric_comparison(evals)
    plot_training_time(results)
    if complexity_df is not None:
        plot_model_complexity(complexity_df)
    plot_learning_rate_schedule(results)
    plot_error_analysis(evals, y_test)
    plot_prediction_distribution(evals)
    print("All visualizations saved.")
