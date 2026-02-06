"""
Case-study module — qualitative analysis, preprocessing impact,
error deep-dive, and research narrative generation.
Author: Kartik
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import config

PROBLEM_STATEMENT = """
CASE STUDY: Sentiment Analysis of Movie Reviews using HybridSentinet

Modern online platforms generate enormous volumes of user-generated text.
Automated sentiment classification helps businesses monitor brand perception
and enables recommendation systems.  Traditional models often focus on either
local patterns (CNNs) or sequential dependencies (RNNs) in isolation, missing
the complementary information available in hybrid architectures.

HybridSentinet addresses this gap with a unified pipeline:
  Multi-scale CNN  ->  Bidirectional LSTM  ->  Multi-Head Self-Attention
This combination captures n-gram features, long-range context, and
attention-weighted salience in a single pass.

Dataset : IMDB Movie Reviews (50 000 reviews, binary sentiment)
Task    : Binary classification — positive vs negative
""".strip()

MODEL_SELECTION_RATIONALE = """
MODEL SELECTION RATIONALE

1. Simple LSTM          — sequential baseline with a single recurrent layer.
2. Bidirectional LSTM   — captures forward + backward context.
3. TextCNN             — parallel convolutions for n-gram feature extraction.
4. CNN-LSTM            — local features fed into temporal modelling.
5. CNN-BiLSTM          — same idea but bidirectional.
6. HybridSentinet      — adds multi-head self-attention on top of CNN-BiLSTM,
                          plus dual pooling (avg + max) for richer aggregation.

Why attention matters:
  Self-attention lets the network dynamically weight which hidden states are
  most informative for the classification decision, reducing reliance on the
  final hidden state alone.
""".strip()


def _save_fig(fig, name):
    path = os.path.join(config.FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_preprocessing_impact(model, X_test, y_test):
    """Compare model confidence on different review-length buckets."""
    lengths = np.array([np.count_nonzero(x) for x in X_test])
    probs = model.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    correct = ((probs > 0.5).astype(int) == y_test)

    buckets = {"short (≤100)": lengths <= 100,
               "medium (101-300)": (lengths > 100) & (lengths <= 300),
               "long (>300)": lengths > 300}

    print("\nAccuracy by review length:")
    bucket_acc = {}
    for label, mask in buckets.items():
        if mask.sum():
            acc = correct[mask].mean()
            bucket_acc[label] = float(acc)
            print(f"  {label}: {acc:.4f}  (n={mask.sum()})")

    # plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.hist(lengths, bins=40, color="steelblue", edgecolor="black")
    ax1.set_xlabel("Non-padding tokens")
    ax1.set_ylabel("Count")
    ax1.set_title("Review Length Distribution")

    if bucket_acc:
        ax2.bar(bucket_acc.keys(), bucket_acc.values(), color="coral")
        ax2.set_ylabel("Accuracy")
        ax2.set_ylim(0.7, 1.0)
        ax2.set_title("Accuracy by Length Bucket")

    fig.tight_layout()
    _save_fig(fig, "preprocessing_impact.png")
    return bucket_acc


def generate_insights(evals):
    """Print a short textual summary of comparative results."""
    if not evals:
        return ""

    best = max(evals.items(), key=lambda kv: kv[1]["metrics"]["f1"])
    worst = min(evals.items(), key=lambda kv: kv[1]["metrics"]["f1"])

    lines = [
        "\n========== KEY INSIGHTS ==========",
        f"Best model  : {best[0]}  (F1={best[1]['metrics']['f1']:.4f})",
        f"Worst model : {worst[0]}  (F1={worst[1]['metrics']['f1']:.4f})",
    ]

    proposed = evals.get(config.PROPOSED_MODEL)
    if proposed:
        m = proposed["metrics"]
        lines.append(f"\nProposed ({config.PROPOSED_MODEL}):")
        lines.append(f"  Accuracy  = {m['accuracy']:.4f}")
        lines.append(f"  F1        = {m['f1']:.4f}")
        lines.append(f"  AUC-ROC   = {m['auc_roc']:.4f}")

        better = sum(1 for n, e in evals.items()
                     if n != config.PROPOSED_MODEL
                     and m["f1"] > e["metrics"]["f1"])
        total = len(evals) - 1
        lines.append(f"  Outperforms {better}/{total} baselines on F1")

    text = "\n".join(lines)
    print(text)
    return text


def error_analysis(model, X_test, y_test, top_n=10):
    """Identify highest-confidence misclassifications."""
    probs = model.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    preds = (probs > 0.5).astype(int)
    wrong = np.where(preds != y_test)[0]

    if len(wrong) == 0:
        print("No misclassifications found.")
        return []

    confidence = np.abs(probs[wrong] - 0.5)
    worst_idx = wrong[np.argsort(-confidence)[:top_n]]

    print(f"\nTop {top_n} highest-confidence errors:")
    errors = []
    for idx in worst_idx:
        errors.append({
            "index": int(idx),
            "true": int(y_test[idx]),
            "pred": int(preds[idx]),
            "prob": float(probs[idx]),
        })
        print(f"  idx={idx}  true={y_test[idx]}  pred={preds[idx]}  "
              f"prob={probs[idx]:.4f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(range(len(errors)),
            [e["prob"] for e in errors],
            color=["salmon" if e["true"] == 0 else "skyblue" for e in errors])
    ax.set_yticks(range(len(errors)))
    ax.set_yticklabels([f'idx {e["index"]}' for e in errors])
    ax.axvline(0.5, color="red", ls="--")
    ax.set_xlabel("P(Positive)")
    ax.set_title("Highest-Confidence Misclassifications")
    fig.tight_layout()
    _save_fig(fig, "error_analysis_detail.png")

    return errors


def run_case_study(model, X_test, y_test, evals):
    print("\n" + "=" * 60)
    print("CASE STUDY")
    print("=" * 60)
    print(PROBLEM_STATEMENT)
    print()
    print(MODEL_SELECTION_RATIONALE)

    insights = generate_insights(evals)

    if model is not None:
        bucket_acc = analyze_preprocessing_impact(model, X_test, y_test)
        errors = error_analysis(model, X_test, y_test)
    else:
        print("\nProposed model not available — skipping detailed analysis.")
        bucket_acc, errors = {}, []

    report = {
        "problem_statement": PROBLEM_STATEMENT,
        "rationale": MODEL_SELECTION_RATIONALE,
        "insights": insights,
        "length_analysis": bucket_acc,
        "top_errors": errors,
    }
    path = os.path.join(config.RESULTS_DIR, "case_study_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nCase-study report -> {path}")
    return report


if __name__ == "__main__":
    print(PROBLEM_STATEMENT)
