"""
Model evaluation — metrics, comparison tables, complexity analysis, and
McNemar's statistical test.
Author: Kartik
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from scipy.stats import chi2

import config


# ──────────────────────────────────────────────────────────────
# Single-model evaluation
# ──────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name="model"):
    y_prob = model.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0)
    y_pred = (y_prob > 0.5).astype(int).flatten()
    y_prob = y_prob.flatten()

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall":    recall_score(y_test, y_pred, average="weighted"),
        "f1":        f1_score(y_test, y_pred, average="weighted"),
        "auc_roc":   roc_auc_score(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=["Negative", "Positive"])

    print(f"\n--- {model_name} ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"\n{report}")

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# ──────────────────────────────────────────────────────────────
# Evaluate all models stored in the results dict
# ──────────────────────────────────────────────────────────────

def evaluate_all_models(results, X_test, y_test):
    evals = {}
    for name, r in results.items():
        ev = evaluate_model(r["model"], X_test, y_test, name)
        evals[name] = {
            **ev,
            "train_time": r["train_time"],
            "epochs_trained": len(r["history"].history["loss"]),
        }
    return evals


# ──────────────────────────────────────────────────────────────
# Comparison table
# ──────────────────────────────────────────────────────────────

def create_comparison_table(evals):
    rows = []
    for name, ev in evals.items():
        m = ev["metrics"]
        rows.append({
            "Model": name,
            "Accuracy":  round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"], 4),
            "F1":        round(m["f1"], 4),
            "AUC-ROC":   round(m["auc_roc"], 4),
            "Train Time (s)": round(ev["train_time"], 2),
            "Epochs": ev["epochs_trained"],
        })

    df = pd.DataFrame(rows).sort_values("F1", ascending=False)
    print("\nComparative Results")
    print(df.to_string(index=False))
    return df


# ──────────────────────────────────────────────────────────────
# Model-complexity analysis
# ──────────────────────────────────────────────────────────────

def analyze_complexity(results):
    rows = []
    for name, r in results.items():
        model = r["model"]
        total = model.count_params()
        trainable = int(np.sum([
            tf.keras.backend.count_params(w) for w in model.trainable_weights
        ]))
        rows.append({
            "Model": name,
            "Total Params": total,
            "Trainable Params": trainable,
            "Non-trainable Params": total - trainable,
            "Train Time (s)": round(r["train_time"], 2),
        })

    df = pd.DataFrame(rows)
    print("\nModel Complexity")
    print(df.to_string(index=False))
    return df


# ──────────────────────────────────────────────────────────────
# McNemar's test (proposed vs each baseline)
# ──────────────────────────────────────────────────────────────

def statistical_test(evals, y_test, proposed_name=config.PROPOSED_MODEL):
    """McNemar's test between the proposed model and every baseline."""
    if proposed_name not in evals:
        print(f"Proposed model '{proposed_name}' not found in evaluations.")
        return {}

    y_pred_proposed = evals[proposed_name]["y_pred"]
    results = {}

    for name, ev in evals.items():
        if name == proposed_name:
            continue

        y_pred_other = ev["y_pred"]
        correct_p = (y_pred_proposed == y_test)
        correct_o = (y_pred_other == y_test)

        # b = proposed right & other wrong, c = proposed wrong & other right
        b = int(np.sum(correct_p & ~correct_o))
        c = int(np.sum(~correct_p & correct_o))

        if b + c == 0:
            stat, pval = 0.0, 1.0
        else:
            stat = (abs(b - c) - 1) ** 2 / (b + c)
            pval = float(1 - chi2.cdf(stat, df=1))

        sig = pval < 0.05
        results[name] = {
            "b": b, "c": c, "statistic": round(stat, 4),
            "p_value": round(pval, 6), "significant": sig,
        }
        tag = "*" if sig else ""
        print(f"  {proposed_name} vs {name}: stat={stat:.4f} p={pval:.6f} {tag}")

    return results


# ──────────────────────────────────────────────────────────────
# Save everything
# ──────────────────────────────────────────────────────────────

def save_evaluation_results(evals, comparison_df, complexity_df,
                            stats=None):
    comparison_df.to_csv(
        os.path.join(config.RESULTS_DIR, "model_comparison.csv"), index=False)
    complexity_df.to_csv(
        os.path.join(config.RESULTS_DIR, "model_complexity.csv"), index=False)

    serializable = {}
    for name, ev in evals.items():
        serializable[name] = {
            "metrics": ev["metrics"],
            "confusion_matrix": ev["confusion_matrix"].tolist(),
            "train_time": ev["train_time"],
            "epochs_trained": ev["epochs_trained"],
        }
    with open(os.path.join(config.RESULTS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    if stats:
        with open(os.path.join(config.RESULTS_DIR, "statistical_tests.json"), "w") as f:
            json.dump(stats, f, indent=2)

    print(f"Evaluation artefacts saved to {config.RESULTS_DIR}/")
