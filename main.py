"""
CLI entry-point for HybridSentinet.
Author: Kartik
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import config
from data_preprocessing import prepare_data
from train import set_seeds, train_all_models, cross_validate_model
from evaluate import (
    evaluate_all_models, create_comparison_table,
    analyze_complexity, statistical_test, save_evaluation_results,
)
from visualize import generate_all_visualizations
from case_study import run_case_study


def parse_args():
    p = argparse.ArgumentParser(description="HybridSentinet — Sentiment Analysis")
    p.add_argument("--quick", action="store_true",
                   help="Quick run with fewer epochs for testing")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override epoch count")
    p.add_argument("--models", nargs="+", default=None,
                   help="Train only specific models")
    p.add_argument("--skip-cv", action="store_true",
                   help="Skip cross-validation")
    p.add_argument("--no-viz", action="store_true",
                   help="Skip visualizations")
    return p.parse_args()


def main():
    args = parse_args()

    if args.quick:
        config.EPOCHS = 3
        config.MAX_VOCAB_SIZE = 5000
        config.MAX_SEQUENCE_LENGTH = 100
        print("[quick mode] epochs=3, vocab=5k, seqlen=100")
    if args.epochs:
        config.EPOCHS = args.epochs

    model_names = args.models or config.MODEL_NAMES

    # 1. seed
    set_seeds()

    # 2. data
    print("\n>>> Step 1/6 — Data preparation")
    data = prepare_data()
    X_tr   = data["X_train"]
    X_val  = data["X_val"]
    X_test = data["X_test"]
    y_tr   = data["y_train"]
    y_val  = data["y_val"]
    y_test = data["y_test"]
    vocab_size = config.MAX_VOCAB_SIZE

    # 3. train
    print("\n>>> Step 2/6 — Training")
    results = train_all_models(X_tr, y_tr, X_val, y_val,
                               vocab_size, model_names)

    # 4. evaluate
    print("\n>>> Step 3/6 — Evaluation")
    evals = evaluate_all_models(results, X_test, y_test)
    comp_df = create_comparison_table(evals)
    cplx_df = analyze_complexity(results)
    stats = statistical_test(evals, y_test)
    save_evaluation_results(evals, comp_df, cplx_df, stats)

    # 5. visualize
    if not args.no_viz:
        print("\n>>> Step 4/6 — Visualizations")
        generate_all_visualizations(results, evals, y_test, cplx_df)

    # 6. cross-validation
    if not args.skip_cv:
        print("\n>>> Step 5/6 — Cross-validation (proposed model)")
        import numpy as np
        X_all = np.concatenate([X_tr, X_val, X_test])
        y_all = np.concatenate([y_tr, y_val, y_test])
        cv = cross_validate_model(config.PROPOSED_MODEL, X_all, y_all,
                                  vocab_size=vocab_size)
        print(f"CV accuracy: {cv['mean_accuracy']:.4f} "
              f"(+/- {cv['std_accuracy']:.4f})")

    # 7. case study
    print("\n>>> Step 6/6 — Case study")
    proposed_model = results.get(config.PROPOSED_MODEL, {}).get("model")
    run_case_study(proposed_model, X_test, y_test, evals)

    print("\n" + "=" * 60)
    print("Pipeline complete.  Check results/ and figures/ for outputs.")
    print("=" * 60)


if __name__ == "__main__":
    main()
