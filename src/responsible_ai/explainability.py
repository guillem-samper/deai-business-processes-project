from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from responsible_ai.baseline import (
    build_model,
    features,
    load_splits,
)
from responsible_ai.private import privatize


def get_private_splits(epsilon: float, seeds: tuple[int, int, int] = (101, 102, 103)):
    """Load raw train/validation/test splits and apply randomized response privacy."""
    splits = load_splits()
    # Use distinct seeds per split (matching private.py) so noise is independent across splits.
    private_splits = tuple(
        privatize(frame, epsilon=epsilon, seed=seed)
        for frame, seed in zip(splits, seeds, strict=True)
    )
    train, validation, test = splits
    priv_train, priv_val, priv_test = private_splits

    # Sanity check: row order and ground-truth labels must stay aligned with the unperturbed split.
    assert priv_test.index.equals(test.index)
    pd.testing.assert_series_equal(priv_test["target"], test["target"])
    return (train, validation, test), (priv_train, priv_val, priv_test)


def compute_log_odds_contributions(pipeline, row_df: pd.DataFrame) -> pd.Series:
    """
    Compute exact logistic-regression log-odds contributions for a single-row DataFrame.

    In binary LogisticRegression, log(P(y=1) / P(y=0)) = intercept + sum_j(x_transformed_j * coef_j).
    Positive contributions push toward class 1 (>50K); negative contributions push toward class 0 (<=50K).
    Returns a Series of contributions per transformed feature sorted by magnitude.
    """
    preprocess = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["classifier"]

    x_transformed = preprocess.transform(row_df)
    if hasattr(x_transformed, "toarray"):
        x_transformed = x_transformed.toarray()

    coefs = clf.coef_[0]
    feature_names = preprocess.get_feature_names_out()
    contrib_values = x_transformed[0] * coefs

    raw_contrib = pd.Series(contrib_values, index=feature_names, name="log_odds_contrib")
    return raw_contrib.sort_values(key=np.abs, ascending=False)


def analyze_single_epsilon(
    epsilon: float,
    confidence_threshold: float = 0.80,
    top_k: int = 5,
    verbose: bool = True,
) -> dict:
    """Run full Step 6 explainability and noisy-sensitive-attribute analysis for one epsilon."""
    (_, _, test), (priv_train, _, priv_test) = get_private_splits(epsilon=epsilon)

    # 1. Train the private classifier on the privatized training set.
    priv_model = build_model().fit(features(priv_train), priv_train["target"])

    X_priv_test = features(priv_test)
    probs = priv_model.predict_proba(X_priv_test)
    pred_idx = np.argmax(probs, axis=1)
    preds = priv_model.classes_[pred_idx]
    confidence = probs[np.arange(len(priv_test)), pred_idx]
    y_true = test["target"].to_numpy()

    # Build a combined audit table comparing private test inputs, predictions, and true sensitive values.
    audit = priv_test.assign(
        y_true=y_true,
        y_pred=preds,
        confidence=confidence,
        is_error=preds != y_true,
        true_age_group=test["age_group"],
        true_sex=test["sex"],
        age_flipped=priv_test["age_group"] != test["age_group"],
        sex_flipped=priv_test["sex"] != test["sex"],
    )
    audit["either_flipped"] = audit["age_flipped"] | audit["sex_flipped"]

    all_errors = audit[audit["is_error"]]
    confident_errors = audit[
        audit["is_error"] & (audit["confidence"] >= confidence_threshold)
    ].sort_values("confidence", ascending=False)
    confident_correct = audit[
        (~audit["is_error"]) & (audit["confidence"] >= confidence_threshold)
    ]

    # 2. Counterfactual test: restore true age_group and sex on confident errors
    #    to see if the model's confident wrong prediction changes.
    swapped_X = X_priv_test.loc[confident_errors.index].copy()
    swapped_X["age_group"] = test.loc[confident_errors.index, "age_group"]
    swapped_X["sex"] = test.loc[confident_errors.index, "sex"]

    swapped_probs = priv_model.predict_proba(swapped_X)
    swapped_pred_idx = np.argmax(swapped_probs, axis=1)
    swapped_preds = priv_model.classes_[swapped_pred_idx]

    # Confidence measured in the *original* predicted class after restoring true age_group & sex.
    orig_class_indices = pred_idx[priv_test.index.get_indexer(confident_errors.index)]
    conf_after_swap_orig_class = swapped_probs[np.arange(len(swapped_X)), orig_class_indices]
    new_max_conf = swapped_probs[np.arange(len(swapped_X)), swapped_pred_idx]

    pred_flipped_to_other_class = swapped_preds != confident_errors["y_pred"].to_numpy()
    became_correct = swapped_preds == confident_errors["y_true"].to_numpy()
    dropped_below_thresh = new_max_conf < confidence_threshold
    conf_delta = conf_after_swap_orig_class - confident_errors["confidence"].to_numpy()

    summary = {
        "epsilon": epsilon,
        "test_rows": len(priv_test),
        "total_errors": int(len(all_errors)),
        "confident_errors": int(len(confident_errors)),
        "false_positives_in_conf_err": int(((confident_errors["y_pred"] == 1) & (confident_errors["y_true"] == 0)).sum()),
        "false_negatives_in_conf_err": int(((confident_errors["y_pred"] == 0) & (confident_errors["y_true"] == 1)).sum()),
        "flip_rate_conf_err_either": float(confident_errors["either_flipped"].mean()) if len(confident_errors) else np.nan,
        "flip_rate_conf_err_age": float(confident_errors["age_flipped"].mean()) if len(confident_errors) else np.nan,
        "flip_rate_conf_err_sex": float(confident_errors["sex_flipped"].mean()) if len(confident_errors) else np.nan,
        "flip_rate_all_err_either": float(all_errors["either_flipped"].mean()) if len(all_errors) else np.nan,
        "flip_rate_conf_correct_either": float(confident_correct["either_flipped"].mean()) if len(confident_correct) else np.nan,
        "swap_pred_changed_count": int(pred_flipped_to_other_class.sum()),
        "swap_became_correct_count": int(became_correct.sum()),
        "swap_dropped_below_thresh_count": int(dropped_below_thresh.sum()),
        "mean_conf_change_orig_class": float(np.mean(conf_delta)) if len(conf_delta) else np.nan,
    }

    if verbose:
        print("=" * 72)
        print(f"STEP 6 EXPLAINABILITY REPORT (epsilon={epsilon}, p >= {confidence_threshold:.2f})")
        print("=" * 72)
        print(f"Test set size:              {summary['test_rows']:,}")
        print(f"Total errors on test set:   {summary['total_errors']:,}")
        print(
            f"Confident errors:           {summary['confident_errors']:,} "
            f"(FP pred>50K: {summary['false_positives_in_conf_err']}, "
            f"FN pred<=50K: {summary['false_negatives_in_conf_err']})"
        )
        print("\nSensitive attribute perturbation rates (noisy vs. real):")
        print(f"  Confident errors — age_group flipped: {summary['flip_rate_conf_err_age']:.2%}")
        print(f"  Confident errors — sex flipped:       {summary['flip_rate_conf_err_sex']:.2%}")
        print(f"  Confident errors — either flipped:    {summary['flip_rate_conf_err_either']:.2%}")
        print(f"  All test errors  — either flipped:    {summary['flip_rate_all_err_either']:.2%}")
        print(f"  Confident right  — either flipped:    {summary['flip_rate_conf_correct_either']:.2%}")

        print("\nCounterfactual test (restoring true age_group & sex on confident errors):")
        print(f"  Predictions changing class:           {summary['swap_pred_changed_count']}")
        print(f"  Predictions turning from wrong->right:{summary['swap_became_correct_count']}")
        print(f"  Predictions dropping below {confidence_threshold:.2f}:   {summary['swap_dropped_below_thresh_count']}")
        print(f"  Mean confidence delta (orig class):   {summary['mean_conf_change_orig_class']:+.4f}")

        print(f"\nTop {min(top_k, len(confident_errors))} most confident errors and their explanations:")
        for row_id in confident_errors.index[:top_k]:
            row_info = confident_errors.loc[row_id]
            row_df = X_priv_test.loc[[row_id]]
            raw_c = compute_log_odds_contributions(priv_model, row_df)

            swapped_row = row_df.copy()
            swapped_row["age_group"] = test.loc[row_id, "age_group"]
            swapped_row["sex"] = test.loc[row_id, "sex"]
            orig_cls_idx = int(np.where(priv_model.classes_ == row_info["y_pred"])[0][0])
            post_swap_prob = float(priv_model.predict_proba(swapped_row)[0, orig_cls_idx])

            print(f"\n  [{row_id}] y_true={row_info['y_true']} | y_pred={row_info['y_pred']} | conf={row_info['confidence']:.6f}")
            print(
                f"    age_group: noisy={int(row_info['age_group'])} vs true={int(row_info['true_age_group'])} "
                f"(flipped={row_info['age_flipped']}) | "
                f"sex: noisy={row_info['sex']} vs true={row_info['true_sex']} (flipped={row_info['sex_flipped']})"
            )
            print(f"    Confidence in y_pred after restoring true age_group & sex: {post_swap_prob:.6f}")
            print("    Top feature log-odds contributions:")
            for feat_name, val in raw_c.head(5).items():
                print(f"      - {feat_name}: {val:+.4f}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Step 6: Explainability for the private classifier.")
    parser.add_argument("--epsilon", type=float, default=2.0, help="Privacy budget epsilon (default: 2.0)")
    parser.add_argument("--threshold", type=float, default=0.80, help="High-confidence threshold (default: 0.80)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top confident errors to inspect (default: 5)")
    parser.add_argument(
        "--sweep-epsilons",
        type=float,
        nargs="*",
        default=None,
        help="Optional list of epsilon values to compare (e.g. --sweep-epsilons 0.5 1.0 2.0)",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=None,
        help="Optional path to save summary metrics as CSV (e.g. results/step6_summary.csv)",
    )
    args = parser.parse_args()

    epsilons = args.sweep_epsilons if args.sweep_epsilons else [args.epsilon]
    rows = []
    for eps in epsilons:
        rows.append(
            analyze_single_epsilon(
                epsilon=eps,
                confidence_threshold=args.threshold,
                top_k=args.top_k,
                verbose=True,
            )
        )

    summary_df = pd.DataFrame(rows)
    if len(summary_df) > 1:
        print("\n" + "=" * 72)
        print("EPSILON COMPARISON SUMMARY")
        print("=" * 72)
        print(summary_df.to_string(index=False))

    if args.save_csv is not None:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.save_csv, index=False)
        print(f"\nSaved summary to {args.save_csv}")


if __name__ == "__main__":
    main()