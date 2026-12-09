from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import shap

from responsible_ai.baseline import build_model, features, load_splits
from responsible_ai.private import privatize


# ---------------------------------------------------------------------------
# Data and encoding
# ---------------------------------------------------------------------------

def get_private_splits(epsilon: float, seeds: tuple[int, int, int] = (101, 102, 103)):
    """Load raw train/validation/test splits and apply randomized response privacy."""
    splits = load_splits()
    private_splits = tuple(
        privatize(frame, epsilon=epsilon, seed=seed)
        for frame, seed in zip(splits, seeds, strict=True)
    )
    train, validation, test = splits
    priv_train, priv_val, priv_test = private_splits

    assert priv_test.index.equals(test.index)
    pd.testing.assert_series_equal(priv_test["target"], test["target"])
    return (train, validation, test), (priv_train, priv_val, priv_test)


def encode_features(preprocess, df: pd.DataFrame) -> np.ndarray:
    """Transform raw features with the fitted preprocessing step."""
    xt = preprocess.transform(features(df))
    return xt.toarray() if hasattr(xt, "toarray") else xt


def build_feature_groups(
    feat_cols: list[str], num_cols: list[str], enc_names: list[str]
) -> dict[str, list[int]]:
    """Map each original feature to its encoded column indices."""
    groups: dict[str, list[int]] = {}
    for feat in feat_cols:
        if feat in num_cols:
            groups[feat] = [k for k, n in enumerate(enc_names) if n == feat]
        else:
            groups[feat] = [
                k for k, n in enumerate(enc_names)
                if n.startswith(feat + "_") and n not in num_cols
            ]
    assert sorted(sum(groups.values(), [])) == list(range(len(enc_names))), (
        "Some encoded columns are not assigned to a feature"
    )
    return groups


# ---------------------------------------------------------------------------
# Fit model and compute SHAP values for one epsilon
# ---------------------------------------------------------------------------

def fit_and_explain(epsilon: float) -> dict:
    (_, _, test), (priv_train, _, priv_test) = get_private_splits(epsilon=epsilon)
    model = build_model().fit(features(priv_train), priv_train["target"])

    pre = model.named_steps["preprocess"]
    clf = model.named_steps["classifier"]
    enc_names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    feat_cols = list(features(priv_train).columns)
    num_cols = list(features(priv_train).select_dtypes("number").columns)
    groups = build_feature_groups(feat_cols, num_cols, enc_names)

    X_test_feat = features(priv_test)
    X_enc_train = encode_features(pre, priv_train)
    X_enc_test = encode_features(pre, priv_test)

    # SHAP with the full training set as background (no subsampling)
    masker = shap.maskers.Independent(X_enc_train, max_samples=len(X_enc_train))
    explainer = shap.LinearExplainer(clf, masker)
    sv_enc = explainer.shap_values(X_enc_test)
    base = float(np.mean(explainer.expected_value))

    # Additivity check: SHAP values plus base value must reproduce the model's raw output
    assert np.allclose(
        sv_enc.sum(axis=1) + base, clf.decision_function(X_enc_test), atol=1e-4
    ), "SHAP values do not add up to the model output"

    sv_grouped = np.column_stack([sv_enc[:, groups[f]].sum(axis=1) for f in feat_cols])

    proba = model.predict_proba(X_test_feat)
    pred = model.classes_[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    y_true = test["target"].to_numpy()

    age_flip = X_test_feat["age_group"].to_numpy() != test["age_group"].to_numpy()
    sex_flip = X_test_feat["sex"].to_numpy() != test["sex"].to_numpy()

    return {
        "epsilon": epsilon,
        "model": model,
        "test": test,
        "X_test_feat": X_test_feat,
        "enc_names": enc_names,
        "feat_cols": feat_cols,
        "sv_enc": sv_enc,
        "sv_grouped": sv_grouped,
        "base": base,
        "y_true": y_true,
        "pred": pred,
        "conf": conf,
        "age_flip": age_flip,
        "sex_flip": sex_flip,
    }


# ---------------------------------------------------------------------------
# Selection and counterfactual tests
# ---------------------------------------------------------------------------

def select_confident(res: dict, threshold: float):
    wrong = res["pred"] != res["y_true"]
    confident = res["conf"] >= threshold
    err_mask = wrong & confident
    correct_conf_mask = (~wrong) & confident
    err_pos = np.where(err_mask)[0]
    order = err_pos[np.argsort(-res["conf"][err_pos])]
    return err_mask, correct_conf_mask, err_pos, order


def counterfactual(res: dict, pos: np.ndarray, restore: str) -> dict:
    """Restore real Age and/or Sex on the given rows and re-predict."""
    if len(pos) == 0:
        return {"restore": restore, "n": 0, "pred_changed": np.nan,
                "became_correct": np.nan, "mean_conf_change": np.nan}

    X_fix = res["X_test_feat"].iloc[pos].copy()
    if restore in ("both", "age"):
        X_fix["age_group"] = res["test"]["age_group"].iloc[pos].values
    if restore in ("both", "sex"):
        X_fix["sex"] = res["test"]["sex"].iloc[pos].values

    model = res["model"]
    proba_fix = model.predict_proba(X_fix)
    new_pred = model.classes_[proba_fix.argmax(axis=1)]
    orig_idx = np.searchsorted(model.classes_, res["pred"][pos])
    new_conf_orig = proba_fix[np.arange(len(pos)), orig_idx]

    return {
        "restore": restore,
        "n": int(len(pos)),
        "pred_changed": int((new_pred != res["pred"][pos]).sum()),
        "became_correct": int((new_pred == res["y_true"][pos]).sum()),
        "mean_conf_change": round(float((new_conf_orig - res["conf"][pos]).mean()), 5),
    }


def _rate(flags: np.ndarray, mask: np.ndarray) -> float:
    return float(flags[mask].mean()) if mask.sum() else np.nan


def summarize(res: dict, threshold: float) -> dict:
    err_mask, correct_conf_mask, err_pos, _ = select_confident(res, threshold)
    either = res["age_flip"] | res["sex_flip"]
    cf = counterfactual(res, err_pos, "both")
    return {
        "epsilon": res["epsilon"],
        "threshold": threshold,
        "total_errors": int((res["pred"] != res["y_true"]).sum()),
        "confident_errors": int(err_mask.sum()),
        "conf_err_flip_either": round(_rate(either, err_mask), 4),
        "conf_correct_flip_either": round(_rate(either, correct_conf_mask), 4),
        "conf_err_flip_age": round(_rate(res["age_flip"], err_mask), 4),
        "conf_err_flip_sex": round(_rate(res["sex_flip"], err_mask), 4),
        "pred_changed_both": cf["pred_changed"],
        "became_correct_both": cf["became_correct"],
        "mean_conf_change_both": cf["mean_conf_change"],
    }


# ---------------------------------------------------------------------------
# Terminal reporting
# ---------------------------------------------------------------------------

def print_local_table(res: dict, pos: int, top_features: int) -> None:
    df = pd.DataFrame({
        "feature": res["feat_cols"],
        "value": res["X_test_feat"].iloc[pos].values,
        "shap": res["sv_grouped"][pos],
    })
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(top_features)
    df["shap"] = df["shap"].map(lambda v: f"{v:+.4f}")
    print(
        f"\n--- Local SHAP table (row={pos} | y_true={res['y_true'][pos]} | "
        f"y_pred={res['pred'][pos]} | conf={res['conf'][pos]:.4f}) ---"
    )
    print(df.to_string(index=False))


def print_detailed(res: dict, threshold: float, top_k: int, top_features: int) -> None:
    err_mask, correct_conf_mask, err_pos, order = select_confident(res, threshold)
    y_true, pred = res["y_true"], res["pred"]

    print("\n" + "=" * 78)
    print(f"SHAP EXPLAINABILITY (epsilon={res['epsilon']}, p >= {threshold:.2f})")
    print("=" * 78)
    fp = int((err_mask & (y_true == 0)).sum())
    fn = int((err_mask & (y_true == 1)).sum())
    print(f"Test rows: {len(y_true)} | total errors: {int((pred != y_true).sum())} | "
          f"confident errors: {len(err_pos)} (FP: {fp}, FN: {fn})")
    print(f"Base value (expected model output): {res['base']:.6f}")

    if len(order) == 0:
        print("No confident errors at this threshold.")
        return

    # Local explanations
    for pos in order[:top_k]:
        print_local_table(res, pos, top_features)

    # Noisy vs. real Age and Sex on confident errors
    audit = pd.DataFrame({
        "row": order,
        "y_true": y_true[order],
        "y_pred": pred[order],
        "conf": np.round(res["conf"][order], 4),
        "age_noisy": res["X_test_feat"]["age_group"].to_numpy()[order],
        "age_real": res["test"]["age_group"].to_numpy()[order],
        "sex_noisy": res["X_test_feat"]["sex"].to_numpy()[order],
        "sex_real": res["test"]["sex"].to_numpy()[order],
        "age_flipped": res["age_flip"][order],
        "sex_flipped": res["sex_flip"][order],
    })
    print("\n--- Sensitive attributes on confident errors (top 10) ---")
    print(audit.head(10).to_string(index=False))

    # Counterfactuals: both, age only, sex only
    cf_rows = [counterfactual(res, err_pos, mode) for mode in ("both", "age", "sex")]
    print("\n--- Counterfactual test (restore real values on confident errors) ---")
    print(pd.DataFrame(cf_rows).to_string(index=False))

    # Confident-correct comparison
    either = res["age_flip"] | res["sex_flip"]
    print(f"\nFlip rate, either attribute: confident errors "
          f"{_rate(either, err_mask):.2%} vs confident correct {_rate(either, correct_conf_mask):.2%}")

    # Global explanations
    g = pd.Series(np.abs(res["sv_grouped"]).mean(axis=0), index=res["feat_cols"])
    global_df = pd.DataFrame({"feature": g.index, "mean_abs_shap": g.values})
    global_df = global_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    global_df["global_rank"] = np.arange(1, len(global_df) + 1)

    if len(err_pos) > 0:
        e = pd.Series(np.abs(res["sv_grouped"][err_mask]).mean(axis=0), index=res["feat_cols"])
        global_df["error_mean_abs_shap"] = global_df["feature"].map(e).round(6)
        global_df["error_rank"] = global_df["error_mean_abs_shap"].rank(ascending=False).astype(int)

    print("\n--- Global SHAP importance and error ranks ---")
    print(global_df.round(6).to_string(index=False))

    enc = (pd.Series(np.abs(res["sv_enc"]).mean(axis=0), index=res["enc_names"])
           .sort_values(ascending=False).head(top_features))
    print(f"\n--- Top {top_features} encoded features (global mean |SHAP|) ---")
    print(enc.round(6).to_string())

    print("\n--- Rank of Age and Sex ---")
    cols = ["global_rank"] + (["error_rank"] if len(err_pos) > 0 else [])
    print(global_df.set_index("feature").loc[["age_group", "sex"], cols].to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: SHAP explainability for the private classifier.")
    parser.add_argument("--epsilon", type=float, default=2.0, help="Privacy budget (default: 2.0)")
    parser.add_argument("--sweep-epsilons", type=float, nargs="*", default=None,
                        help="Optional epsilon values to compare (e.g. 0.5 1.0 2.0)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.80, 0.90],
                        help="Confidence thresholds (default: 0.80 0.90)")
    parser.add_argument("--top-k", type=int, default=5, help="Confident errors to explain locally (default: 5)")
    parser.add_argument("--top-features", type=int, default=10, help="Features shown in tables (default: 10)")
    args = parser.parse_args()

    epsilons = args.sweep_epsilons or [args.epsilon]

    summaries = []
    for eps in epsilons:
        res = fit_and_explain(eps)
        for thr in args.thresholds:
            print_detailed(res, thr, args.top_k, args.top_features)
            summaries.append(summarize(res, thr))

    print("\n" + "=" * 78)
    print("SUMMARY ACROSS EPSILON AND THRESHOLD")
    print("=" * 78)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()