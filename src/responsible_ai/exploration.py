"""Part 8: confidence, calibration and selective prediction across real groups."""
from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from responsible_ai.baseline import build_model, features, load_splits
from responsible_ai.private import privatize


def calibration_bins(y, p, n_bins=10):
    """Equal-width positive-class probability bins, including p=0 and p=1."""
    y, p = np.asarray(y), np.asarray(p)
    if not len(y) or len(y) != len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected aligned nonempty labels and probabilities in [0, 1]")
    indices = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = indices == b
        if mask.any():
            rows.append({"bin": b, "n": int(mask.sum()),
                         "mean_probability": float(p[mask].mean()),
                         "observed_positive_rate": float(y[mask].mean())})
    return rows


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    bins = calibration_bins(y, p)
    pred = p >= .5
    confident = np.maximum(p, 1 - p) >= .8
    error = pred != y
    return {"n": len(y), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece_10_bins": sum(b["n"] * abs(b["mean_probability"] - b["observed_positive_rate"])
                               for b in bins) / len(y),
            "confident_n": int(confident.sum()),
            "confident_error_n": int((confident & error).sum()),
            "confident_error_rate": float(error[confident].mean()) if confident.any() else None,
            "coverage_at_08": float(confident.mean())}


def fit_calibrator(validation_scores, validation_labels):
    # Platt-style sigmoid calibration; only validation scores/labels are used.
    return LogisticRegression(C=1e6, max_iter=1000).fit(
        np.asarray(validation_scores).reshape(-1, 1), validation_labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", type=float, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 201, 301])
    parser.add_argument("--output", type=Path, default=Path("results/step8"))
    args = parser.parse_args()
    train, val, test = load_splits()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    overall, groups, reliability, selective, paired = [], [], [], [], []
    configurations = [("baseline", 0, train, val, test)]
    configurations += [
        ("private", seed, privatize(train, args.epsilon, seed),
         privatize(val, args.epsilon, seed + 1), privatize(test, args.epsilon, seed + 2))
        for seed in args.seeds]
    for name, seed, fitting, validation, held_out in configurations:
        model = build_model().fit(features(fitting), fitting.target)
        validation_scores = model.decision_function(features(validation))
        test_scores = model.decision_function(features(held_out))
        calibrator = fit_calibrator(validation_scores, validation.target)
        raw = model.predict_proba(features(held_out))[:, 1]
        calibrated = calibrator.predict_proba(test_scores.reshape(-1, 1))[:, 1]
        for stage, probabilities in (("raw", raw), ("calibrated", calibrated)):
            key = {"model": name, "seed": seed, "stage": stage}
            overall.append(key | metrics(test.target, probabilities))
            reliability.extend(key | row for row in calibration_bins(test.target, probabilities))
            for (age, sex), frame in test.groupby(["age_group", "sex"]):
                positions = test.index.get_indexer(frame.index)
                groups.append(key | {"age_group": int(age), "sex": sex}
                              | metrics(frame.target, probabilities[positions]))
            # Report subgroup coverage as well as error to expose unequal deferrals.
            for threshold in (.5, .6, .7, .8, .9, .95):
                confidence = np.maximum(probabilities, 1 - probabilities)
                selections = [("all", np.ones(len(test), dtype=bool))]
                selections += [(f"age={age},sex={sex}",
                                ((test.age_group == age) & (test.sex == sex)).to_numpy())
                               for age in (0, 1) for sex in ("Female", "Male")]
                for group, mask in selections:
                    keep = mask & (confidence >= threshold)
                    selective.append(key | {"group": group, "threshold": threshold,
                        "group_n": int(mask.sum()), "retained_n": int(keep.sum()),
                        "coverage": float(keep.sum() / mask.sum()),
                        "error_rate": float(((probabilities[keep] >= .5) != test.target.to_numpy()[keep]).mean())
                        if keep.any() else None})
        # Paired bootstrap: fixed fitted models, resample test rows. This does not
        # account for training uncertainty or constitute a population guarantee.
        y = test.target.to_numpy()
        per_row_delta = (calibrated - y)**2 - (raw - y)**2
        rng = np.random.default_rng(42)
        draws = np.array([per_row_delta[rng.integers(0, len(y), len(y))].mean()
                          for _ in range(500)])
        paired.append({"model": name, "seed": seed,
                       "brier_delta_calibrated_minus_raw": float(per_row_delta.mean()),
                       "bootstrap_low": float(np.quantile(draws, .025)),
                       "bootstrap_high": float(np.quantile(draws, .975)),
                       "calibrator_slope": float(calibrator.coef_[0, 0]),
                       "calibrator_intercept": float(calibrator.intercept_[0])})
        print(f"Finished {name}, seed={seed}", flush=True)
    for filename, rows in (("overall", overall), ("groups", groups),
                           ("reliability", reliability), ("selective", selective),
                           ("paired_bootstrap", paired)):
        pd.DataFrame(rows).to_csv(output / f"{filename}.csv", index=False)
    metadata = {"epsilon": args.epsilon, "privacy_train_seeds": args.seeds,
                "validation_seed_offset": 1, "test_seed_offset": 2,
                "split_sizes": [len(train), len(val), len(test)],
                "age_threshold": 40, "audit_groups": "true age_group and sex",
                "bootstrap_replicates": 500, "bootstrap_seed": 42,
                "calibration": "validation-only sigmoid; no test fitting or selection",
                "confidence_threshold": .8, "ece_bins": 10,
                "python": platform.python_version(),
                "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib")}}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_results(output, pd.DataFrame(overall), pd.DataFrame(reliability), pd.DataFrame(selective), pd.DataFrame(groups))


def plot_results(output, overall, reliability, selective, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    first_private_seed = int(overall.loc[overall.model.eq("private"), "seed"].iloc[0])
    for model, seed in (("baseline", 0), ("private", first_private_seed)):
        for stage, style in (("raw", "-"), ("calibrated", "--")):
            r = reliability[(reliability.model == model) & (reliability.seed == seed) & (reliability.stage == stage)]
            s = selective[(selective.model == model) & (selective.seed == seed) & (selective.stage == stage) & (selective.group == "all")]
            label = f"{model}, {stage}"
            axes[0].plot(r.mean_probability, r.observed_positive_rate, style, marker="o", label=label)
            axes[1].plot(s.coverage, s.error_rate, style, marker="o", label=label)
    axes[0].plot([0, 1], [0, 1], ":", color="gray")
    axes[0].set(xlabel="Mean predicted probability of >50K", ylabel="Observed fraction >50K",
                title="Reliability on the held-out test set", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(xlabel="Fraction of predictions retained", ylabel="Error rate among retained predictions",
                title="Confidence-based deferral", xlim=(0, 1))
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "calibration_and_deferral.png", dpi=180)
    plt.close(fig)
    selected = groups[(groups.model == "private") & (groups.stage == "raw")]
    labels = ["Women\nunder 40", "Men\nunder 40", "Women\n40 or older", "Men\n40 or older"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, column, title in zip(axes, ["coverage_at_08", "confident_error_rate"],
                                ["Predictions retained", "Errors among retained predictions"]):
        aggregate = selected.groupby(["age_group", "sex"])[column].agg(["mean", "min", "max"])
        means = aggregate["mean"].to_numpy() * 100
        errors = np.array([aggregate["mean"] - aggregate["min"], aggregate["max"] - aggregate["mean"]]) * 100
        ax.bar(labels, means, yerr=errors, capsize=5, color=["#4477aa", "#66ccee", "#228833", "#ccbb44"])
        ax.set(title=title, ylabel="Percent", ylim=(0, 100 if column == "coverage_at_08" else 14))
        ax.grid(axis="y", alpha=.2)
        for i, value in enumerate(means):
            ax.text(i, value + (2 if column == "coverage_at_08" else .5), f"{value:.1f}%", ha="center")
    fig.suptitle("Private classifier: confidence >= 0.8\nMean and min/max across three privacy seeds", fontsize=12)
    fig.savefig(output / "group_confidence.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
