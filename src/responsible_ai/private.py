import numpy as np
import pandas as pd

from responsible_ai.baseline import (
    build_model,
    features,
    load_splits,
    print_metrics,
)


# true outcome has been privatized using randomized response with the given epsilon
# true outcome p = 1 / (1 + 3 * e**(-epsilon))
# any of the other three outcomes q = e**(-epsilon) / (1 + 3 * e**(-epsilon))
def response_probabilities(epsilon):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    decay = np.exp(-epsilon)
    denominator = 1 + 3 * decay
    return 1 / denominator, decay / denominator


# privatize a DataFrame using randomized response with the given epsilon
def privatize(frame, epsilon, seed):
    p, _ = response_probabilities(epsilon)
    group = (2 * frame["age_group"] + frame["sex"].eq("Male")).to_numpy()

    rng = np.random.default_rng(seed)
    keep = rng.random(len(frame)) < p
    offset = rng.integers(1, 4, size=len(frame))
    reported = np.where(keep, group, (group + offset) % 4)

    return frame.assign(
        age_group=reported // 2,
        sex=np.where(reported % 2 == 1, "Male", "Female"),
    )


def cross_tab(frame):
    return pd.crosstab(frame["age_group"], frame["sex"]).reindex(
        index=[0, 1], columns=["Female", "Male"], fill_value=0
    )


def main():
    epsilon = 2.0 # need to try different values
    splits = load_splits()
    private_splits = tuple(
        privatize(frame, epsilon, seed)
        # need to use different seeds for each split to avoid correlation
        for frame, seed in zip(splits, (101, 102, 103), strict=True)
    )

    original = pd.concat(splits)
    reported = pd.concat(private_splits)
    true_counts = cross_tab(original)
    noisy_counts = cross_tab(reported)

    p, q = response_probabilities(epsilon)
    # correct the noisy counts to estimate the true counts
    estimated_counts = (noisy_counts - len(reported) * q) / (p - q)

    comparison = pd.DataFrame({
        "true_count": true_counts.stack(),
        "noisy_count": noisy_counts.stack(),
        "estimated_count": estimated_counts.stack(),
    })
    comparison["absolute_error"] = (
        comparison["estimated_count"] - comparison["true_count"]
    ).abs()
    print(comparison.round(2))
    print(f"Mean absolute count error: {comparison['absolute_error'].mean():.2f}")

    train, _, test = splits
    private_train, _, private_test = private_splits
    assert private_test.index.equals(test.index)
    pd.testing.assert_series_equal(private_test["target"], test["target"])

    for name, fitting, held_out in [
        ("Baseline", train, test),
        ("Private", private_train, private_test),
    ]:
        model = build_model().fit(features(fitting), fitting["target"])
        predictions = model.predict(features(held_out))
        print(f"\n{name}")
        print_metrics(test["target"], predictions)


if __name__ == "__main__":
    main()
