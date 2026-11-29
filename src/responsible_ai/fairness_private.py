
"""
Exercise 5: Privacy and Fairness

Train and evaluate three classifiers:
    1. Fair: Original training data + Reweighing.
    2. Private: Privatized training data.
    3. Private + Fair: Privatized training data + Reweighing.

For the private classifiers, Age and Sex are privatized using
Local Differential Privacy (Randomized Response).

IMPORTANT:
    - Predictions are generated using the corresponding test features.
    - Fairness is ALWAYS evaluated using the original, real Age and Sex.
    - All classifiers use the same train/test split.
"""

import pandas as pd

from responsible_ai.baseline import (
    build_model,
    features,
    load_splits,
    print_metrics,
)

from responsible_ai.fairness import (
    fit_reweighed,
    audit_predictions,
)

from responsible_ai.private import privatize


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

EPSILON = 2.0

# Fixed random seeds ensure reproducibility.
TRAIN_SEED = 101
VALIDATION_SEED = 102
TEST_SEED = 103


# ---------------------------------------------------------
# 1. LOAD ORIGINAL AND PRIVATIZED DATA
# ---------------------------------------------------------

def prepare_datasets(epsilon):
    """
    Load the original datasets and generate privatized versions.

    Only Age and Sex are modified by privatize().
    The target and all other features remain unchanged.
    """

    train, validation, test = load_splits()

    private_train = privatize(
        train, epsilon, seed=TRAIN_SEED
    )

    private_validation = privatize(
        validation, epsilon, seed=VALIDATION_SEED
    )

    private_test = privatize(
        test, epsilon, seed=TEST_SEED
    )

    # Verify that privatization preserves row identity,
    # ordering and the target variable.
    for original, private in [
        (train, private_train),
        (validation, private_validation),
        (test, private_test),
    ]:
        assert original.index.equals(private.index)
        pd.testing.assert_series_equal(
            original["target"], private["target"]
        )

    return (
        train, validation, test,
        private_train, private_validation, private_test
    )


# ---------------------------------------------------------
# 2. TRAIN THE THREE CLASSIFIERS
# ---------------------------------------------------------

def train_classifiers(train, private_train):
    """
    Train the three classifiers required for the experiment.

    Fair:
        Original data, with Reweighing.

    Private:
        Privatized data, without fairness mitigation.

    Private + Fair:
        Privatized data, with Reweighing.

    In the last classifier, Reweighing uses the NOISY
    Age and Sex values available in private_train.
    """

    # Original fair classifier.
    fair_model = fit_reweighed(train)

    # Private classifier.
    private_model = build_model().fit(
        features(private_train),
        private_train["target"]
    )

    # Private + Fair classifier.
    # Reweighing is applied to the privatized training data.
    private_fair_model = fit_reweighed(private_train)

    return {
        "Fair": fair_model,
        "Private": private_model,
        "Private + Fair": private_fair_model,
    }


# ---------------------------------------------------------
# 3. EVALUATE CLASSIFIERS
# ---------------------------------------------------------

def evaluate_classifiers(models, test, private_test):
    """
    Evaluate predictive performance and group fairness.

    Prediction inputs:
        Fair: Original test features.
        Private: Privatized test features.
        Private + Fair: Privatized test features.

    Fairness audit:
        ALL models are evaluated using the original test
        Age and Sex values, as required by the auditor
        scenario in exercise 5.
    """

    results = []
    group_rates = {}

    # Generate predictions using the appropriate test data.
    test_features = {
        "Fair": features(test),
        "Private": features(private_test),
        "Private + Fair": features(private_test),
    }

    actual = test["target"]

    for name, model in models.items():

        print(f"\n{'=' * 60}")
        print(f"MODEL: {name}")
        print(f"{'=' * 60}")

        # Generate predictions.
        predictions = model.predict(test_features[name])

        # Predictive performance.
        print("\nPredictive performance:")
        print_metrics(actual, predictions)

        # Fairness audit using REAL demographic attributes.
        rates, gap = audit_predictions(test, predictions)

        print("\nSelection rates by REAL protected groups:")
        print(rates)

        print(f"\nSelection rate gap: {gap:.4f}")

        # Store results for the final comparison.
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(actual, predictions),
            "Balanced accuracy": balanced_accuracy_score(
                actual, predictions
            ),
            "F1": f1_score(actual, predictions),
            "Selection rate gap": gap,
        })

        group_rates[name] = rates

    return pd.DataFrame(results).set_index("Model"), group_rates


# ---------------------------------------------------------
# 4. MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    print(f"Running Privacy + Fairness experiment")
    print(f"Epsilon = {EPSILON}")

    # Load original and privatized datasets.
    (
        train, validation, test,
        private_train, private_validation, private_test
    ) = prepare_datasets(EPSILON)

    print("\nDataset sizes:")
    print(f"Original training set: {len(train)}")
    print(f"Private training set:  {len(private_train)}")
    print(f"Original test set:     {len(test)}")
    print(f"Private test set:      {len(private_test)}")

    # Train all three classifiers.
    models = train_classifiers(train, private_train)

    # Evaluate predictive performance and fairness.
    results, group_rates = evaluate_classifiers(
        models,
        test,
        private_test
    )

    # Display final comparison.
    print("\n\n")
    print("=" * 75)
    print("FINAL COMPARISON: PRIVACY AND FAIRNESS")
    print("=" * 75)

    print(results.round(4).to_string())

    print("\nSelection rates for each real demographic group:")

    for name, rates in group_rates.items():
        print(f"\n{name}:")
        print(rates.round(4))


if __name__ == "__main__":
    main()
