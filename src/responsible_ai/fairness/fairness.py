from aif360.sklearn.preprocessing import Reweighing

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from responsible_ai.classification.baseline import build_model, features, load_splits, print_metrics

PROTECTED = ["age_group", "sex"]


def fit_reweighed(train):
    X = features(train)
    y = train["target"]

    # AIF360 reads the protected attributes from the pandas index.
    grouped_X = X.set_index(PROTECTED, drop=False)
    reweigher = Reweighing(prot_attr=PROTECTED)
    _, weights = reweigher.fit_transform(grouped_X, y.to_numpy())

    # Pass the weights to the logistic regression step of your pipeline.
    return build_model().fit(X, y, classifier__sample_weight=weights)


def audit_predictions(test_groups, predictions):
    rates = (
        test_groups[PROTECTED]
        .assign(predicted=predictions)
        .groupby(PROTECTED)["predicted"]
        .agg(n="size", selection_rate="mean")
    )
    gap = rates["selection_rate"].max() - rates["selection_rate"].min()
    return rates, gap


def main():
    train, validation, test = load_splits()
    model = fit_reweighed(train)
    actual = test["target"]
    predicted = model.predict(features(test))
    print_metrics(actual, predicted)

    rates, gap = audit_predictions(test, predicted)
    print("\nSelection rates by protected group:")
    print(rates)
    print(f"\nGap between highest and lowest selection rates: {gap:.4f}")

if __name__ == "__main__":
    main()