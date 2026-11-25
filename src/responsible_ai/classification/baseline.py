from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns in the original dataset (adult.names), in order, with the target column last.

COLUMNS = (
    "age workclass fnlwgt education education_num marital_status occupation "
    "relationship race sex capital_gain capital_loss hours_per_week "
    "native_country income"
).split()

# numerical and categorical features, in order of appearance in the dataset
NUMERIC = [
    "age_group", "education_num", "capital_gain", "capital_loss", "hours_per_week"
]
CATEGORICAL = [
    "workclass", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country"
]


# reads a line from the adult dataset and returns
# a DataFrame with the target column and a derived age_group column
def read_adult(path):
    frame = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values="?",
        comment="|",
    )
    income = frame.pop("income").str.strip().str.removesuffix(".")
    if not income.isin(["<=50K", ">50K"]).all():
        raise ValueError(f"Unexpected income label in {path}")

    frame["target"] = income.eq(">50K").astype(int)
    # age binarization at 40 years old, as in the original paper
    # (we can try other thresholds if we want)
    frame["age_group"] = frame.pop("age").ge(40).astype(int)
    # all categorial features are used,
    # while for the numerical features we only use a subset of them
    frame[CATEGORICAL] = frame[CATEGORICAL].fillna("Unknown")
    frame.index = pd.Index(
        [f"{path.name}:{i}" for i in range(len(frame))], name="row_id"
    )
    return frame


# splits the adult dataset into train, validation (not used tho) and test sets
# use 80/20 split, fixed seed, and stratified sampling to preserve the target distribution
def load_splits(data_dir=Path("data/raw")):
    development = read_adult(data_dir / "adult.data")
    test = read_adult(data_dir / "adult.test")
    train, validation = train_test_split(
        development,
        test_size=0.20,
        stratify=development["target"],
        random_state=42,
    )
    return train, validation, test


def features(frame):
    return frame[NUMERIC + CATEGORICAL]


# builds a pipeline that preprocesses the features and trains a logistic regression model
def build_model():
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

def print_metrics(actual, predicted):
    print(f"Accuracy:          {accuracy_score(actual, predicted):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(actual, predicted):.4f}")
    print(f"Positive-class F1: {f1_score(actual, predicted):.4f}")
    print("Confusion matrix, rows actual and columns predicted:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

def main():
    train, validation, test = load_splits()
    for name, frame in [("train", train), ("validation", validation), ("test", test)]:
        print(f"{name}: {len(frame):,} rows, {frame['target'].mean():.1%} above $50K")

    model = build_model().fit(features(train), train["target"])
    actual = test["target"]
    predicted = model.predict(features(test))

    print("\nMetrics on the test set:")
    print_metrics(actual, predicted)


if __name__ == "__main__":
    main()
