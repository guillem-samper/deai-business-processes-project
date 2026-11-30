import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from responsible_ai.baseline import build_model, CATEGORICAL, NUMERIC
from responsible_ai.llm_explainability import explain_row, llm_messages, generate
from responsible_ai.exploration import calibration_bins, metrics, fit_calibrator


class ExplanationTests(unittest.TestCase):
    def test_decomposition_and_prompt_privacy(self):
        rng = np.random.default_rng(8)
        X = pd.DataFrame({name: rng.normal(size=60) for name in NUMERIC})
        for name in CATEGORICAL:
            X[name] = np.where(np.arange(60) % 2, "A", "B")
        y = (X.education_num > 0).astype(int)
        model = build_model().fit(X, y)
        for position in (0, 1, 10):
            row = X.iloc[[position]].copy()
            row["occupation"] = "unseen_category"
            explanation = explain_row(model, row)
            total = explanation["intercept"] + explanation["other_contributions_sum"] + sum(
                f["log_odds_contribution"] for f in explanation["top_contributions"])
            self.assertAlmostEqual(total, model.decision_function(row)[0], places=10)
            self.assertAlmostEqual(1 / (1 + np.exp(-total)), explanation["probability_above_50k"])
            prompt = llm_messages(explanation)[1]["content"]
            self.assertNotIn("actual_class", prompt)
            self.assertNotIn("true_sex", prompt)

    def test_remote_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            generate({}, "https://example.com/v1", "test")


class CalibrationTests(unittest.TestCase):
    def test_probability_endpoints_and_known_brier(self):
        bins = calibration_bins([0, 1, 1, 0], [0., 1., .8, .2])
        self.assertEqual(sum(row["n"] for row in bins), 4)
        result = metrics([0, 1, 1, 0], [0., 1., .8, .2])
        self.assertAlmostEqual(result["brier"], .02)
        self.assertEqual(result["confident_error_n"], 0)

    def test_calibrator_uses_only_supplied_validation_data(self):
        scores, labels = np.array([-2., -1., 1., 2.]), np.array([0, 0, 1, 1])
        with patch("responsible_ai.exploration.LogisticRegression") as constructor:
            fit_calibrator(scores, labels)
            args = constructor.return_value.fit.call_args.args
            np.testing.assert_array_equal(args[0], scores.reshape(-1, 1))
            np.testing.assert_array_equal(args[1], labels)


if __name__ == "__main__":
    unittest.main()
