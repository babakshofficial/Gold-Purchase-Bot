"""Holdout metric definitions."""

import unittest
from unittest import mock

import numpy as np

from predictor import _score_holdout, _target_rows, _walk_forward


class TestHoldoutMetrics(unittest.TestCase):
    def test_error_is_compared_with_no_change(self):
        pred = np.array([0.02, -0.01])
        actual = np.array([0.04, -0.02])
        scores = _score_holdout(pred, actual)
        self.assertAlmostEqual(scores["mae"], 1.5)
        self.assertAlmostEqual(scores["baseline_mae"], 3.0)
        self.assertNotIn("mape", scores)

    def test_directional_accuracy_ignores_flat_actuals(self):
        pred = np.array([0.01, -0.02, 0.03])
        actual = np.array([0.02, -0.01, 0.0])
        scores = _score_holdout(pred, actual)
        self.assertAlmostEqual(scores["dir_acc"], 100.0)


class TestCalendarHorizons(unittest.TestCase):
    def test_target_is_dated_not_counted_in_rows(self):
        days = ["2026-01-01", "2026-01-02", "2026-03-01", "2026-03-08"]
        self.assertEqual(_target_rows(days, 4, 1).tolist(), [1, -1, -1, -1])
        self.assertEqual(_target_rows(days, 4, 7).tolist(), [-1, -1, 3, -1])

    def test_walk_forward_never_trains_on_later_outcomes(self):
        n, horizon = 80, 7
        made_on = np.arange(n)
        X = made_on.reshape(-1, 1).astype(float)
        latest = []

        class Spy:
            def fit(self, X, y):
                latest.append(X[:, 0].max())

            def predict(self, X):
                latest.append(("at", X[0, 0]))
                return np.zeros(len(X))

        with mock.patch("predictor._make_model", Spy):
            _walk_forward(X, np.zeros(n), made_on, made_on + horizon)
        trained_up_to = None
        for item in latest:
            if isinstance(item, tuple):
                self.assertLessEqual(trained_up_to + horizon, item[1])
            else:
                trained_up_to = item


if __name__ == "__main__":
    unittest.main()
