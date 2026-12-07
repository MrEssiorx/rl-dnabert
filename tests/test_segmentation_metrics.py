"""Checks for score ties, soft GC targets and masked peak coverage."""

import unittest

import numpy as np

from rloops_llm_research.finetuning.evaluation import (
    average_precision,
    binary_metrics,
    fit_gc_baseline,
    gc_metrics,
    peak_errors,
    validation_threshold,
)


class SegmentationMetricsTests(unittest.TestCase):
    def test_bp_metrics_group_tied_scores_and_include_the_threshold(self):
        labels = np.array([[1, 0], [1, 0]])
        scores = np.array([[0.75, 0.75], [0.5, 0.25]], dtype=np.float32)
        result = binary_metrics(labels, scores)
        self.assertAlmostEqual(result["average_precision"], 7 / 12)
        self.assertAlmostEqual(average_precision(labels, scores), 7 / 12)
        self.assertAlmostEqual(result["roc_auc"], 5 / 8)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 1)
        self.assertAlmostEqual(result["f1"], 0.8)
        self.assertEqual(result["positive_fraction"], 0.5)
        self.assertEqual(result["predicted_positive_fraction"], 0.75)
        self.assertIsNone(binary_metrics([1], [0.2])["roc_auc"])

    def test_validation_ties_use_closest_observed_then_smaller_threshold(self):
        labels = [1, 0, 0, 1]
        scores = [0.75, 0.625, 0.5, 0.25]
        result = validation_threshold(labels, scores)
        self.assertEqual(result["threshold"], 0.25)
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertEqual(result["f1_at_0_5"], 0.4)
        self.assertAlmostEqual(result["f1_gain"], 2 / 3 - 0.4)
        self.assertEqual(validation_threshold(labels, [0.625, 0.6, 0.5, 0.25])["threshold"], 0.625)

    def test_gc_soft_labels_and_weighted_metrics_match_bp_expansion(self):
        gc = np.array([0.1, 0.5, 0.9])
        targets = np.array([0.2, 0.5, 0.8])
        baseline = fit_gc_baseline(gc, targets)
        np.testing.assert_allclose(baseline.predict(gc), targets, atol=1e-8)
        np.testing.assert_allclose(fit_gc_baseline([0.25, 0.25], [0.25, 0.75]).predict(gc), 0.5)
        self.assertAlmostEqual(fit_gc_baseline([0, 1], [0.5, 0.5]).predict([0.5])[0], 0.5)
        with self.assertRaisesRegex(ValueError, "separated"):
            fit_gc_baseline([0, 1], [0, 1])

        labels = [[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0]]
        scores = np.array([0.25, 0.75, 0.75])
        expanded = binary_metrics(labels, np.repeat(scores[:, None], 4, axis=1))
        grouped = gc_metrics(np.sum(labels, axis=1), scores, window_length=4)
        self.assertEqual(expanded, grouped)

    def test_peak_errors_span_covered_centers_and_break_example_ties_by_start(self):
        starts = np.array([10, 18, 22, 26, 30])
        peaks = np.array([[22, 24], [9, 19], [20, 21], [24, 25], [19, 20]])
        labels = np.array([
            [1, 1, 1, 1],
            [1, 1, 1, 0],
            [1, 1, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        scores = np.array([
            [0.5, 0.2, 0.3, 0.2],
            [0.6, 0.125, 0.125, 0.9],
            [0.5, 0.3, 0.25, 0.5],
            [0.75, 0.5, 0.25, 0.5],
            [0.5, 0.25, 0.5, 0.75],
        ])
        result = peak_errors(peaks, starts, labels, scores)
        rows = result["peaks"]
        self.assertEqual([row["start"] for row in rows], [9, 19, 20, 22, 24])
        self.assertTrue(rows[0]["partially_covered"])
        self.assertEqual(rows[0]["covered_bp"], 5)
        self.assertEqual(rows[0]["predicted_positive_fraction"], 0.4)
        quartiles = result["length_quartiles"]
        self.assertEqual([row["peaks"] for row in quartiles], [3, 0, 1, 1])
        self.assertEqual(quartiles[0]["fully_missed_fraction"], 1)
        self.assertIsNone(quartiles[1]["fully_missed_fraction"])
        examples = result["examples"]
        self.assertEqual(examples["most_confident_missed_peak"]["start"], 19)
        self.assertEqual(examples["most_covered_peak"]["start"], 22)
        self.assertEqual(examples["highest_scoring_negative_window"]["start"], 26)


if __name__ == "__main__":
    unittest.main()
