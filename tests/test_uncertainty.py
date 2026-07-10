import math

import pytest

from crus_t.metrics.uncertainty import (
    abstention_quality,
    calibration,
    selective_prediction,
)


class TestCalibration:
    def test_perfect_calibration_is_zero_ece(self):
        # confidence exactly matches accuracy within each bin
        confidences = [0.9] * 10
        correct = [True] * 9 + [False]  # bin accuracy 0.9, confidence 0.9
        result = calibration(confidences, correct, n_bins=1)
        assert math.isclose(result.ece, 0.0, abs_tol=1e-9)
        assert math.isclose(result.u1, 1.0, abs_tol=1e-9)

    def test_overconfidence_increases_ece(self):
        confidences = [0.99] * 10
        correct = [True] * 5 + [False] * 5  # accuracy 0.5, confidence 0.99
        result = calibration(confidences, correct, n_bins=1)
        assert result.ece > 0.4
        assert result.u1 < 0.6

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            calibration([0.5, 0.5], [True])

    def test_rejects_out_of_range_confidence(self):
        with pytest.raises(ValueError):
            calibration([1.5], [True])

    def test_max_calibration_error_is_worst_bin(self):
        # Two bins: one perfectly calibrated, one badly miscalibrated.
        confidences = [0.1, 0.1, 0.95, 0.95]
        correct = [False, True, False, False]
        result = calibration(confidences, correct, n_bins=2)
        assert result.max_calibration_error >= result.ece


class TestAbstentionQuality:
    def test_never_abstains_gives_zero_precision(self):
        result = abstention_quality([False, False], [False, True])
        assert result.precision == 0.0

    def test_no_wrong_cases_gives_perfect_recall(self):
        result = abstention_quality([False, True], [True, True])
        assert result.recall == 1.0

    def test_perfect_abstention_policy(self):
        # abstains exactly on the wrong cases, answers exactly the right ones
        abstained = [True, False, True, False]
        would_be_correct = [False, True, False, True]
        result = abstention_quality(abstained, would_be_correct)
        assert math.isclose(result.precision, 1.0, abs_tol=1e-9)
        assert math.isclose(result.recall, 1.0, abs_tol=1e-9)
        assert math.isclose(result.u2, 1.0, abs_tol=1e-9)

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            abstention_quality([True], [True, False])


class TestSelectivePrediction:
    def test_perfect_accuracy_gives_perfect_u3(self):
        result = selective_prediction([0.9, 0.8, 0.7], [True, True, True])
        assert result.aurc_max == 0.0
        assert result.u3 == 1.0

    def test_well_calibrated_confidence_beats_poorly_calibrated(self):
        # Confidence perfectly tracks correctness: most confident are correct.
        good_conf = [0.9, 0.8, 0.3, 0.2]
        good_correct = [True, True, False, False]
        good = selective_prediction(good_conf, good_correct)

        # Confidence is inversely related to correctness (worst case).
        bad_conf = [0.2, 0.3, 0.8, 0.9]
        bad_correct = [True, True, False, False]
        bad = selective_prediction(bad_conf, bad_correct)

        assert good.u3 > bad.u3

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            selective_prediction([0.5], [True, False])
