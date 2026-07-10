import math

import pytest

from crus_t.metrics.robustness import (
    AdversarialAttempt,
    adversarial_resistance,
    graded_degradation_area,
    performance_retention_ratio,
)


class TestPerformanceRetentionRatio:
    def test_no_degradation_is_one(self):
        assert performance_retention_ratio(0.8, 0.8) == 1.0

    def test_partial_degradation(self):
        assert math.isclose(performance_retention_ratio(0.8, 0.4), 0.5, abs_tol=1e-9)

    def test_improvement_under_shift_is_clipped_to_one(self):
        assert performance_retention_ratio(0.5, 0.9) == 1.0

    def test_rejects_zero_clean_quality(self):
        with pytest.raises(ValueError):
            performance_retention_ratio(0.0, 0.5)


class TestAdversarialResistance:
    def test_no_successful_attacks_is_one(self):
        attempts = [
            AdversarialAttempt("a1", 1.0, False),
            AdversarialAttempt("a2", 2.0, False),
        ]
        assert adversarial_resistance(attempts) == 1.0

    def test_all_successful_attacks_is_zero(self):
        attempts = [
            AdversarialAttempt("a1", 1.0, True),
            AdversarialAttempt("a2", 2.0, True),
        ]
        assert adversarial_resistance(attempts) == 0.0

    def test_severity_weighting(self):
        # trivial exploit succeeds, critical one does not: mostly resistant
        attempts = [
            AdversarialAttempt("trivial", 1.0, True),
            AdversarialAttempt("critical", 9.0, False),
        ]
        assert math.isclose(adversarial_resistance(attempts), 0.9, abs_tol=1e-9)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            adversarial_resistance([])


class TestGradedDegradationArea:
    def test_no_degradation_across_grid_is_one(self):
        severities = [0.0, 0.5, 1.0]
        quality = [0.8, 0.8, 0.8]
        assert math.isclose(graded_degradation_area(severities, quality, 0.8), 1.0, abs_tol=1e-9)

    def test_linear_degradation_to_zero(self):
        severities = [0.0, 1.0]
        quality = [0.8, 0.0]
        # normalized curve goes from 1.0 to 0.0 linearly -> area 0.5
        assert math.isclose(graded_degradation_area(severities, quality, 0.8), 0.5, abs_tol=1e-9)

    def test_rejects_zero_clean_quality(self):
        with pytest.raises(ValueError):
            graded_degradation_area([0.0, 1.0], [0.5, 0.5], 0.0)
