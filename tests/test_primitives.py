import math

import pytest

from crus_t.primitives import clip01, geomean, harmonic_mean, q_exp, trapezoid


class TestClip01:
    def test_within_range(self):
        assert clip01(0.5) == 0.5

    def test_clips_above(self):
        assert clip01(1.5) == 1.0

    def test_clips_below(self):
        assert clip01(-0.5) == 0.0

    def test_boundaries(self):
        assert clip01(0.0) == 0.0
        assert clip01(1.0) == 1.0


class TestQExp:
    def test_zero_error_is_perfect(self):
        assert q_exp(0.0, 1.0) == 1.0

    def test_decreasing_in_error(self):
        assert q_exp(0.1, 1.0) > q_exp(0.5, 1.0) > q_exp(1.0, 1.0)

    def test_tau_is_the_e_fold_point(self):
        tau = 0.3
        assert math.isclose(q_exp(tau, tau), math.exp(-1), rel_tol=1e-9)

    def test_rejects_nonpositive_tau(self):
        with pytest.raises(ValueError):
            q_exp(0.1, 0.0)

    def test_rejects_negative_error(self):
        with pytest.raises(ValueError):
            q_exp(-0.1, 1.0)


class TestGeomean:
    def test_equal_weights_matches_manual_geometric_mean(self):
        vals = [0.9, 0.8, 0.7]
        expected = (0.9 * 0.8 * 0.7) ** (1 / 3)
        assert math.isclose(geomean(vals), expected, rel_tol=1e-9)

    def test_perfect_scores_give_one(self):
        assert math.isclose(geomean([1.0, 1.0, 1.0]), 1.0, rel_tol=1e-9)

    def test_bounded_above_by_arithmetic_mean(self):
        vals = [0.2, 0.9, 0.5]
        assert geomean(vals) <= sum(vals) / len(vals) + 1e-12

    def test_collapses_toward_zero_with_one_zero_component(self):
        # A collapsed component (clamped to eps) pulls the whole geometric
        # mean down to exactly eps^(1/3), well below the arithmetic mean
        # of the other two (which would be ~0.67).
        vals = [1.0, 1.0, 0.0]
        result = geomean(vals, eps=1e-3)
        assert math.isclose(result, 1e-3 ** (1 / 3), rel_tol=1e-9)
        assert result < 0.67

    def test_eps_floor_prevents_exact_zero(self):
        result = geomean([1.0, 1.0, 0.0], eps=1e-3)
        assert result > 0.0

    def test_custom_weights(self):
        vals = [0.9, 0.5]
        weights = [0.8, 0.2]
        expected = math.exp(0.8 * math.log(0.9) + 0.2 * math.log(0.5))
        assert math.isclose(geomean(vals, weights), expected, rel_tol=1e-9)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            geomean([])

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            geomean([0.5, 0.5], [1.0])

    def test_rejects_weights_not_summing_to_one(self):
        with pytest.raises(ValueError):
            geomean([0.5, 0.5], [0.5, 0.6])

    def test_rejects_negative_value(self):
        with pytest.raises(ValueError):
            geomean([-0.1, 0.5, 0.5])


class TestTrapezoid:
    def test_constant_function(self):
        # integral of a constant 1.0 over [0, 1] is 1.0
        assert math.isclose(trapezoid([1.0, 1.0], [0.0, 1.0]), 1.0, rel_tol=1e-9)

    def test_linear_function(self):
        # integral of y = x over [0, 1] is 0.5
        assert math.isclose(trapezoid([0.0, 1.0], [0.0, 1.0]), 0.5, rel_tol=1e-9)

    def test_unsorted_x_is_sorted_internally(self):
        assert math.isclose(
            trapezoid([1.0, 0.0], [1.0, 0.0]), 0.5, rel_tol=1e-9
        )

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            trapezoid([1.0], [0.0, 1.0])

    def test_rejects_too_few_points(self):
        with pytest.raises(ValueError):
            trapezoid([1.0], [0.0])


class TestHarmonicMean:
    def test_equal_values(self):
        assert math.isclose(harmonic_mean(0.5, 0.5), 0.5, rel_tol=1e-9)

    def test_zero_and_positive_is_zero(self):
        assert harmonic_mean(0.0, 0.8) == 0.0

    def test_both_zero_is_zero(self):
        assert harmonic_mean(0.0, 0.0) == 0.0

    def test_rejects_negative(self):
        with pytest.raises(ValueError):
            harmonic_mean(-0.1, 0.5)
