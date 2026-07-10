import statistics

import pytest

from crus_t.bootstrap import bootstrap_lower_bound


def _mean(items):
    return statistics.mean(items)


class TestBootstrapLowerBound:
    def test_point_estimate_is_exact_mean(self):
        items = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = bootstrap_lower_bound(items, _mean, resamples=200, seed=42)
        assert result.point_estimate == 3.0

    def test_lower_bound_is_at_or_below_point_estimate(self):
        items = [0.9, 0.85, 0.95, 0.8, 0.92, 0.88]
        result = bootstrap_lower_bound(items, _mean, resamples=500, seed=1)
        assert result.lower_bound <= result.point_estimate <= result.upper_bound

    def test_larger_sample_gives_tighter_interval(self):
        small = [0.9, 0.7]
        large = [0.9, 0.85, 0.88, 0.91, 0.87, 0.86, 0.9, 0.89, 0.7, 0.92] * 3
        small_result = bootstrap_lower_bound(small, _mean, resamples=500, seed=7)
        large_result = bootstrap_lower_bound(large, _mean, resamples=500, seed=7)
        small_width = small_result.upper_bound - small_result.lower_bound
        large_width = large_result.upper_bound - large_result.lower_bound
        assert large_width < small_width

    def test_reproducible_with_seed(self):
        items = [0.5, 0.6, 0.7, 0.8]
        r1 = bootstrap_lower_bound(items, _mean, resamples=100, seed=123)
        r2 = bootstrap_lower_bound(items, _mean, resamples=100, seed=123)
        assert r1.lower_bound == r2.lower_bound
        assert r1.resamples == r2.resamples

    def test_rejects_empty_items(self):
        with pytest.raises(ValueError):
            bootstrap_lower_bound([], _mean)

    def test_rejects_bad_alpha(self):
        with pytest.raises(ValueError):
            bootstrap_lower_bound([1.0, 2.0], _mean, alpha=1.5)

    def test_resamples_length_matches_b(self):
        result = bootstrap_lower_bound([1.0, 2.0, 3.0], _mean, resamples=50, seed=1)
        assert len(result.resamples) == 50
