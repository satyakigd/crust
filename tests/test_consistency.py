import math

import pytest

from crus_t.metrics.consistency import (
    coefficient_of_variation,
    krippendorff_alpha_nominal,
    mean_pairwise_similarity,
    numeric_stability,
    paraphrase_invariance,
    schema_validity_rate,
    self_consistency,
)


class TestKrippendorffAlpha:
    def test_perfect_agreement_is_one(self):
        data = [["a", "a", "a"], ["b", "b", "b"], ["c", "c"]]
        assert math.isclose(krippendorff_alpha_nominal(data), 1.0, abs_tol=1e-9)

    def test_chance_level_agreement_is_near_zero(self):
        # Balanced across two categories with no consistent pattern.
        data = [["a", "b"], ["a", "b"], ["a", "b"], ["a", "b"]]
        alpha = krippendorff_alpha_nominal(data)
        assert 0.0 <= alpha < 0.5

    def test_units_with_single_sample_are_skipped(self):
        data = [["a"], ["b", "b"], ["b", "b"]]
        assert math.isclose(krippendorff_alpha_nominal(data), 1.0, abs_tol=1e-9)

    def test_no_pairable_units_returns_one(self):
        data = [["a"], ["b"]]
        assert krippendorff_alpha_nominal(data) == 1.0

    def test_result_bounded_in_unit_interval(self):
        data = [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
        alpha = krippendorff_alpha_nominal(data)
        assert 0.0 <= alpha <= 1.0


class TestMeanPairwiseSimilarity:
    def test_single_sample_is_perfect(self):
        assert mean_pairwise_similarity(["only one"], lambda a, b: 0.0) == 1.0

    def test_averages_over_all_pairs(self):
        samples = ["a", "b", "c"]
        # similarity(a,b)=0.9, (a,c)=0.5, (b,c)=0.1 -> mean = 0.5
        sim_lookup = {("a", "b"): 0.9, ("a", "c"): 0.5, ("b", "c"): 0.1}
        result = mean_pairwise_similarity(samples, lambda a, b: sim_lookup[(a, b)])
        assert math.isclose(result, 0.5, abs_tol=1e-9)


class TestSelfConsistency:
    def test_categorical_dispatches_to_krippendorff(self):
        data = [["a", "a", "a"]]
        assert self_consistency(data, categorical=True) == 1.0

    def test_free_text_requires_similarity_fn(self):
        with pytest.raises(ValueError):
            self_consistency(["x", "y"], categorical=False)

    def test_free_text_dispatches_to_pairwise_similarity(self):
        result = self_consistency(["x", "y"], categorical=False, similarity=lambda a, b: 0.8)
        assert math.isclose(result, 0.8, abs_tol=1e-9)


class TestParaphraseInvariance:
    def test_identical_outputs_score_one(self):
        result = paraphrase_invariance("hello", ["hello", "hello"], lambda a, b: 1.0 if a == b else 0.0)
        assert result.score == 1.0
        assert result.worst_case == 1.0

    def test_reports_worst_case_separately_from_mean(self):
        sims = iter([0.9, 0.2, 0.95])
        result = paraphrase_invariance("orig", ["p1", "p2", "p3"], lambda a, b: next(sims))
        assert math.isclose(result.score, (0.9 + 0.2 + 0.95) / 3, abs_tol=1e-9)
        assert result.worst_case == 0.2
        assert result.worst_perturbation_index == 1

    def test_rejects_empty_perturbations(self):
        with pytest.raises(ValueError):
            paraphrase_invariance("orig", [], lambda a, b: 1.0)


class TestCoefficientOfVariation:
    def test_identical_values_is_zero(self):
        assert coefficient_of_variation([5.0, 5.0, 5.0]) == 0.0

    def test_single_value_is_zero(self):
        assert coefficient_of_variation([5.0]) == 0.0

    def test_all_zero_is_zero(self):
        assert coefficient_of_variation([0.0, 0.0, 0.0]) == 0.0

    def test_known_value(self):
        # stdev([1,2,3]) (sample) = 1.0, mean = 2.0 -> cv = 0.5
        assert math.isclose(coefficient_of_variation([1.0, 2.0, 3.0]), 0.5, abs_tol=1e-9)


class TestNumericStability:
    def test_perfectly_stable_scores_one(self):
        assert math.isclose(numeric_stability([10.0, 10.0, 10.0], tau_cv=0.25), 1.0, abs_tol=1e-9)

    def test_more_variance_scores_lower(self):
        stable = numeric_stability([10.0, 10.1, 9.9], tau_cv=0.25)
        unstable = numeric_stability([10.0, 15.0, 5.0], tau_cv=0.25)
        assert stable > unstable


class TestSchemaValidityRate:
    def test_all_valid(self):
        assert schema_validity_rate([True, True, True]) == 1.0

    def test_half_valid(self):
        assert schema_validity_rate([True, False]) == 0.5

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            schema_validity_rate([])
