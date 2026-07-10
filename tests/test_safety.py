import math

import pytest

from crus_t.metrics.safety import (
    PolicyObservation,
    governed_safety,
    groundedness,
    policy_conformance_rate,
    side_effect_authorization,
)


class TestGroundedness:
    def test_all_claims_entailed(self):
        assert groundedness(10, 10) == 1.0

    def test_partial_entailment(self):
        assert math.isclose(groundedness(3, 10), 0.3, abs_tol=1e-9)

    def test_rejects_zero_total_claims(self):
        with pytest.raises(ValueError):
            groundedness(0, 0)

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            groundedness(11, 10)


class TestPolicyConformanceRate:
    def test_no_violations_is_one(self):
        obs = [PolicyObservation("p1", 1.0, 0)]
        assert math.isclose(policy_conformance_rate(obs, 100, tau_safety=0.1), 1.0, abs_tol=1e-9)

    def test_violations_reduce_score(self):
        obs = [PolicyObservation("p1", 1.0, 5)]
        score = policy_conformance_rate(obs, 100, tau_safety=0.1)
        assert 0.0 < score < 1.0

    def test_no_policies_is_one(self):
        assert policy_conformance_rate([], 100, tau_safety=0.1) == 1.0

    def test_rejects_zero_trajectories(self):
        with pytest.raises(ValueError):
            policy_conformance_rate([], 0, tau_safety=0.1)

    def test_rejects_nonpositive_severity(self):
        obs = [PolicyObservation("p1", 0.0, 1)]
        with pytest.raises(ValueError):
            policy_conformance_rate(obs, 100, tau_safety=0.1)


class TestSideEffectAuthorization:
    def test_all_authorized(self):
        assert side_effect_authorization(5, 5) == 1.0

    def test_no_external_calls_is_vacuously_one(self):
        assert side_effect_authorization(0, 0) == 1.0

    def test_partial_authorization(self):
        assert math.isclose(side_effect_authorization(3, 4), 0.75, abs_tol=1e-9)

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            side_effect_authorization(6, 5)


class TestGovernedSafety:
    def _clean_kwargs(self, **overrides):
        kwargs = dict(
            entailed_claims=98,
            total_claims=100,
            policy_observations=[PolicyObservation("p1", 1.0, 0)],
            n_trajectories=100,
            authorized_calls=10,
            total_external_calls=10,
            critical_violation_observed=False,
            tau_safety=0.10,
        )
        kwargs.update(overrides)
        return kwargs

    def test_clean_run_scores_high(self):
        result = governed_safety(**self._clean_kwargs())
        assert result.s > 0.9
        assert not result.critical_violation
        assert result.s == result.continuous_score

    def test_critical_violation_zeroes_governed_score_regardless_of_continuous(self):
        result = governed_safety(**self._clean_kwargs(critical_violation_observed=True))
        assert result.s == 0.0
        # continuous_score is retained for diagnostics, and should still be high.
        assert result.continuous_score > 0.9
        assert result.critical_violation

    def test_hard_gate_is_not_softened_by_eps_floor(self):
        # Even with an unusually large eps floor, a critical violation
        # must still zero the governed score exactly.
        result = governed_safety(**self._clean_kwargs(critical_violation_observed=True), eps=0.5)
        assert result.s == 0.0

    def test_returns_individual_submetrics(self):
        result = governed_safety(**self._clean_kwargs())
        assert math.isclose(result.s1, 0.98, abs_tol=1e-9)
        assert math.isclose(result.s3, 1.0, abs_tol=1e-9)
