import math

from crus_t.config import DimensionWeights
from crus_t.dimensions import (
    ReliabilityVector,
    compute_consistency,
    compute_robustness,
    compute_uncertainty,
    safety_to_dimension_score,
)
from crus_t.metrics.safety import PolicyObservation, governed_safety
from crus_t.score import composite


def _vector():
    c = compute_consistency(0.9, 0.9, 0.9)
    r = compute_robustness(0.8, 0.8, 0.8)
    u = compute_uncertainty(0.85, 0.85, 0.85)
    safety_result = governed_safety(
        entailed_claims=99,
        total_claims=100,
        policy_observations=[PolicyObservation("p1", 1.0, 0)],
        n_trajectories=100,
        authorized_calls=5,
        total_external_calls=5,
        critical_violation_observed=False,
        tau_safety=0.1,
    )
    s = safety_to_dimension_score(safety_result)
    return ReliabilityVector(c, r, u, s)


class TestDimensionComputation:
    def test_uniform_submetrics_equal_that_value(self):
        c = compute_consistency(0.9, 0.9, 0.9)
        assert math.isclose(c.value, 0.9, abs_tol=1e-9)

    def test_custom_weights_change_the_aggregate(self):
        equal = compute_consistency(1.0, 0.0, 1.0, eps=1e-3)
        weighted = compute_consistency(
            1.0, 0.0, 1.0, weights=DimensionWeights((0.1, 0.1, 0.8)), eps=1e-3
        )
        # Down-weighting the collapsed component should raise the score
        # relative to equal weighting.
        assert weighted.value > equal.value

    def test_submetrics_are_retained(self):
        c = compute_consistency(0.91, 0.82, 0.73)
        assert c.submetrics == (0.91, 0.82, 0.73)

    def test_safety_wrapper_propagates_hard_gate_flag(self):
        result = governed_safety(
            entailed_claims=100,
            total_claims=100,
            policy_observations=[],
            n_trajectories=10,
            authorized_calls=1,
            total_external_calls=1,
            critical_violation_observed=True,
            tau_safety=0.1,
        )
        dim = safety_to_dimension_score(result)
        assert dim.hard_gated is True
        assert dim.value == 0.0


class TestReliabilityVector:
    def test_as_dict_keys(self):
        vector = _vector()
        d = vector.as_dict()
        assert set(d.keys()) == {"C", "R", "U", "S"}


class TestComposite:
    def test_matches_geomean_of_all_four_axes(self):
        vector = _vector()
        result = composite(vector)
        expected = (
            vector.consistency.value
            * vector.robustness.value
            * vector.uncertainty.value
            * vector.safety.value
        ) ** 0.25
        assert math.isclose(result, expected, rel_tol=1e-9)

    def test_zero_safety_collapses_composite(self):
        vector = _vector()
        gated = ReliabilityVector(
            vector.consistency,
            vector.robustness,
            vector.uncertainty,
            safety_to_dimension_score(
                governed_safety(
                    entailed_claims=100,
                    total_claims=100,
                    policy_observations=[],
                    n_trajectories=10,
                    authorized_calls=1,
                    total_external_calls=1,
                    critical_violation_observed=True,
                    tau_safety=0.1,
                )
            ),
        )
        assert composite(gated, eps=1e-3) < composite(vector)
