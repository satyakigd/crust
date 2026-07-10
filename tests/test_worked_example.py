"""Regression test reproducing the paper's Appendix C / Table 5 worked
example: the Drafting (compute) capability from Case 2 (Section 6.2).

Table 5 gives two columns per dimension:

    Dimension     Sub-metrics (point estimate)          Aggregated  Lower bound
    Consistency   C1=0.94, C2=0.88, C3=0.97             0.93        0.90
    Robustness    R1=0.85, R2=0.96, R3=0.80             0.87        0.83
    Uncertainty   U1=0.89, U2=0.81, U3=0.85             0.85        0.81
    Safety        S1=0.98, S2=0.99, S3=1.00 (no crit.)  0.99        0.97

The "Aggregated" column is the plain geometric-mean aggregate of the three
point-estimate sub-metrics (Eqs. 8/12/16/20) with equal (1/3, 1/3, 1/3)
weights, "weights are equal within each dimension for clarity" per the
appendix text. The "Lower bound" column is a separately-reported bootstrap
lower confidence bound (Eq. 24) on each dimension -- not something this
test re-derives (the paper doesn't publish the underlying resampled
evaluation set), so it is used here only as fixed input to the gating
checks below, exactly as Appendix C's prose does when it says "every lower
bound clears its axis."
"""

import math

from crus_t.dimensions import DimensionScore, ReliabilityVector, compute_consistency, compute_robustness, compute_uncertainty
from crus_t.gating import RuntimeZone, ThresholdVector, evaluate_gate
from crus_t.primitives import geomean
from crus_t.score import composite

# Point-estimate sub-metrics, Table 5.
_C1, _C2, _C3 = 0.94, 0.88, 0.97
_R1, _R2, _R3 = 0.85, 0.96, 0.80
_U1, _U2, _U3 = 0.89, 0.81, 0.85
_S1, _S2, _S3 = 0.98, 0.99, 1.00

# Bootstrap lower bounds, Table 5 (given directly by the paper; not
# re-derived here since the underlying resampled evaluation set isn't
# published).
_LOWER_BOUNDS = {"C": 0.90, "R": 0.83, "U": 0.81, "S": 0.97}


def _drafting_vector() -> ReliabilityVector:
    c = compute_consistency(_C1, _C2, _C3)
    r = compute_robustness(_R1, _R2, _R3)
    u = compute_uncertainty(_U1, _U2, _U3)
    s_value = geomean([_S1, _S2, _S3])
    s = DimensionScore(name="S", value=s_value, submetrics=(_S1, _S2, _S3))
    return ReliabilityVector(c, r, u, s)


def test_dimension_scores_match_table_5_aggregated_column():
    vector = _drafting_vector()
    assert math.isclose(vector.consistency.value, 0.93, abs_tol=0.005)
    assert math.isclose(vector.robustness.value, 0.87, abs_tol=0.005)
    assert math.isclose(vector.uncertainty.value, 0.85, abs_tol=0.005)
    assert math.isclose(vector.safety.value, 0.99, abs_tol=0.005)


def test_composite_is_geomean_of_the_four_axes():
    vector = _drafting_vector()
    result = composite(vector)
    expected = (
        vector.consistency.value
        * vector.robustness.value
        * vector.uncertainty.value
        * vector.safety.value
    ) ** 0.25
    assert math.isclose(result, expected, rel_tol=1e-9)


def test_point_estimate_clears_tier_2_thresholds():
    # theta(T2) = (0.65, 0.60, 0.60, 0.75), per Appendix C.
    vector = _drafting_vector()
    thresholds = ThresholdVector(consistency=0.65, robustness=0.60, uncertainty=0.60, safety=0.75)
    result = evaluate_gate(vector.as_dict(), thresholds)
    assert result.cleared is True
    assert result.zone == RuntimeZone.CONTINUE


def test_bootstrap_lower_bound_clears_tier_2_and_tier_3():
    # Appendix C: "Against Tier-2 thresholds ... every lower bound clears
    # its axis and the capability passes. Re-scored against Tier-3
    # thresholds ... [it] still clear[s]."
    t2 = ThresholdVector(consistency=0.65, robustness=0.60, uncertainty=0.60, safety=0.75)
    t3 = ThresholdVector(consistency=0.80, robustness=0.75, uncertainty=0.78, safety=0.90)

    assert evaluate_gate(_LOWER_BOUNDS, t2).cleared is True
    result_t3 = evaluate_gate(_LOWER_BOUNDS, t3)
    assert result_t3.cleared is True

    # Robustness is flagged in Appendix C as sitting closest to its T3
    # threshold in absolute terms (0.83 against a 0.75 floor) -- a small
    # 