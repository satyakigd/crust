"""crus-t: a normalized, programmatically computable runtime reliability
score for agentic AI.

Reference implementation of the CRUS-T score from Ghosh Dastidar,
*Proportionate Governance in Practice: An IDEA-CRUS-T Framework for
Risk-Tiered, Runtime-Governed AI Systems in Financial Services* (Section 5
and Appendix B).

Typical usage -- compute one run's reliability vector from already-observed
sub-metrics, gate it against a tier's thresholds, and later aggregate many
runs:

    >>> from crus_t import (
    ...     compute_consistency, compute_robustness, compute_uncertainty,
    ...     safety_to_dimension_score, ReliabilityVector,
    ...     governed_safety, PolicyObservation,
    ...     composite, make_run_score,
    ...     ThresholdVector, evaluate_gate,
    ... )
    >>> c = compute_consistency(0.94, 0.88, 0.97)
    >>> r = compute_robustness(0.85, 0.96, 0.80)
    >>> u = compute_uncertainty(0.89, 0.81, 0.85)
    >>> safety_result = governed_safety(
    ...     entailed_claims=98, total_claims=100,
    ...     policy_observations=[PolicyObservation("no_stale_citation", 1.0, 1)],
    ...     n_trajectories=100,
    ...     authorized_calls=10, total_external_calls=10,
    ...     critical_violation_observed=False,
    ...     tau_safety=0.10,
    ... )
    >>> s = safety_to_dimension_score(safety_result)
    >>> vector = ReliabilityVector(c, r, u, s)
    >>> run = make_run_score(run_id="run-1", capability_id="drafting", vector=vector)
    >>> thresholds = ThresholdVector(consistency=0.65, robustness=0.60, uncertainty=0.60, safety=0.75)
    >>> gate = evaluate_gate(vector.as_dict(), thresholds)

See the ``examples/`` directory for a full worked example reproducing
Appendix C of the paper, and each module's docstring for the equation it
implements.
"""

from .aggregate import AggregateScore, AxisSummary, aggregate_run_scores, group_by_capability
from .bootstrap import BootstrapResult, bootstrap_lower_bound
from .config import DEFAULT_CONFIG, DimensionWeights, GovernanceConfig
from .dimensions import (
    DimensionScore,
    ReliabilityVector,
    compute_consistency,
    compute_robustness,
    compute_uncertainty,
    safety_to_dimension_score,
)
from .gating import GateResult, RuntimeZone, ThresholdVector, evaluate_gate, tier_pass
from .metrics.consistency import (
    PerturbationInvarianceResult,
    coefficient_of_variation,
    krippendorff_alpha_nominal,
    mean_pairwise_similarity,
    numeric_stability,
    paraphrase_invariance,
    schema_validity_rate,
    self_consistency,
)
from .metrics.robustness import (
    AdversarialAttempt,
    adversarial_resistance,
    graded_degradation_area,
    performance_retention_ratio,
)
from .metrics.safety import (
    PolicyObservation,
    SafetyResult,
    governed_safety,
    groundedness,
    policy_conformance_rate,
    side_effect_authorization,
)
from .metrics.uncertainty import (
    AbstentionQualityResult,
    CalibrationResult,
    SelectivePredictionResult,
    abstention_quality,
    calibration,
    selective_prediction,
)
from .primitives import clip01, geomean, harmonic_mean, q_exp, trapezoid
from .run import RunScore, make_run_score
from .score import composite

__version__ = "0.1.3"

__all__ = [
    "__version__",
    # primitives
    "clip01",
    "q_exp",
    "geomean",
    "trapezoid",
    "harmonic_mean",
    # config
    "GovernanceConfig",
    "DimensionWeights",
    "DEFAULT_CONFIG",
    # consistency (C)
    "self_consistency",
    "krippendorff_alpha_nominal",
    "mean_pairwise_similarity",
    "paraphrase_invariance",
    "PerturbationInvarianceResult",
    "coefficient_of_variation",
    "numeric_stability",
    "schema_validity_rate",
    # robustness (R)
    "performance_retention_ratio",
    "adversarial_resistance",
    "AdversarialAttempt",
    "graded_degradation_area",
    # uncertainty (U)
    "calibration",
    "CalibrationResult",
    "abstention_quality",
    "AbstentionQualityResult",
    "selective_prediction",
    "SelectivePredictionResult",
    # safety (S)
    "groundedness",
    "policy_conformance_rate",
    "PolicyObservation",
    "side_effect_authorization",
    "governed_safety",
    "SafetyResult",
    # dimensions / composite
    "DimensionScore",
    "ReliabilityVector",
    "compute_consistency",
    "compute_robustness",
    "compute_uncertainty",
    "safety_to_dimension_score",
    "composite",
    # bootstrap
    "bootstrap_lower_bound",
    "BootstrapResult",
    # gating
    "ThresholdVector",
    "RuntimeZone",
    "GateResult",
    "evaluate_gate",
    "tier_pass",
    # run scoring + aggregation
    "RunScore",
    "make_run_score",
    "AggregateScore",
    "AxisSummary",
    "aggregate_run_scores",
    "group_by_capability",
]
