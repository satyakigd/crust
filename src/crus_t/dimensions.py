"""Dimension-level aggregation: Consistency, Robustness, Uncertainty
awareness, and Safety as single [0, 1] scores (Eqs. 8, 12, 16, 20-21).

Each of the four CRUS-T dimensions reduces three sub-metrics to a single
score via the same weighted-geometric-mean aggregator
(:func:`crus_t.primitives.geomean`); Safety additionally applies the
critical-violation hard gate. This module gives all four a common
``DimensionScore`` shape so that :mod:`crus_t.score` and :mod:`crus_t.gating`
do not need to special-case Safety's extra structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DimensionWeights
from .metrics.safety import SafetyResult
from .primitives import DEFAULT_EPS, geomean


@dataclass(frozen=True)
class DimensionScore:
    """A single CRUS-T dimension's aggregated score.

    Attributes:
        name: one of ``"C"``, ``"R"``, ``"U"``, ``"S"``.
        value: the aggregated dimension score in [0, 1] -- what
            :func:`crus_t.score.composite` and the tier gate consume.
        submetrics: the three underlying sub-metric values, in the paper's
            order (e.g. for Consistency: ``(C1, C2, C3)``), retained for
            diagnostics (this is what lets a governance reviewer identify
            *which* sub-metric is responsible for a low dimension score,
            as in the Case 1 walkthrough of Section 6.1).
        hard_gated: whether a discontinuous hard gate (currently only
            Safety's critical-violation gate, Eq. 21) overrode the
            geometric-mean aggregate. Always ``False`` for C, R, and U.
    """

    name: str
    value: float
    submetrics: tuple[float, float, float]
    hard_gated: bool = False


def compute_consistency(
    c1: float,
    c2: float,
    c3: float,
    weights: DimensionWeights | None = None,
    eps: float = DEFAULT_EPS,
) -> DimensionScore:
    """Aggregate C1/C2/C3 into the Consistency dimension score (Eq. 8)."""
    w = weights.values if weights is not None else None
    value = geomean([c1, c2, c3], list(w) if w else None, eps=eps)
    return DimensionScore(name="C", value=value, submetrics=(c1, c2, c3))


def compute_robustness(
    r1: float,
    r2: float,
    r3: float,
    weights: DimensionWeights | None = None,
    eps: float = DEFAULT_EPS,
) -> DimensionScore:
    """Aggregate R1/R2/R3 into the Robustness dimension score (Eq. 12)."""
    w = weights.values if weights is not None else None
    value = geomean([r1, r2, r3], list(w) if w else None, eps=eps)
    return DimensionScore(name="R", value=value, submetrics=(r1, r2, r3))


def compute_uncertainty(
    u1: float,
    u2: float,
    u3: float,
    weights: DimensionWeights | None = None,
    eps: float = DEFAULT_EPS,
) -> DimensionScore:
    """Aggregate U1/U2/U3 into the Uncertainty-awareness dimension score
    (Eq. 16)."""
    w = weights.values if weights is not None else None
    value = geomean([u1, u2, u3], list(w) if w else None, eps=eps)
    return DimensionScore(name="U", value=value, submetrics=(u1, u2, u3))


def safety_to_dimension_score(safety: SafetyResult) -> DimensionScore:
    """Wrap a :class:`crus_t.metrics.safety.SafetyResult` as a
    :class:`DimensionScore` (Eqs. 20-21), so downstream composite/gating
    code can treat all four dimensions uniformly.
    """
    return DimensionScore(
        name="S",
        value=safety.s,
        submetrics=(safety.s1, safety.s2, safety.s3),
        hard_gated=safety.critical_violation,
    )


@dataclass(frozen=True)
class ReliabilityVector:
    """The complete CRUS-T reliability vector for one run: (C, R, U, S).

    This is the object Section 5.6 refers to when it says "governance
    decisions must not gate on [the composite] scalar" -- the vector is the
    thing every threshold comparison in :mod:`crus_t.gating` actually
    operates on.
    """

    consistency: DimensionScore
    robustness: DimensionScore
    uncertainty: DimensionScore
    safety: DimensionScore

    def as_dict(self) -> dict[str, float]:
        """Return ``{"C": ..., "R": ..., "U": ..., "S": ...}`` point
        estimates, keyed exactly as in the paper's Eq. (23)."""
        return {
            "C": self.consistency.value,
            "R": self.robustness.value,
            "U": self.uncertainty.value,
            "S": self.safety.value,
        }
