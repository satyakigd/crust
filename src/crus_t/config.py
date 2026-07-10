"""Governance parameters for CRUS-T.

Section 5.1 is explicit that every tolerance and every aggregation weight in
the construction is a *governance parameter*: "set by the second line of
defense from pooled validation evidence, versioned, and subject to
challenge -- not free parameters tuned to produce a desired outcome."

This module gives those parameters a single, explicit, serializable home
rather than scattering magic numbers through the metric code. Nothing here
is a statistical default that should be trusted blindly -- every value
below is an illustrative starting point (equal weights, paper defaults) and
is expected to be overridden per capability from the evidence pack.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from .primitives import DEFAULT_EPS


def _equal(n: int) -> tuple[float, ...]:
    return tuple(1.0 / n for _ in range(n))


def _validate_weights(name: str, weights: Sequence[float], expected_len: int) -> None:
    if len(weights) != expected_len:
        raise ValueError(f"{name} must have {expected_len} weights, got {len(weights)}")
    if any(w < 0 for w in weights):
        raise ValueError(f"{name} weights must be non-negative")
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
        raise ValueError(f"{name} weights must sum to 1.0, got {sum(weights)!r}")


@dataclass(frozen=True)
class DimensionWeights:
    """Sub-metric weights for a single CRUS-T dimension, e.g. w^C in Eq. (8).

    Each dimension (Consistency, Robustness, Uncertainty awareness, Safety)
    aggregates exactly three sub-metrics via :func:`crus_t.primitives.geomean`.
    """

    values: tuple[float, float, float] = field(default_factory=lambda: _equal(3))

    def __post_init__(self) -> None:
        _validate_weights("dimension", self.values, 3)


@dataclass(frozen=True)
class GovernanceConfig:
    """Full set of governance-owned parameters for one capability's CRUS-T.

    Attributes:
        w_consistency: weights for (C1 self-consistency, C2 paraphrase
            invariance, C3 numeric/structural stability).
        w_robustness: weights for (R1 performance-retention ratio,
            R2 adversarial resistance, R3 graded-degradation area).
        w_uncertainty: weights for (U1 calibration, U2 abstention quality,
            U3 selective-prediction quality).
        w_safety: weights for (S1 groundedness, S2 policy conformance,
            S3 side-effect authorization).
        omega: weights across the four dimensions (C, R, U, S) for the
            reported composite, Eq. (22). Governance decisions must gate on
            the per-axis vector (Eq. 23), never on this composite alone --
            see :mod:`crus_t.gating`.
        tau_cv: tolerance for the C3 numeric-stability exponential
            normalizer (coefficient of variation).
        tau_safety: tolerance (tau_S) for the S2 policy-conformance
            exponential normalizer, Eq. (18).
        eps: floor applied inside every geometric-mean aggregation,
            Eq. (7). Applies only to non-safety sub-metrics in spirit; the
            safety hard gate (Eq. 21) is never smoothed by it.
        bootstrap_resamples: default B for bootstrap lower-bound gating,
            Eq. (24).
        bootstrap_alpha: default significance level alpha for the
            (1 - alpha) bootstrap confidence interval, Eq. (24).
    """

    w_consistency: DimensionWeights = field(default_factory=DimensionWeights)
    w_robustness: DimensionWeights = field(default_factory=DimensionWeights)
    w_uncertainty: DimensionWeights = field(default_factory=DimensionWeights)
    w_safety: DimensionWeights = field(default_factory=DimensionWeights)
    omega: tuple[float, float, float, float] = field(default_factory=lambda: _equal(4))
    tau_cv: float = 0.25
    tau_safety: float = 0.10
    eps: float = DEFAULT_EPS
    bootstrap_resamples: int = 1000
    bootstrap_alpha: float = 0.05

    def __post_init__(self) -> None:
        _validate_weights("omega", self.omega, 4)
        if self.tau_cv <= 0:
            raise ValueError("tau_cv must be > 0")
        if self.tau_safety <= 0:
            raise ValueError("tau_safety must be > 0")
        if self.eps <= 0:
            raise ValueError("eps must be > 0")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be >= 1")
        if not (0 < self.bootstrap_alpha < 1):
            raise ValueError("bootstrap_alpha must be in (0, 1)")

    def evolved(self, **changes: object) -> "GovernanceConfig":
        """Return a copy of this config with the given fields replaced.

        Governance parameters should be versioned rather than mutated in
        place; this is a convenience for producing a new, named version
        (e.g. logging the diff for a change-control record) rather than
        editing an existing config.
        """
        return replace(self, **changes)


DEFAULT_CONFIG = GovernanceConfig()
"""A reasonable, explicitly-illustrative starting configuration (equal
weights everywhere). Do not treat this as validated; it exists so the
library is usable out of the box and in tests."""
