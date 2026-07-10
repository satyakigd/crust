"""Normalization and aggregation primitives.

Implements Section 5.1 ("Design principles and normalization primitives") of
Ghosh Dastidar, *Proportionate Governance in Practice: An IDEA-CRUS-T
Framework for Risk-Tiered, Runtime-Governed AI Systems in Financial
Services*.

Every raw measurement in CRUS-T is mapped onto a "quality" in [0, 1], with 1
being ideal, using one of two normalizers (:func:`clip01`, :func:`q_exp`),
and every dimension aggregates its sub-metrics with the collapse-sensitive
weighted geometric mean :func:`geomean` (Eq. 7).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

DEFAULT_EPS = 1e-3
"""Default floor applied inside :func:`geomean` (paper default, Eq. 7)."""


def clip01(value: float) -> float:
    """Clip a bounded quantity to the unit interval [0, 1].

    Implements Eq. (5): ``clip^1_0(v) = min(1, max(0, v))``.
    """
    return min(1.0, max(0.0, value))


def q_exp(error: float, tau: float) -> float:
    """Exponential normalizer for an error-like quantity ``e >= 0``.

    Implements Eq. (6): ``q(e; tau) = exp(-e / tau)``.

    ``tau`` is a governance-defined tolerance: the error value at which
    quality has fallen to approximately 0.37. Both ``tau`` and the weights
    passed to :func:`geomean` are governance parameters in the sense of
    Section 5.1 -- they should be versioned and owned by the second line of
    defense, not tuned freely to produce a desired score.

    Raises:
        ValueError: if ``tau`` is not strictly positive.
    """
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau!r}")
    if error < 0:
        raise ValueError(f"error must be >= 0, got {error!r}")
    return math.exp(-error / tau)


def geomean(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
    eps: float = DEFAULT_EPS,
) -> float:
    """Collapse-sensitive weighted geometric mean.

    Implements Eq. (7):

        G(m; w) = exp( sum_i  w_i * ln( max(m_i, eps) ) )

    The geometric mean is used deliberately in place of the arithmetic mean
    throughout CRUS-T: it is bounded above by the arithmetic mean and
    collapses toward zero if any single sub-metric collapses, so a
    capability that is strong on every axis but catastrophic on one cannot
    be rescued by averaging. The ``eps`` floor exists only to stop a single
    noisy *non-safety* sub-metric reading exactly zero from taking the
    entire aggregate to zero; it must never be applied to the safety hard
    gate (see :func:`crus_t.metrics.safety.governed_safety`), which is
    discontinuous by design.

    Args:
        values: sub-metric values, each expected in [0, 1] (values are
            floored at ``eps`` before the log, so values below zero will
            raise rather than silently clip -- callers should normalize
            first with :func:`clip01` or :func:`q_exp`).
        weights: non-negative weights, same length as ``values``. Must sum
            to (approximately) 1. Defaults to equal weights.
        eps: floor applied before taking the log of each value (default
            ``1e-3``, per the paper).

    Returns:
        The weighted geometric mean, in [0, 1].

    Raises:
        ValueError: if ``values`` is empty, lengths mismatch, any value is
            negative, any weight is negative, or weights do not sum to ~1.
    """
    if not values:
        raise ValueError("values must be non-empty")
    if weights is None:
        weights = [1.0 / len(values)] * len(values)
    if len(values) != len(weights):
        raise ValueError(
            f"values and weights must have the same length "
            f"(got {len(values)} and {len(weights)})"
        )
    if any(v < 0 for v in values):
        raise ValueError("values must be non-negative")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    weight_sum = sum(weights)
    if not math.isclose(weight_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {weight_sum!r}")

    log_sum = sum(w * math.log(max(v, eps)) for w, v in zip(weights, values))
    return math.exp(log_sum)


def trapezoid(y_values: Sequence[float], x_values: Sequence[float]) -> float:
    """Trapezoidal-rule approximation of the integral of ``y`` over ``x``.

    Used for the graded-degradation area sub-metric R3 (Eq. 11), which
    approximates ``integral_0^1 Q(delta)/Q_clean d(delta)`` as a trapezoidal
    sum over a severity grid.
    """
    if len(y_values) != len(x_values):
        raise ValueError("y_values and x_values must have the same length")
    if len(y_values) < 2:
        raise ValueError("need at least two points to integrate")
    pairs = sorted(zip(x_values, y_values))
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        total += (x1 - x0) * (y0 + y1) / 2.0
    return total


def harmonic_mean(a: float, b: float) -> float:
    """Harmonic mean of two non-negative numbers, 0.0 if both are 0.

    Used for the U2 abstention-quality sub-metric (Eq. 14), which combines
    abstention precision and recall so that neither an always-abstain nor a
    never-abstain policy can score well.
    """
    if a < 0 or b < 0:
        raise ValueError("a and b must be non-negative")
    if a + b == 0:
        return 0.0
    return 2 * a * b / (a + b)
