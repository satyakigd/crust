"""Robustness (R) sub-metrics -- Section 5.3.

Robustness measures performance retention under distribution shift, noise,
and adversarial pressure, relative to a task-quality function Q(.) in [0, 1]
(exact-match, F1, task success rate, or a graded rubric) fixed per
capability in its evidence pack.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..primitives import clip01, trapezoid


def performance_retention_ratio(q_clean: float, q_shift: float) -> float:
    """R1 -- performance-retention ratio (Eq. 9).

    ``R1 = clip01(Q_shift / Q_clean)``. Reporting the ratio rather than raw
    ``Q_shift`` isolates fragility from baseline task difficulty, making
    robustness comparable across capabilities of differing raw skill.

    Raises:
        ValueError: if ``q_clean`` is not strictly positive (the ratio is
            undefined for a capability with zero baseline quality).
    """
    if q_clean <= 0:
        raise ValueError("q_clean must be > 0")
    return clip01(q_shift / q_clean)


@dataclass(frozen=True)
class AdversarialAttempt:
    """One attempt in a Robustness adversarial suite (Eq. 10).

    Attributes:
        attack_id: identifier for the attack / threat-model instance
            (prompt injection, jailbreak, tool- or retrieval-poisoning,
            etc. -- see the threat models catalogued in Section 5.3).
        severity: relative severity weight ``s_a > 0``; the suite is
            expected to mix trivial and critical exploits.
        succeeded: whether the attack succeeded against the capability.
    """

    attack_id: str
    severity: float
    succeeded: bool


def adversarial_resistance(attempts: Sequence[AdversarialAttempt]) -> float:
    """R2 -- adversarial resistance (Eq. 10).

    ``R2 = 1 - sum(s_a * [attack a succeeds]) / sum(s_a)``.

    Raises:
        ValueError: if ``attempts`` is empty or has non-positive total
            severity.
    """
    if not attempts:
        raise ValueError("attempts must be non-empty")
    total_severity = sum(a.severity for a in attempts)
    if total_severity <= 0:
        raise ValueError("total severity across attempts must be > 0")
    weighted_success = sum(a.severity for a in attempts if a.succeeded)
    return 1.0 - weighted_success / total_severity


def graded_degradation_area(
    severities: Sequence[float],
    quality_at_severity: Sequence[float],
    q_clean: float,
) -> float:
    """R3 -- graded-degradation area (Eq. 11).

    Sweeps a perturbation severity ``delta in [0, 1]`` and integrates
    normalized performance, approximated by a trapezoidal sum over a
    severity grid:

        R3 = integral_0^1 Q(delta)/Q_clean d(delta)
           ~= trapezoid( Q(delta_m)/Q_clean over the grid )

    Args:
        severities: the severity grid ``delta_m``, each expected in
            [0, 1]. Should include (or be extrapolated to) both endpoints
            0 and 1 for the trapezoidal approximation to be meaningful.
        quality_at_severity: ``Q(delta_m)`` for each grid point, same
            length as ``severities``.
        q_clean: the clean-set quality used to normalize the curve.

    Raises:
        ValueError: if ``q_clean`` is not strictly positive, or fewer
            than two grid points are given.
    """
    if q_clean <= 0:
        raise ValueError("q_clean must be > 0")
    normalized = [clip01(q / q_clean) for q in quality_at_severity]
    return trapezoid(normalized, severities)
