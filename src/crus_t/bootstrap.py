"""Bootstrap lower-confidence-bound gating -- Eq. (24), Section 5.6.

Every score CRUS-T computes is an estimate from a finite evaluation sample
and carries sampling error. For a decision with regulatory consequence,
Section 5.6 requires governance to gate on a conservative lower bound
rather than the point estimate: obtain a (1 - alpha) bootstrap confidence
interval for each dimension by resampling the evaluation set B times, and
use the lower bound of that interval -- not the point estimate -- when
evaluating the tier gate (:mod:`crus_t.gating`).

This module is deliberately generic: it takes *any* statistic function
operating on a resampled item list, so it works uniformly for a whole
dimension score or for a single sub-metric.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")

StatisticFn = Callable[[Sequence[T]], float]
"""A function that computes a statistic (e.g. a dimension score) from a
list of evaluation items. Must accept a possibly-resampled item list of
the same type as the original evaluation set."""


@dataclass(frozen=True)
class BootstrapResult:
    """Result of a bootstrap confidence-interval estimation.

    Attributes:
        point_estimate: the statistic computed on the full, unresampled
            evaluation set.
        lower_bound: the alpha/2 quantile across resamples -- this is
            ``d^L`` in Eq. (24), what the tier gate should actually
            compare against a threshold.
        upper_bound: the (1 - alpha/2) quantile, retained for reporting.
        resamples: the raw per-resample statistic values, retained for
            diagnostics (e.g. plotting the bootstrap distribution).
    """

    point_estimate: float
    lower_bound: float
    upper_bound: float
    resamples: tuple[float, ...]


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile, matching numpy's default method,
    without requiring numpy as a dependency."""
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lower_idx = int(pos)
    upper_idx = min(lower_idx + 1, len(sorted_values) - 1)
    frac = pos - lower_idx
    return sorted_values[lower_idx] * (1 - frac) + sorted_values[upper_idx] * frac


def bootstrap_lower_bound(
    items: Sequence[T],
    statistic: StatisticFn,
    *,
    resamples: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> BootstrapResult:
    """Compute a (1 - alpha) bootstrap confidence interval for ``statistic``
    over ``items``, per Eq. (24).

    Args:
        items: the evaluation set ``D`` (or any itemized data the
            ``statistic`` function knows how to consume).
        statistic: a function mapping a (resampled) item list to a single
            float score, e.g. a closure that recomputes a whole
            :class:`crus_t.dimensions.DimensionScore` value from resampled
            raw records.
        resamples: number of bootstrap resamples, ``B`` (default 1000,
            matching the paper's reference pseudocode).
        alpha: significance level; the returned interval covers
            ``(1 - alpha)`` of the bootstrap distribution (default 0.05,
            i.e. a 95% interval).
        seed: optional seed for reproducibility. Governance evidence packs
            should record the seed used to produce a reported bound.

    Returns:
        A :class:`BootstrapResult` whose ``lower_bound`` is ``d^L``.

    Raises:
        ValueError: if ``items`` is empty, ``resamples`` < 1, or ``alpha``
            is not in (0, 1).
    """
    if not items:
        raise ValueError("items must be non-empty")
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")

    rng = random.Random(seed)
    n = len(items)
    point_estimate = statistic(items)

    values: list[float] = []
    for _ in range(resamples):
        resample = [items[rng.randrange(n)] for _ in range(n)]
        values.append(statistic(resample))

    values.sort()
    lower = _quantile(values, alpha / 2)
    upper = _quantile(values, 1 - alpha / 2)

    return BootstrapResult(
        point_estimate=point_estimate,
        lower_bound=lower,
        upper_bound=upper,
        resamples=tuple(values),
    )


def summary_stats(values: Sequence[float]) -> dict[str, float]:
    """Small convenience helper: mean/stdev/min/max of a bootstrap
    distribution, useful for evidence-pack reporting."""
    if not values:
        raise ValueError("values must be non-empty")
    return {
        "mean": statistics.mean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }
