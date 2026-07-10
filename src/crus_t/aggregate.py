"""Rolling up many per-run CRUS-T scores into a batch/portfolio view.

This is the second half of the "run-specific scores that can be later
aggregated" design: :mod:`crus_t.run` produces one :class:`RunScore` per
evaluation run; this module combines many of them -- across time, across a
capability, or across a whole portfolio -- into a single
:class:`AggregateScore` suitable for the kind of longitudinal, population-
level monitoring the paper assigns to the Accountability stage of the IDEA
lifecycle (Section 3.1: "is the population of trajectories still behaving
as expected?").

Aggregation here is deliberately simple and statistics-only (means, mins,
rates) rather than re-deriving a new bootstrap CI across runs -- each
individual :class:`RunScore` is expected to already carry its own
regulatory-grade lower bound where one was needed (Eq. 24). What this
module adds is trend and stability across runs, which is a different
question from within-run sampling error.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from .gating import RuntimeZone
from .run import RunScore

_AXES = ("consistency", "robustness", "uncertainty", "safety")


@dataclass(frozen=True)
class AxisSummary:
    """Summary statistics for one axis (C, R, U, or S) across a set of runs."""

    mean: float
    min: float
    max: float
    stdev: float


@dataclass(frozen=True)
class AggregateScore:
    """A rollup of many :class:`crus_t.run.RunScore` objects.

    Attributes:
        n_runs: number of runs included.
        capability_id: the capability these runs belong to, or ``"mixed"``
            if the input spanned more than one capability.
        axis_summaries: per-axis (C/R/U/S) summary statistics, keyed
            ``"consistency"``, ``"robustness"``, ``"uncertainty"``,
            ``"safety"``.
        composite_summary: summary statistics of the composite score
            across runs.
        escalation_rate: fraction of runs (with a gate result) whose zone
            was :attr:`crus_t.gating.RuntimeZone.ESCALATE`.
        containment_rate: fraction of runs (with a gate result) whose zone
            was :attr:`crus_t.gating.RuntimeZone.CONTAIN`.
        clearance_rate: fraction of runs (with a gate result) that cleared
            their tier (``GateResult.cleared``).
        time_range: ``(earliest_timestamp, latest_timestamp)`` across the
            included runs.
        worst_run_id: the ``run_id`` of the run with the lowest composite
            score, useful as a starting point for drill-down.
    """

    n_runs: int
    capability_id: str
    axis_summaries: dict[str, AxisSummary]
    composite_summary: AxisSummary
    escalation_rate: float
    containment_rate: float
    clearance_rate: float
    time_range: tuple[float, float]
    worst_run_id: str | None


def _summarize(values: Sequence[float]) -> AxisSummary:
    return AxisSummary(
        mean=statistics.mean(values),
        min=min(values),
        max=max(values),
        stdev=statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def aggregate_run_scores(scores: Sequence[RunScore]) -> AggregateScore:
    """Roll up a sequence of :class:`RunScore` into one
    :class:`AggregateScore`.

    Callers wanting a per-capability breakdown should group runs by
    ``capability_id`` themselves (e.g. with :func:`itertools.groupby` on a
    sorted sequence, or a simple dict-of-lists) and call this function once
    per group -- keeping the grouping decision with the caller avoids this
    library imposing an opinion on how capabilities are named or nested.

    Args:
        scores: the runs to aggregate. Must be non-empty.

    Raises:
        ValueError: if ``scores`` is empty.
    """
    if not scores:
        raise ValueError("scores must be non-empty")

    capability_ids = {s.capability_id for s in scores}
    capability_id = capability_ids.pop() if len(capability_ids) == 1 else "mixed"

    axis_values: dict[str, list[float]] = {axis: [] for axis in _AXES}
    for s in scores:
        axis_values["consistency"].append(s.vector.consistency.value)
        axis_values["robustness"].append(s.vector.robustness.value)
        axis_values["uncertainty"].append(s.vector.uncertainty.value)
        axis_values["safety"].append(s.vector.safety.value)

    axis_summaries = {axis: _summarize(vals) for axis, vals in axis_values.items()}
    composite_summary = _summarize([s.composite for s in scores])

    gated = [s for s in scores if s.gate is not None]
    if gated:
        escalation_rate = sum(1 for s in gated if s.gate.zone == RuntimeZone.ESCALATE) / len(gated)
        containment_rate = sum(1 for s in gated if s.gate.zone == RuntimeZone.CONTAIN) / len(gated)
        clearance_rate = sum(1 for s in gated if s.gate.cleared) / len(gated)
    else:
        escalation_rate = 0.0
        containment_rate = 0.0
        clearance_rate = 0.0

    timestamps = [s.timestamp for s in scores]
    worst_run = min(scores, key=lambda s: s.composite)

    return AggregateScore(
        n_runs=len(scores),
        capability_id=capability_id,
        axis_summaries=axis_summaries,
        composite_summary=composite_summary,
        escalation_rate=escalation_rate,
        containment_rate=containment_rate,
        clearance_rate=clearance_rate,
        time_range=(min(timestamps), max(timestamps)),
        worst_run_id=worst_run.run_id,
    )


def group_by_capability(scores: Sequence[RunScore]) -> dict[str, list[RunScore]]:
    """Group runs by ``capability_id``, preserving input order within each
    group. A small convenience for the common case of wanting a
    per-capability :class:`AggregateScore` (Section 4's capability-level
    portfolio view, Section 8's "portfolio-level and aggregate risk"
    limitation).
    """
    groups: dict[str, list[RunScore]] = {}
    for s in scores:
        groups.setdefault(s.capability_id, []).append(s)
    return groups
