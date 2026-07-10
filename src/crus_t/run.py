"""The per-run CRUS-T result: the unit this library is designed to produce
one of per evaluation run, and that :mod:`crus_t.aggregate` later rolls up
across many runs.

A "run" here is deliberately left generic -- it can be a single execution
trajectory (for the synchronous safety checks of Section 5.8), a
micro-batch (for the asynchronous calibration/groundedness checks), or a
full offline evaluation sweep (for the batch metrics that feed the tier
gate, Eq. 23). What every run produces, regardless of evaluation mode, is
the same shape: a reliability vector, a composite, and optionally a gate
result -- :class:`RunScore`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .dimensions import ReliabilityVector
from .gating import GateResult
from .score import composite as compute_composite


@dataclass(frozen=True)
class RunScore:
    """A single run's full CRUS-T result.

    Attributes:
        run_id: caller-assigned identifier for this run (e.g. a trajectory
            ID, a batch ID, or an evaluation-sweep ID).
        capability_id: identifier for the capability being scored (Section
            4's unit of validation and reuse -- e.g. ``"sar-filing"`` or
            ``"retrieval"`` from the Case 2 walkthrough).
        vector: the (C, R, U, S) reliability vector, Eq. (23).
        composite: the reported CRUS-T composite, Eq. (22). A reporting
            number only -- see :mod:`crus_t.score`.
        gate: the tier-gate outcome for this run, if one was evaluated
            (:func:`crus_t.gating.evaluate_gate`). ``None`` if this run was
            scored without a threshold vector on hand (e.g. a pure
            reporting run with no tier assigned yet).
        timestamp: unix timestamp the score was computed, defaults to now.
        metadata: free-form caller data (model version, evaluation-set
            hash, config version, etc.) -- useful for audit trails and for
            grouping in :func:`crus_t.aggregate.aggregate_run_scores`.
    """

    run_id: str
    capability_id: str
    vector: ReliabilityVector
    composite: float
    gate: GateResult | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """Flat, JSON-serializable representation, e.g. for logging to a
        telemetry sink or evidence-pack store."""
        d: dict[str, object] = {
            "run_id": self.run_id,
            "capability_id": self.capability_id,
            "timestamp": self.timestamp,
            "consistency": self.vector.consistency.value,
            "robustness": self.vector.robustness.value,
            "uncertainty": self.vector.uncertainty.value,
            "safety": self.vector.safety.value,
            "composite": self.composite,
            "metadata": dict(self.metadata),
        }
        if self.gate is not None:
            d["zone"] = self.gate.zone.value
            d["cleared"] = self.gate.cleared
            d["breached_axes"] = list(self.gate.breached_axes)
            d["escalated_axes"] = list(self.gate.escalated_axes)
        return d


def make_run_score(
    *,
    run_id: str,
    capability_id: str,
    vector: ReliabilityVector,
    omega: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    eps: float = 1e-3,
    gate: GateResult | None = None,
    metadata: dict[str, object] | None = None,
) -> RunScore:
    """Convenience constructor: compute the composite from ``vector`` and
    assemble a :class:`RunScore` in one call.
    """
    return RunScore(
        run_id=run_id,
        capability_id=capability_id,
        vector=vector,
        composite=compute_composite(vector, omega, eps=eps),
        gate=gate,
        metadata=dict(metadata) if metadata else {},
    )
