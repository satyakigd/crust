"""Tier gating: threshold vectors, tier clearance, and runtime zones.

Implements Section 5.6 (the tier gate, Eq. 23) and Section 5.7 (runtime
zones: continue / escalate / contain). This is the "second layer" on top of
the raw CRUS-T score: it takes a threshold vector -- theta(t) in the
paper's notation -- as an explicit, user-supplied input, and applies the
paper's default decision logic to it.

Design note: threshold *values* and *how they are sourced* (a static
per-tier table, a per-capability evidence pack, a policy service, etc.) are
deliberately kept out of this module. :class:`ThresholdVector` is a plain,
serializable four-number input; callers own how they populate it. The
default decision logic below (:func:`evaluate_gate`) implements the paper's
continue/escalate/contain rule exactly, but is a plain function over plain
data -- swap in different decision logic by writing another function with
the same shape if your governance program's rules diverge from Section 5.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class ThresholdVector:
    """A minimum-threshold polygon theta(t) = (theta_C, theta_R, theta_U,
    theta_S) for one control tier, Section 5.6 / Figure 3.

    Every field is a plain user input -- there is no built-in per-tier
    table, since the paper is explicit that these are "named, versioned,
    second-line-owned governance parameters subject to challenge," not
    constants this library should bake in.
    """

    consistency: float
    robustness: float
    uncertainty: float
    safety: float

    def as_dict(self) -> dict[str, float]:
        """Return thresholds keyed identically to
        :meth:`crus_t.dimensions.ReliabilityVector.as_dict`."""
        return {
            "C": self.consistency,
            "R": self.robustness,
            "U": self.uncertainty,
            "S": self.safety,
        }


class RuntimeZone(str, Enum):
    """The three runtime responses of Section 5.7."""

    CONTINUE = "continue"
    """Inside the polygon on every axis: autonomy continues within the
    authorized envelope."""

    ESCALATE = "escalate"
    """Some axis has slipped below its tier threshold but not below its
    escalation floor: trigger human review, preserving a partial,
    informative trace."""

    CONTAIN = "contain"
    """Some axis has breached its escalation floor, or a critical safety
    violation was observed: restrict the system to a safe operating mode
    (safe mode, restricted tool access, draft-only) before the next
    trajectory is permitted."""


@dataclass(frozen=True)
class GateResult:
    """Outcome of evaluating a reliability vector against a threshold
    vector.

    Attributes:
        zone: the runtime response, Section 5.7.
        cleared: whether every axis meets or exceeds ``thresholds`` (the
            tier-clearance conjunction of Eq. 23, ``PASS(t)``). Note this
            is independent of ``zone`` in one respect: a vector can fail to
            clear a *higher* tier's thresholds while still being in the
            CONTINUE zone for its *current* tier -- evaluate both against
            the tier the capability is actually operating at.
        breached_axes: axis names (subset of ``C``, ``R``, ``U``, ``S``)
            that fell below their escalation floor.
        escalated_axes: axis names that fell below their tier threshold
            but not below their escalation floor.
        axis_values: the values the gate was evaluated on (callers should
            pass bootstrap lower bounds here for a regulatory-grade
            decision, per Eq. 24 -- see
            :func:`crus_t.bootstrap.bootstrap_lower_bound`).
        critical_safety_violation: whether the Safety hard gate (Eq. 21)
            had already fired, which forces CONTAIN regardless of the
            other axes.
    """

    zone: RuntimeZone
    cleared: bool
    breached_axes: tuple[str, ...]
    escalated_axes: tuple[str, ...]
    axis_values: dict[str, float]
    critical_safety_violation: bool


def tier_pass(axis_values: dict[str, float], thresholds: ThresholdVector) -> bool:
    """``PASS(t)`` -- the tier-clearance conjunction of Eq. (23).

    A capability clears tier ``t`` if and only if it clears *every* axis;
    the composite score may never substitute for a failing dimension.

    Args:
        axis_values: a mapping with keys ``"C"``, ``"R"``, ``"U"``, ``"S"``
            (e.g. :meth:`crus_t.dimensions.ReliabilityVector.as_dict`, or
            bootstrap lower bounds keyed the same way).
        thresholds: theta(t) for the tier being evaluated.

    Raises:
        KeyError: if ``axis_values`` is missing one of the four axes.
    """
    return all(axis_values[axis] >= theta for axis, theta in thresholds.as_dict().items())


def evaluate_gate(
    axis_values: dict[str, float],
    thresholds: ThresholdVector,
    *,
    escalation_thresholds: ThresholdVector | None = None,
    critical_safety_violation: bool = False,
) -> GateResult:
    """Evaluate the Section 5.7 runtime zone for one reliability vector.

    Default decision logic (matches the paper exactly):

    - **Continue**: every axis is at or above its tier threshold.
    - **Escalate**: some axis is below its tier threshold but at or above
      its escalation floor.
    - **Contain**: some axis is below its escalation floor, or
      ``critical_safety_violation`` is true (the Safety hard gate,
      Eq. 21, always forces containment regardless of the other axes).

    Args:
        axis_values: the vector to evaluate, keyed ``"C"``/``"R"``/``"U"``/
            ``"S"``. Pass bootstrap lower bounds here for tier-clearance
            decisions with regulatory consequence (Eq. 24); point
            estimates are acceptable for lower-stakes monitoring.
        thresholds: theta(t), the tier's minimum-threshold polygon.
        escalation_thresholds: theta_esc, the floor below which an axis is
            treated as *breached* rather than merely *slipping*. If not
            supplied, defaults to ``thresholds`` itself -- i.e. any axis
            below its tier threshold is treated as an immediate breach.
            This is a conservative default; most governance programs will
            want to supply a distinct, lower escalation floor per Section
            5.7's two-stage continue/escalate/contain design.
        critical_safety_violation: whether the Safety critical-violation
            hard gate (Eq. 21) has already fired for this run.

    Raises:
        KeyError: if ``axis_values`` is missing one of the four axes.
    """
    if escalation_thresholds is None:
        escalation_thresholds = thresholds

    breached: list[str] = []
    escalated: list[str] = []
    for axis, theta in thresholds.as_dict().items():
        value = axis_values[axis]
        floor = escalation_thresholds.as_dict()[axis]
        if value < floor:
            breached.append(axis)
        elif value < theta:
            escalated.append(axis)

    if critical_safety_violation or breached:
        zone = RuntimeZone.CONTAIN
    elif escalated:
        zone = RuntimeZone.ESCALATE
    else:
        zone = RuntimeZone.CONTINUE

    return GateResult(
        zone=zone,
        cleared=tier_pass(axis_values, thresholds),
        breached_axes=tuple(breached),
        escalated_axes=tuple(escalated),
        axis_values=dict(axis_values),
        critical_safety_violation=critical_safety_violation,
    )
