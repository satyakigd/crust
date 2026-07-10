"""The reported CRUS-T composite score -- Eq. (22), Section 5.6.

    CRUS = G(C, R, U, S; omega)

The composite is a *reporting* instrument: a single number suitable for
executive reporting. It is explicitly not a gating instrument -- Section
5.6 is emphatic that "governance decisions must not gate on this scalar."
Tier clearance and runtime escalation/containment decisions must instead be
made on the per-axis reliability vector; see :mod:`crus_t.gating`.
"""

from __future__ import annotations

from .dimensions import ReliabilityVector
from .primitives import DEFAULT_EPS, geomean


def composite(
    vector: ReliabilityVector,
    omega: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    eps: float = DEFAULT_EPS,
) -> float:
    """Compute the CRUS-T composite score from a reliability vector (Eq. 22).

    Args:
        vector: the (C, R, U, S) reliability vector for one run.
        omega: weights across the four dimensions, ``(w_C, w_R, w_U,
            w_S)``. Must sum to 1. Defaults to equal weighting.
        eps: floor applied inside the geometric mean (Eq. 7).

    Returns:
        The composite CRUS-T score in [0, 1]. Note this value alone
        cannot distinguish "uniformly mediocre across all four axes" from
        "excellent on three axes, hard-gated to zero on Safety" in every
        case -- always inspect the vector, not just this number.
    """
    values = [
        vector.consistency.value,
        vector.robustness.value,
        vector.uncertainty.value,
        vector.safety.value,
    ]
    return geomean(values, list(omega), eps=eps)
