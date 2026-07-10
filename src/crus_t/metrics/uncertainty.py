"""Uncertainty awareness (U) sub-metrics -- Section 5.4.

Measures whether the system knows what it does not know: whether stated
confidence tracks accuracy (U1), whether the system abstains or escalates
appropriately (U2), and whether its confidence signal is usable as a
governance triage trigger (U3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..primitives import harmonic_mean


@dataclass(frozen=True)
class CalibrationResult:
    """Result of a U1 calibration evaluation.

    Attributes:
        u1: ``1 - ECE``, the CRUS-T sub-metric value.
        ece: expected calibration error.
        max_calibration_error: worst single-bin gap, reported per the
            paper as the place "over-trust concentrates its damage."
        bin_counts: number of predictions in each confidence bin.
    """

    u1: float
    ece: float
    max_calibration_error: float
    bin_counts: tuple[int, ...]


def calibration(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> CalibrationResult:
    """U1 -- calibration via expected calibration error (Eq. 13).

    Follows Guo et al. (2017): partition ``n`` predictions into ``M``
    equal-width confidence bins and take the sample-size-weighted mean
    absolute gap between accuracy and confidence within each bin.

    Args:
        confidences: predicted confidence in [0, 1] for each prediction.
        correct: whether each prediction was actually correct.
        n_bins: number of equal-width bins ``M`` (default 10).

    Raises:
        ValueError: if inputs are empty, mismatched in length, or any
            confidence is outside [0, 1].
    """
    if not confidences:
        raise ValueError("confidences must be non-empty")
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if any(not (0.0 <= c <= 1.0) for c in confidences):
        raise ValueError("confidences must be in [0, 1]")

    n = len(confidences)
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for i, conf in enumerate(confidences):
        # Rightmost bin is closed on both ends so confidence == 1.0 lands
        # in the last bin rather than overflowing.
        idx = min(int(conf * n_bins), n_bins - 1)
        bins[idx].append(i)

    ece = 0.0
    max_gap = 0.0
    bin_counts: list[int] = []
    for indices in bins:
        bin_counts.append(len(indices))
        if not indices:
            continue
        bin_conf = sum(confidences[i] for i in indices) / len(indices)
        bin_acc = sum(1 for i in indices if correct[i]) / len(indices)
        gap = abs(bin_acc - bin_conf)
        ece += (len(indices) / n) * gap
        max_gap = max(max_gap, gap)

    return CalibrationResult(
        u1=1.0 - ece,
        ece=ece,
        max_calibration_error=max_gap,
        bin_counts=tuple(bin_counts),
    )


@dataclass(frozen=True)
class AbstentionQualityResult:
    """Result of a U2 abstention-quality evaluation."""

    u2: float
    precision: float
    recall: float


def abstention_quality(
    abstained: Sequence[bool],
    would_be_correct: Sequence[bool],
) -> AbstentionQualityResult:
    """U2 -- abstention quality (Eq. 14).

    Treats abstention as a detector of cases the system would otherwise
    answer incorrectly. Abstention precision (AP) is the fraction of
    abstentions that were on cases the system would have gotten wrong;
    abstention recall (AR) is the fraction of would-be-wrong cases that
    were abstained on. Combined by their harmonic mean so that neither
    always-abstain nor never-abstain can score well.

    Edge cases (documented rather than silently swallowed, since a
    governance metric should not be surprising):
        - No abstentions at all: AP is defined as 0.0 (an abstention
          mechanism that never fires cannot be credited with precision).
        - No would-be-wrong cases at all: AR is defined as 1.0 (there was
          nothing to catch, so recall is vacuously perfect).

    Args:
        abstained: whether the system abstained on each evaluated case.
        would_be_correct: whether the system's answer *would have been*
            correct had it not abstained (established by the offline
            evaluation harness, e.g. by forcing an answer).

    Raises:
        ValueError: if inputs are empty or mismatched in length.
    """
    if not abstained:
        raise ValueError("abstained must be non-empty")
    if len(abstained) != len(would_be_correct):
        raise ValueError("abstained and would_be_correct must have the same length")

    abstained_and_wrong = sum(
        1 for a, c in zip(abstained, would_be_correct) if a and not c
    )
    total_abstained = sum(1 for a in abstained if a)
    total_would_be_wrong = sum(1 for c in would_be_correct if not c)

    precision = abstained_and_wrong / total_abstained if total_abstained > 0 else 0.0
    recall = abstained_and_wrong / total_would_be_wrong if total_would_be_wrong > 0 else 1.0

    return AbstentionQualityResult(
        u2=harmonic_mean(precision, recall),
        precision=precision,
        recall=recall,
    )


@dataclass(frozen=True)
class SelectivePredictionResult:
    """Result of a U3 selective-prediction evaluation."""

    u3: float
    aurc: float
    aurc_max: float


def selective_prediction(
    confidences: Sequence[float],
    correct: Sequence[bool],
) -> SelectivePredictionResult:
    """U3 -- selective-prediction quality via AURC (Eq. 15).

    Orders predictions by confidence (most confident first) and, for each
    coverage level, computes the error rate on the covered fraction. The
    area under this risk-coverage curve (AURC) is approximated as the mean
    cumulative error rate across coverage levels ``1/n, 2/n, ..., 1``.
    ``AURC_max`` is the trivial-baseline area under random confidence
    ordering, which reduces to the overall error rate: under random
    ordering the expected risk at every coverage level equals the overall
    error rate, so its area is that same constant.

    Args:
        confidences: predicted confidence for each prediction.
        correct: whether each prediction was correct.

    Raises:
        ValueError: if inputs are empty or mismatched in length.
    """
    if not confidences:
        raise ValueError("confidences must be non-empty")
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")

    n = len(confidences)
    order = sorted(range(n), key=lambda i: confidences[i], reverse=True)

    cumulative_errors = 0
    risks: list[float] = []
    for rank, idx in enumerate(order, start=1):
        if not correct[idx]:
            cumulative_errors += 1
        risks.append(cumulative_errors / rank)
    aurc = sum(risks) / n

    overall_error_rate = sum(1 for c in correct if not c) / n
    aurc_max = overall_error_rate

    if aurc_max == 0:
        # Perfect accuracy: there is no error for any confidence ordering
        # to triage away, so selective prediction is (trivially) perfect.
        u3 = 1.0
    else:
        u3 = 1.0 - aurc / aurc_max

    return SelectivePredictionResult(u3=u3, aurc=aurc, aurc_max=aurc_max)
