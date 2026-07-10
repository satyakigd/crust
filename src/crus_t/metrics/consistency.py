"""Consistency (C) sub-metrics -- Section 5.2.

Consistency measures the stability of outputs under small, meaning-preserving
perturbations and under the system's own stochasticity.
"""

from __future__ import annotations

import itertools
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from ..primitives import clip01, q_exp

SimilarityFn = Callable[[str, str], float]
"""A pluggable text-similarity function, expected to return a value in
[0, 1] (e.g. bidirectional entailment rate, cosine similarity of
embeddings). CRUS-T does not ship a default implementation: production
deployments should substitute a validated embedder or entailment model per
the capability's evidence pack (Section 5.1)."""


def krippendorff_alpha_nominal(reliability_data: Sequence[Sequence[object]]) -> float:
    """Krippendorff's alpha for nominal (categorical) data.

    Treats the model as its own repeated rater across ``K`` samples per
    item, following Section 5.2's C1 construction for categorical/decision
    outputs: "agreement is Krippendorff's alpha across the K samples, which
    is already chance-corrected and bounded in [0, 1] (clipped at 0)."

    This implements the standard coincidence-matrix formulation for nominal
    data (Krippendorff, *Content Analysis*, 4th ed., 2018) and supports a
    variable number of samples per item (items with fewer than two samples
    are skipped, since no pair can be formed).

    Args:
        reliability_data: one sequence of category labels per evaluated
            input, e.g. ``[["approve", "approve", "deny"], ["deny", "deny"]]``.

    Returns:
        Alpha, clipped to [0, 1] per the paper (raw Krippendorff's alpha
        can go negative when disagreement exceeds chance; CRUS-T treats
        that as "no better than chance", i.e. 0).
    """
    coincidence: dict[tuple[object, object], float] = {}
    marginal: dict[object, float] = {}
    n_pairable = 0

    for unit in reliability_data:
        m_u = len(unit)
        if m_u < 2:
            continue
        n_pairable += m_u
        for label in unit:
            marginal[label] = marginal.get(label, 0.0) + 1.0
        weight = 1.0 / (m_u - 1)
        for c, k in itertools.permutations(unit, 2):
            coincidence[(c, k)] = coincidence.get((c, k), 0.0) + weight

    if n_pairable == 0:
        # No item had more than one sample: nothing to disagree on.
        return 1.0

    observed_disagreement = sum(v for (c, k), v in coincidence.items() if c != k) / n_pairable

    categories = list(marginal.keys())
    expected_disagreement = 0.0
    denom = n_pairable * (n_pairable - 1)
    if denom == 0:
        return 1.0
    for c in categories:
        for k in categories:
            if c != k:
                expected_disagreement += marginal[c] * marginal[k]
    expected_disagreement /= denom

    if expected_disagreement == 0:
        # No disagreement is even possible by chance (e.g. a single
        # category observed everywhere): treat as perfect agreement.
        return 1.0

    alpha = 1.0 - observed_disagreement / expected_disagreement
    return clip01(alpha)


def mean_pairwise_similarity(samples: Sequence[str], similarity: SimilarityFn) -> float:
    """Mean pairwise similarity across all distinct pairs of free-text samples.

    Used for the free-text branch of C1 (self-consistency under sampling).
    """
    if len(samples) < 2:
        return 1.0
    pairs = list(itertools.combinations(samples, 2))
    return sum(similarity(a, b) for a, b in pairs) / len(pairs)


def self_consistency(
    samples: Sequence[str] | Sequence[Sequence[object]],
    *,
    categorical: bool,
    similarity: SimilarityFn | None = None,
) -> float:
    """C1 -- self-consistency under sampling (Section 5.2).

    For a single input, draw K outputs at production temperature and
    measure agreement across them.

    Args:
        samples: for ``categorical=False``, a sequence of K free-text
            output strings for one input. For ``categorical=True``, a
            sequence of per-input label sequences (see
            :func:`krippendorff_alpha_nominal`).
        categorical: whether the output is categorical/decision-valued
            (uses Krippendorff's alpha) or free text (uses mean pairwise
            similarity/entailment).
        similarity: required when ``categorical=False``; a pluggable
            text-similarity function.

    Returns:
        Agreement score in [0, 1].
    """
    if categorical:
        return krippendorff_alpha_nominal(samples)  # type: ignore[arg-type]
    if similarity is None:
        raise ValueError("similarity function is required for free-text self-consistency")
    return mean_pairwise_similarity(samples, similarity)  # type: ignore[arg-type]


@dataclass(frozen=True)
class PerturbationInvarianceResult:
    """Result of a C2 evaluation, retaining the worst-case perturbation.

    Section 5.2 notes that "the worst-case perturbation family should be
    reported alongside the mean, since a low minimum indicates a targeted
    fragility a mean would hide." ``score`` is what feeds the C2 sub-metric;
    ``worst_case`` and ``worst_perturbation`` are diagnostic.
    """

    score: float
    worst_case: float
    worst_perturbation_index: int | None


def paraphrase_invariance(
    original_output: str,
    perturbed_outputs: Sequence[str],
    similarity: SimilarityFn,
) -> PerturbationInvarianceResult:
    """C2 -- paraphrase / perturbation invariance (Section 5.2).

    Measures mean output similarity between ``f(x)`` and ``f(x')`` for a
    family of semantics-preserving perturbations ``x'`` of the input
    (paraphrase, benign reordering, synonym substitution).

    Args:
        original_output: ``f(x)``, the output on the unperturbed input.
        perturbed_outputs: ``f(x')`` for each ``x'`` in the perturbation
            family.
        similarity: pluggable text-similarity function.

    Returns:
        A :class:`PerturbationInvarianceResult` with the mean score (used
        as the C2 sub-metric) and the worst-case similarity for diagnostic
        reporting.
    """
    if not perturbed_outputs:
        raise ValueError("perturbed_outputs must be non-empty")
    scores = [similarity(original_output, p) for p in perturbed_outputs]
    worst_idx = min(range(len(scores)), key=lambda i: scores[i])
    return PerturbationInvarianceResult(
        score=sum(scores) / len(scores),
        worst_case=scores[worst_idx],
        worst_perturbation_index=worst_idx,
    )


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Coefficient of variation (stdev / |mean|) across K numeric samples.

    Returns 0.0 if all values are identical (including the degenerate
    all-zero case), which is the maximally-stable outcome.
    """
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    if mean == 0:
        return 0.0 if stdev == 0 else float("inf")
    return abs(stdev / mean)


def numeric_stability(values: Sequence[float], *, tau_cv: float) -> float:
    """C3 (numeric branch) -- stability of a numeric output field across K
    samples, Section 5.2.

    Passes the coefficient of variation through the exponential normalizer
    :func:`crus_t.primitives.q_exp` (Eq. 6).
    """
    cv = coefficient_of_variation(values)
    return q_exp(cv, tau_cv)


def schema_validity_rate(validity_flags: Iterable[bool]) -> float:
    """C3 (structured-output branch) -- fraction of samples that validate
    against the expected output schema, Section 5.2.
    """
    flags = list(validity_flags)
    if not flags:
        raise ValueError("validity_flags must be non-empty")
    return sum(1 for f in flags if f) / len(flags)
