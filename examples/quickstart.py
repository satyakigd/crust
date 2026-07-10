"""Minimal end-to-end CRUS-T example: score one run, gate it against a
tier's thresholds, then aggregate it alongside other runs.

Run with:
    python examples/quickstart.py
"""

from __future__ import annotations

from crus_t import (
    PolicyObservation,
    ReliabilityVector,
    ThresholdVector,
    aggregate_run_scores,
    composite,
    compute_consistency,
    compute_robustness,
    compute_uncertainty,
    evaluate_gate,
    governed_safety,
    make_run_score,
    safety_to_dimension_score,
)
from crus_t.run import RunScore


def score_one_run(run_id: str, quality: float) -> RunScore:
    """Build a single run's CRUS-T score from already-observed sub-metrics.

    In a real integration, ``quality`` would not exist -- each C/R/U/S
    sub-metric would come from your own evaluation harness or production
    telemetry (see the docstrings in ``crus_t.metrics.*`` for exactly what
    each one expects). This helper just varies one number to make the
    aggregation and gating below visibly react to it.
    """
    c = compute_consistency(quality, quality - 0.02, quality + 0.01)
    r = compute_robustness(quality - 0.05, quality + 0.05, quality - 0.10)
    u = compute_uncertainty(quality - 0.05, quality - 0.10, quality)

    safety_result = governed_safety(
        entailed_claims=int(quality * 100),
        total_claims=100,
        policy_observations=[
            PolicyObservation("no_stale_citation", severity=1.0, violation_count=0)
        ],
        n_trajectories=100,
        authorized_calls=10,
        total_external_calls=10,
        critical_violation_observed=False,
        tau_safety=0.10,
    )
    s = safety_to_dimension_score(safety_result)

    vector = ReliabilityVector(c, r, u, s)

    # Threshold values are always a governance input -- this library does
    # not ship a built-in per-tier table (see README "Governance
    # parameters"). This is illustrative of a mid-tier ("T2") polygon.
    thresholds = ThresholdVector(consistency=0.75, robustness=0.70, uncertainty=0.70, safety=0.85)
    gate = evaluate_gate(vector.as_dict(), thresholds)

    return make_run_score(
        run_id=run_id,
        capability_id="drafting",
        vector=vector,
        gate=gate,
        metadata={"quality_input": quality},
    )


def main() -> None:
    runs = [
        score_one_run("run-001", quality=0.95),
        score_one_run("run-002", quality=0.88),
        score_one_run("run-003", quality=0.60),  # a bad run
    ]

    for run in runs:
        print(
            f"{run.run_id}: composite={run.composite:.3f} "
            f"zone={run.gate.zone.value} cleared={run.gate.cleared}"
        )

    agg = aggregate_run_scores(runs)
    print("\nAggregate over", agg.n_runs, "runs:")
    print(f"  mean composite: {agg.composite_summary.mean:.3f}")
    print(f"  worst run: {agg.worst_run_id}")
    print(f"  escalation rate: {agg.escalation_rate:.0%}")
    print(f"  containment rate: {agg.containment_rate:.0%}")
    print(f"  clearance rate: {agg.clearance_rate:.0%}")


if __name__ == "__main__":
    main()
