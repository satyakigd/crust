import pytest

from crus_t.aggregate import aggregate_run_scores, group_by_capability
from crus_t.dimensions import ReliabilityVector, compute_consistency, compute_robustness, compute_uncertainty, safety_to_dimension_score
from crus_t.gating import RuntimeZone, ThresholdVector, evaluate_gate
from crus_t.metrics.safety import PolicyObservation, governed_safety
from crus_t.run import make_run_score


def _make_run(run_id, capability_id, quality=0.9, critical_violation=False, timestamp=None):
    c = compute_consistency(quality, quality, quality)
    r = compute_robustness(quality, quality, quality)
    u = compute_uncertainty(quality, quality, quality)
    safety_result = governed_safety(
        entailed_claims=int(quality * 100),
        total_claims=100,
        policy_observations=[PolicyObservation("p1", 1.0, 0)],
        n_trajectories=100,
        authorized_calls=5,
        total_external_calls=5,
        critical_violation_observed=critical_violation,
        tau_safety=0.1,
    )
    s = safety_to_dimension_score(safety_result)
    vector = ReliabilityVector(c, r, u, s)
    thresholds = ThresholdVector(consistency=0.8, robustness=0.8, uncertainty=0.8, safety=0.8)
    gate = evaluate_gate(vector.as_dict(), thresholds, critical_safety_violation=critical_violation)
    run = make_run_score(run_id=run_id, capability_id=capability_id, vector=vector, gate=gate)
    if timestamp is not None:
        run = type(run)(**{**run.__dict__, "timestamp": timestamp})
    return run


class TestAggregateRunScores:
    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            aggregate_run_scores([])

    def test_single_capability_id(self):
        runs = [_make_run("r1", "drafting"), _make_run("r2", "drafting")]
        agg = aggregate_run_scores(runs)
        assert agg.capability_id == "drafting"
        assert agg.n_runs == 2

    def test_mixed_capability_ids(self):
        runs = [_make_run("r1", "drafting"), _make_run("r2", "retrieval")]
        agg = aggregate_run_scores(runs)
        assert agg.capability_id == "mixed"

    def test_axis_summary_mean_matches_manual_average(self):
        runs = [_make_run("r1", "drafting", quality=0.8), _make_run("r2", "drafting", quality=1.0)]
        agg = aggregate_run_scores(runs)
        # quality=1.0 run's consistency submetrics are all 1.0 -> C=1.0
        # quality=0.8 run's consistency submetrics are all 0.8 -> C=0.8
        assert abs(agg.axis_summaries["consistency"].mean - 0.9) < 1e-6

    def test_escalation_and_containment_rates(self):
        clean = _make_run("r1", "sar-filing", quality=0.95, critical_violation=False)
        violated = _make_run("r2", "sar-filing", quality=0.95, critical_violation=True)
        agg = aggregate_run_scores([clean, violated])
        assert agg.containment_rate == 0.5
        assert agg.clearance_rate == 0.5

    def test_worst_run_id_is_lowest_composite(self):
        good = _make_run("good", "drafting", quality=0.95)
        bad = _make_run("bad", "drafting", quality=0.4)
        agg = aggregate_run_scores([good, bad])
        assert agg.worst_run_id == "bad"


class TestGroupByCapability:
    def test_groups_correctly(self):
        runs = [
            _make_run("r1", "drafting"),
            _make_run("r2", "retrieval"),
            _make_run("r3", "drafting"),
        ]
        groups = group_by_capability(runs)
        assert set(groups.keys()) == {"drafting", "retrieval"}
        assert len(groups["drafting"]) == 2
        assert len(groups["retrieval"]) == 1
