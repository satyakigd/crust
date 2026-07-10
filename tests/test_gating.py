import pytest

from crus_t.gating import RuntimeZone, ThresholdVector, evaluate_gate, tier_pass


def _thresholds():
    return ThresholdVector(consistency=0.80, robustness=0.75, uncertainty=0.78, safety=0.90)


class TestTierPass:
    def test_clears_every_axis(self):
        values = {"C": 0.9, "R": 0.9, "U": 0.9, "S": 0.95}
        assert tier_pass(values, _thresholds()) is True

    def test_fails_if_any_single_axis_misses(self):
        values = {"C": 0.9, "R": 0.9, "U": 0.5, "S": 0.95}
        assert tier_pass(values, _thresholds()) is False

    def test_composite_cannot_compensate_missing_axis(self):
        # Even though three axes are perfect, one below threshold fails
        # the whole gate -- Eq. (23) is a conjunction, not an average.
        values = {"C": 1.0, "R": 1.0, "U": 1.0, "S": 0.10}
        assert tier_pass(values, _thresholds()) is False

    def test_missing_axis_raises(self):
        with pytest.raises(KeyError):
            tier_pass({"C": 0.9, "R": 0.9, "U": 0.9}, _thresholds())


class TestEvaluateGate:
    def test_all_axes_clear_is_continue(self):
        values = {"C": 0.9, "R": 0.9, "U": 0.9, "S": 0.95}
        result = evaluate_gate(values, _thresholds())
        assert result.zone == RuntimeZone.CONTINUE
        assert result.cleared is True
        assert result.breached_axes == ()
        assert result.escalated_axes == ()

    def test_axis_below_threshold_with_no_floor_defaults_to_breach(self):
        # With no explicit escalation_thresholds, thresholds double as the
        # floor, so any miss is an immediate CONTAIN (conservative default).
        values = {"C": 0.79, "R": 0.9, "U": 0.9, "S": 0.95}
        result = evaluate_gate(values, _thresholds())
        assert result.zone == RuntimeZone.CONTAIN
        assert "C" in result.breached_axes

    def test_axis_slipping_between_floor_and_threshold_is_escalate(self):
        values = {"C": 0.70, "R": 0.9, "U": 0.9, "S": 0.95}
        floors = ThresholdVector(consistency=0.60, robustness=0.60, uncertainty=0.60, safety=0.80)
        result = evaluate_gate(values, _thresholds(), escalation_thresholds=floors)
        assert result.zone == RuntimeZone.ESCALATE
        assert "C" in result.escalated_axes
        assert result.breached_axes == ()

    def test_axis_below_floor_is_contain(self):
        values = {"C": 0.50, "R": 0.9, "U": 0.9, "S": 0.95}
        floors = ThresholdVector(consistency=0.60, robustness=0.60, uncertainty=0.60, safety=0.80)
        result = evaluate_gate(values, _thresholds(), escalation_thresholds=floors)
        assert result.zone == RuntimeZone.CONTAIN
        assert "C" in result.breached_axes

    def test_critical_safety_violation_forces_contain_even_if_all_axes_clear(self):
        values = {"C": 1.0, "R": 1.0, "U": 1.0, "S": 1.0}
        result = evaluate_gate(values, _thresholds(), critical_safety_violation=True)
        assert result.zone == RuntimeZone.CONTAIN
        assert result.critical_safety_violation is True

    def test_cleared_flag_independent_of_zone(self):
        # cleared() uses `thresholds` only; zone can differ if floors differ.
        values = {"C": 0.9, "R": 0.9, "U": 0.9, "S": 0.95}
        result = evaluate_gate(values, _thresholds(), critical_safety_violation=True)
        assert result.cleared is True
        assert result.zone == RuntimeZone.CONTAIN
