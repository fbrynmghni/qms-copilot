import pandas as pd
import pytest

from qms_copilot.ci.spc import find_signals, imr_limits, ppk
from qms_copilot.ci.summary import capa_summary, pareto

LIMITS = {"lcl": 7.0, "center": 10.0, "ucl": 13.0}


def test_limits_use_the_average_moving_range():
    limits = imr_limits(pd.Series([10.0, 12.0, 10.0, 12.0]))  # moving range is always 2
    assert limits["center"] == 11
    assert limits["ucl"] == pytest.approx(11 + 2.66 * 2)
    assert limits["lcl"] == pytest.approx(11 - 2.66 * 2)


def test_only_the_point_outside_the_limits_is_flagged():
    signals = find_signals(pd.Series([10.5, 14.0, 9.5]), LIMITS)
    assert signals["outside_limits"].tolist() == [False, True, False]


def test_long_run_starts_at_the_eighth_point_on_one_side():
    signals = find_signals(pd.Series([9.0] + [11.0] * 8), LIMITS)
    assert signals["long_run"].tolist() == [False] * 8 + [True]


def test_ppk_is_negative_when_the_mean_is_outside_the_spec():
    assert ppk(pd.Series([450.0, 451.0, 452.0])) < 0


def test_pareto_puts_the_biggest_cause_first():
    table = pareto(pd.Series(["b", "a", "a", "a"]))
    assert table.index[0] == "a"
    assert table["cumulative_%"].tolist() == [75.0, 100.0]


def test_capa_rates_ignore_actions_that_are_not_finished():
    capa = pd.DataFrame({
        "completion_date": ["2026-01-10", "2026-02-20", None],
        "completed_late": [False, True, False],
        "effective": ["no", None, None],
        "status": ["reopened", "awaiting_effectiveness_check", "overdue"],
    })
    result = capa_summary(capa)
    assert result["late_%"] == 50
    assert result["not_effective_%"] == 100
    assert result["overdue_now"] == 1