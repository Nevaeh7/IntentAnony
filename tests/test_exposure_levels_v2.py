from itertools import pairwise

import pytest

from anonymized.risk_control.levels import (
    DEFAULT_LEVEL_BUDGETS,
    ExposureLevel,
    budget_for_level,
    strictest_level,
    tighten_level,
    validate_level_budgets,
)


def test_protection_level_order_runs_from_l0_to_ban():
    assert [level.value for level in ExposureLevel] == ["L0", "L1", "L2", "L3", "BAN"]
    assert [level.rank for level in ExposureLevel] == [0, 1, 2, 3, 4]


def test_tightening_is_monotone_and_saturates_at_ban():
    assert tighten_level("L0") is ExposureLevel.L1
    assert tighten_level("L1") is ExposureLevel.L2
    assert tighten_level("L2") is ExposureLevel.L3
    assert tighten_level("L3") is ExposureLevel.BAN
    assert tighten_level("BAN") is ExposureLevel.BAN
    assert tighten_level("L0", steps=10) is ExposureLevel.BAN


def test_strictest_merge_uses_maximum_protection_and_empty_fails_closed():
    assert strictest_level(["L0", "L3", "L1"]) is ExposureLevel.L3
    assert strictest_level([]) is ExposureLevel.BAN


def test_budgets_decrease_as_protection_increases():
    budgets = validate_level_budgets(DEFAULT_LEVEL_BUDGETS)
    ordered = [budget_for_level(level, budgets) for level in ExposureLevel]

    assert all(left > right for left, right in pairwise(ordered))
    assert ordered[0] == 1.0
    assert ordered[-1] < ordered[-2]


def test_default_attempt_count_can_visit_the_complete_protection_ladder():
    from anonymized.risk_control.controller import RiskControllerConfig

    assert RiskControllerConfig().max_attempts == len(ExposureLevel)


def test_non_monotone_or_incomplete_budget_map_is_rejected():
    with pytest.raises(ValueError, match="all levels"):
        validate_level_budgets({"L0": 1.0})

    with pytest.raises(ValueError, match="strictly decreasing"):
        validate_level_budgets(
            {"L0": 1.0, "L1": 0.7, "L2": 0.8, "L3": 0.2, "BAN": 0.05}
        )

    with pytest.raises(ValueError, match="strictly decreasing"):
        validate_level_budgets(
            {"L0": 1.0, "L1": 0.75, "L2": 0.75, "L3": 0.2, "BAN": 0.05}
        )
