"""Canonical exposure levels and development risk budgets for IntentAnony V2.

The order is ``L0 < L1 < L2 < L3 < BAN``: increasing rank
always means stronger privacy protection.  Keeping that order in one module
prevents prompts, policies, and the post-check controller from silently using
opposite interpretations of the same label.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from enum import Enum
from itertools import pairwise
from types import MappingProxyType
from typing import TypeAlias


class ExposureLevel(str, Enum):
    """Disclosure level ordered from least to most privacy-protective."""

    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    BAN = "BAN"

    @property
    def rank(self) -> int:
        """Return the canonical zero-based protection rank."""

        return _LEVEL_RANKS[self]


LevelLike: TypeAlias = ExposureLevel | str
BudgetMap: TypeAlias = Mapping[LevelLike, float]

_LEVELS_BY_RANK = tuple(ExposureLevel)
_LEVEL_RANKS = {level: rank for rank, level in enumerate(_LEVELS_BY_RANK)}

# These are deterministic development controls, not empirically calibrated
# privacy guarantees.  BAN deliberately retains a small non-zero operational
# tolerance so a bounded stochastic scorer can pass only at near-zero risk.
DEFAULT_LEVEL_BUDGETS: Mapping[str, float] = MappingProxyType(
    {
        ExposureLevel.L0.value: 1.00,
        ExposureLevel.L1.value: 0.75,
        ExposureLevel.L2.value: 0.50,
        ExposureLevel.L3.value: 0.25,
        ExposureLevel.BAN.value: 0.05,
    }
)


def parse_level(level: LevelLike) -> ExposureLevel:
    """Parse a level label into :class:`ExposureLevel`.

    String input is stripped and normalized to uppercase.  Unsupported types
    and unknown labels are rejected instead of being interpreted permissively.
    """

    if isinstance(level, ExposureLevel):
        return level
    if not isinstance(level, str):
        raise TypeError(f"invalid exposure level {level!r}")

    normalized = level.strip().upper()
    try:
        return ExposureLevel(normalized)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ExposureLevel)
        raise ValueError(
            f"invalid exposure level {level!r}; expected one of: {allowed}"
        ) from exc


def tighten_level(level: LevelLike, *, steps: int = 1) -> ExposureLevel:
    """Move ``level`` toward stronger protection, saturating at ``BAN``."""

    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a non-negative integer")

    parsed = parse_level(level)
    target_rank = min(parsed.rank + steps, ExposureLevel.BAN.rank)
    return _LEVELS_BY_RANK[target_rank]


def strictest_level(levels: Iterable[LevelLike]) -> ExposureLevel:
    """Return the maximum-protection level; an empty input fails closed."""

    parsed_levels = [parse_level(level) for level in levels]
    if not parsed_levels:
        return ExposureLevel.BAN
    return max(parsed_levels, key=lambda level: level.rank)


def validate_level_budgets(budgets: BudgetMap) -> dict[str, float]:
    """Validate and canonicalize a complete monotone level-budget mapping.

    Budgets must cover every canonical level exactly once, be finite values in
    ``[0, 1]``, and be strictly decreasing as the protection rank increases.
    The strict inequality makes each tightening step operationally meaningful.
    """

    if not isinstance(budgets, Mapping):
        raise TypeError("level budgets must be a mapping covering all levels")

    canonical: dict[str, float] = {}
    for raw_level, raw_budget in budgets.items():
        try:
            level = parse_level(raw_level)
        except ValueError as exc:
            raise ValueError(
                f"level budgets contain an unknown level: {raw_level!r}"
            ) from exc

        if level.value in canonical:
            raise ValueError(f"level budgets contain duplicate level {level.value}")
        if isinstance(raw_budget, bool) or not isinstance(raw_budget, (int, float)):
            raise TypeError(
                f"budget for {level.value} must be a finite number in [0, 1]"
            )

        budget = float(raw_budget)
        if not math.isfinite(budget) or not 0.0 <= budget <= 1.0:
            raise ValueError(
                f"budget for {level.value} must be a finite number in [0, 1]"
            )
        canonical[level.value] = budget

    expected = {level.value for level in ExposureLevel}
    if set(canonical) != expected:
        missing = sorted(expected - set(canonical))
        extra = sorted(set(canonical) - expected)
        detail = []
        if missing:
            detail.append(f"missing {missing}")
        if extra:
            detail.append(f"unexpected {extra}")
        suffix = f" ({'; '.join(detail)})" if detail else ""
        raise ValueError(f"level budgets must define all levels{suffix}")

    ordered = [canonical[level.value] for level in ExposureLevel]
    if any(left <= right for left, right in pairwise(ordered)):
        raise ValueError(
            "level budgets must be strictly decreasing from L0 through BAN"
        )

    return {level.value: canonical[level.value] for level in ExposureLevel}


def budget_for_level(
    level: LevelLike,
    budgets: BudgetMap = DEFAULT_LEVEL_BUDGETS,
) -> float:
    """Return the validated budget associated with ``level``."""

    canonical = validate_level_budgets(budgets)
    return canonical[parse_level(level).value]


__all__ = [
    "DEFAULT_LEVEL_BUDGETS",
    "BudgetMap",
    "ExposureLevel",
    "LevelLike",
    "budget_for_level",
    "parse_level",
    "strictest_level",
    "tighten_level",
    "validate_level_budgets",
]
