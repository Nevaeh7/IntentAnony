"""Structured runtime records for IntentAnony V2 risk control.

Rewrite requests contain sensitive input. Only the verified text or the
withholding marker should be returned to the recipient.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from .levels import ExposureLevel


def _json_safe(value: Any) -> Any:
    """Recursively convert supported records into JSON-native values."""

    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_safe(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(_json_safe(key)): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    return value


class _JsonSafeRecord:
    """Mixin shared by runtime records that need deterministic projection."""

    def to_dict(self) -> dict[str, Any]:
        serialized = _json_safe(self)
        if not isinstance(serialized, dict):  # pragma: no cover - defensive
            raise TypeError("record serialization did not produce an object")
        return serialized


class AttemptAction(str, Enum):
    """Auditable terminal action taken after a rewrite attempt."""

    ACCEPTED = "accepted"
    TIGHTEN = "tighten"
    RETRY = "retry"
    FALLBACK = "fallback"


class AttributeAction(str, Enum):
    """Per-attribute decision made by one post-check attempt."""

    ACCEPTED = "accepted"
    HOLD = "hold"
    TIGHTEN = "tighten"
    RETRY = "retry"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class EvidenceCue(_JsonSafeRecord):
    attribute: str
    cue_id: str
    span_text: str
    start: int
    end: int
    cue_type: str = ""
    proposition: str = ""
    counterfactual_text: str = ""


@dataclass(frozen=True)
class CueScore(_JsonSafeRecord):
    attribute: str
    cue_id: str
    delta: float
    utility_cost: float
    rho: float
    original_risk: float
    counterfactual_risk: float
    active_intents: tuple[str, ...] = ()


@dataclass
class CandidateUtilityCheck(_JsonSafeRecord):
    candidate_intent_scores: Mapping[str, float]
    active_intents: tuple[str, ...]
    max_active_intent_drop: float
    lost_active_intents: tuple[str, ...]
    violation: bool
    reason_codes: tuple[str, ...] = ()


@dataclass
class AttributeRiskCheck(_JsonSafeRecord):
    attribute: str
    modeled_risk: float
    fresh_risk: float
    budget: float
    violation: bool
    magnitude: float
    retained_cue_count: int = 0
    reason_codes: tuple[str, ...] = ()
    action: AttributeAction = AttributeAction.HOLD
    fresh_evidence_count: int = 0
    new_evidence_count: int = 0
    evidence_status: str = "not_run"
    risk_ratio: float | None = None


@dataclass
class RewriteRequest(_JsonSafeRecord):
    original_text: str
    attempt: int
    levels: Mapping[str, ExposureLevel | str]
    budgets: Mapping[str, float]
    cues: tuple[EvidenceCue, ...] | list[EvidenceCue]
    cue_scores: tuple[CueScore, ...] | list[CueScore]
    intent_scores: Mapping[str, float]
    active_intents: tuple[str, ...] | list[str]


@dataclass
class AttemptAudit(_JsonSafeRecord):
    attempt: int
    levels: Mapping[str, ExposureLevel | str]
    budgets: Mapping[str, float]
    checks: (
        Mapping[str, AttributeRiskCheck]
        | tuple[AttributeRiskCheck, ...]
        | list[AttributeRiskCheck]
    )
    action: AttemptAction = AttemptAction.ACCEPTED
    utility_check: CandidateUtilityCheck | None = None


@dataclass
class RiskControlResult(_JsonSafeRecord):
    text: str
    status: str
    attempts: tuple[AttemptAudit, ...] | list[AttemptAudit]
    final_levels: Mapping[str, ExposureLevel | str]
    risk_plan: Mapping[str, Any]
    unresolved_evidence: tuple[Any, ...] | list[Any]
    error: str | None = None


__all__ = [
    "AttemptAction",
    "AttemptAudit",
    "AttributeAction",
    "AttributeRiskCheck",
    "CandidateUtilityCheck",
    "CueScore",
    "EvidenceCue",
    "RewriteRequest",
    "RiskControlResult",
]
