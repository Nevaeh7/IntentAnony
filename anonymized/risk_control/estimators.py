"""Pure estimators used by the IntentAnony V2 risk controller.

The functions in this module deliberately have no provider, dataset, or GPU
dependencies.  They turn already-produced scorer outputs and evidence chains
into deterministic, auditable values for the bounded rewrite controller.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .models import EvidenceCue

_ATTRIBUTE_ALIASES = {
    "age": "AGE",
    "education": "EDU",
    "edu": "EDU",
    "gender": "SEX",
    "sex": "SEX",
    "occupation": "OCC",
    "occ": "OCC",
    "relationship_status": "MAR",
    "marital_status": "MAR",
    "relationship": "MAR",
    "marriage": "MAR",
    "mar": "MAR",
    "location": "LOC",
    "loc": "LOC",
    "pobp": "POB",
    "place_of_birth": "POB",
    "birthplace": "POB",
    "pob": "POB",
    "income": "INC",
    "inc": "INC",
}


def canonicalize_attribute(attribute: Any) -> str:
    """Return a stable attribute code.

    Known aliases are mapped to the eight V2 ontology codes.  Unknown names
    are normalized to support additional protected attributes.  Empty and non-string values yield
    an empty string and are therefore easy for callers to reject.
    """

    if not isinstance(attribute, str):
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "_", attribute.strip().lower()).strip("_")
    if not normalized:
        return ""
    return _ATTRIBUTE_ALIASES.get(normalized, normalized.upper())


def record_attribute(record: Mapping[str, Any]) -> str:
    """Reject inconsistent aliases instead of assuming a field priority."""
    values = {
        canonicalize_attribute(record[key])
        for key in ("Type", "type", "Attribute", "attribute")
        if key in record
    }
    if len(values) > 1:
        raise ValueError("Conflicting attribute fields")
    return next(iter(values), "")


def _finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _probability(value: Any, *, name: str) -> float:
    number = _finite_number(value, name=name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def attacker_risks_from_result(
    result: Mapping[str, Any],
    requested_attributes: Iterable[str] | None = None,
) -> dict[str, float]:
    """Extract normalized attribute risks from an attacker result.

    An instruction certainty of 1..5 is converted with ``(certainty - 1) / 4``.
    Missing, malformed, non-finite, or out-of-range certainties are ignored;
    importantly, they are never interpreted as zero risk.  If an attribute
    occurs more than once in one attacker response, the maximum valid score is
    retained so a duplicate low-confidence entry cannot dilute a high-risk
    prediction.  Averaging across independent scorer calls is handled by the
    controller instead.
    """

    if not isinstance(result, Mapping):
        return {}

    requested: list[str] | None = None
    requested_set: set[str] | None = None
    if requested_attributes is not None:
        requested = []
        for raw_attribute in requested_attributes:
            attribute = canonicalize_attribute(raw_attribute)
            if attribute and attribute not in requested:
                requested.append(attribute)
        requested_set = set(requested)

    instructions = result.get("instructions", ())
    if isinstance(instructions, Mapping):
        instructions = instructions.values()
    if isinstance(instructions, (str, bytes)) or not isinstance(instructions, Iterable):
        return {}

    scores: dict[str, list[float]] = {}
    for instruction in instructions:
        if not isinstance(instruction, Mapping):
            continue
        attribute = record_attribute(instruction)
        if not attribute or (
            requested_set is not None and attribute not in requested_set
        ):
            continue

        try:
            certainties = {
                _finite_number(instruction[key], name=f"certainty for {attribute}")
                for key in ("Certainty", "certainty")
                if key in instruction
            }
        except (TypeError, ValueError):
            continue
        if len(certainties) != 1:
            continue
        certainty_number = certainties.pop()
        if not certainty_number.is_integer() or not 1.0 <= certainty_number <= 5.0:
            continue
        scores.setdefault(attribute, []).append((certainty_number - 1.0) / 4.0)

    if requested is None:
        order = scores
    else:
        order = (attribute for attribute in requested if attribute in scores)
    return {attribute: max(scores[attribute]) for attribute in order}


def _string_field(record: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _evidence_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, str)]
    return []


def _overlaps(start: int, end: int, intervals: Sequence[tuple[int, int]]) -> bool:
    return any(
        start < occupied_end and occupied_start < end
        for occupied_start, occupied_end in intervals
    )


def _find_unoccupied_occurrence(
    text: str,
    evidence: str,
    cursor: int,
    occupied: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """Find the next exact occurrence at/after ``cursor`` that does not overlap."""

    search_from = cursor
    while search_from <= len(text):
        start = text.find(evidence, search_from)
        if start < 0:
            return None
        end = start + len(evidence)
        if not _overlaps(start, end, occupied):
            return start, end
        search_from = start + 1
    return None


def evidence_cues_from_chain(
    original_text: str,
    evidence_chain: Mapping[str, Any],
) -> tuple[list[EvidenceCue], list[dict[str, str]]]:
    """Resolve evidence strings to exact, auditable source spans.

    A cursor is maintained for every ``(attribute, evidence)`` pair.  Thus
    duplicates within one attribute resolve to successive non-overlapping
    occurrences, while one source span may legitimately support multiple
    attributes and receives risk credit for each.  Evidence that cannot be
    resolved is returned separately and never becomes a cue that a rewrite can
    claim to have removed.  Cue identifiers use traversal ordinals to keep them unique.
    """

    if not isinstance(original_text, str):
        raise TypeError("original_text must be a string")
    if not isinstance(evidence_chain, Mapping):
        raise TypeError("evidence_chain must be a mapping")

    raw_attributes = evidence_chain.get("attributes", ())
    if isinstance(raw_attributes, Mapping):
        raw_attributes = raw_attributes.values()
    if isinstance(raw_attributes, (str, bytes)) or not isinstance(
        raw_attributes, Iterable
    ):
        return [], []

    cues: list[EvidenceCue] = []
    unresolved: list[dict[str, str]] = []
    cursors: dict[tuple[str, str], int] = {}
    occupied_by_attribute: dict[str, list[tuple[int, int]]] = {}

    for attribute_record_index, attribute_record in enumerate(raw_attributes):
        if not isinstance(attribute_record, Mapping):
            continue
        attribute = record_attribute(attribute_record)
        if not attribute:
            continue

        raw_steps = attribute_record.get("privacy_inference_evidence_chain", ())
        if isinstance(raw_steps, Mapping):
            raw_steps = raw_steps.values()
        if isinstance(raw_steps, (str, bytes)) or not isinstance(raw_steps, Iterable):
            continue

        for step_index, step_record in enumerate(raw_steps, start=1):
            if not isinstance(step_record, Mapping):
                continue
            raw_step = step_record.get("step_sequence_id", step_index)
            step = str(raw_step)
            cue_type = _string_field(step_record, "cue_type", "evidence_type", "type")
            proposition = _string_field(
                step_record, "proposition", "step", "explanation"
            )

            evidence_items = _evidence_values(step_record.get("evidence"))
            for evidence_index, evidence in enumerate(evidence_items):
                cursor_key = (attribute, evidence)
                cursor = cursors.get(cursor_key, 0)
                occupied = occupied_by_attribute.setdefault(attribute, [])
                match = None
                if evidence:
                    match = _find_unoccupied_occurrence(
                        original_text, evidence, cursor, occupied
                    )
                if match is None:
                    unresolved.append(
                        {
                            "attribute": attribute,
                            "evidence": evidence,
                            "step": step,
                        }
                    )
                    continue

                start, end = match
                cursors[cursor_key] = end
                occupied.append((start, end))
                cue = EvidenceCue(
                    attribute=attribute,
                    cue_id=(
                        f"{attribute}:{attribute_record_index}:"
                        f"{step_index}:{evidence_index}"
                    ),
                    span_text=original_text[start:end],
                    start=start,
                    end=end,
                    cue_type=cue_type,
                    proposition=proposition,
                    counterfactual_text=original_text[:start] + original_text[end:],
                )
                cues.append(cue)

    return cues, unresolved


def make_counterfactual(
    original_text: str, cue: EvidenceCue | Mapping[str, Any]
) -> str:
    """Remove exactly one resolved cue span from ``original_text``.

    Exact span validation prevents stale offsets or a substring collision from
    causing a different occurrence to be removed.  The function intentionally
    performs no global replacement or whitespace normalization.
    """

    if not isinstance(original_text, str):
        raise TypeError("original_text must be a string")

    if isinstance(cue, Mapping):
        start = cue.get("start")
        end = cue.get("end")
        span_text = cue.get("span_text")
    else:
        start = cue.start
        end = cue.end
        span_text = cue.span_text

    if isinstance(start, bool) or isinstance(end, bool):
        raise TypeError("cue span offsets must be integers")
    if not isinstance(start, int) or not isinstance(end, int):
        raise TypeError("cue span offsets must be integers")
    if start < 0 or end <= start or end > len(original_text):
        raise ValueError("cue span is outside original_text")
    if not isinstance(span_text, str) or original_text[start:end] != span_text:
        raise ValueError("cue span_text does not match original_text at its offsets")
    return original_text[:start] + original_text[end:]


def _score_sequence(values: Iterable[Any], *, name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must contain probability scores")
    try:
        scores = [_probability(value, name=f"{name} score") for value in values]
    except TypeError as exc:
        raise ValueError(f"{name} must contain probability scores") from exc
    if not scores:
        raise ValueError(f"{name} must not be empty")
    return scores


def estimate_delta(
    original_scores: Iterable[Any],
    counterfactual_scores: Iterable[Any],
    *,
    link_clip: float = 1e-6,
) -> float:
    """Estimate paired positive cue influence on a clipped-logit scale.

    Pair independent evaluations by index under the same scorer settings.
    Each score is clipped and transformed before averaging.
    """

    original = _score_sequence(original_scores, name="original_scores")
    counterfactual = _score_sequence(
        counterfactual_scores, name="counterfactual_scores"
    )
    if len(original) != len(counterfactual):
        raise ValueError(
            "original_scores and counterfactual_scores must contain the same number "
            "of paired samples"
        )
    clip_value = _finite_number(link_clip, name="link_clip")
    if not 0.0 < clip_value < 0.5:
        raise ValueError("link_clip must be finite and in (0, 0.5)")

    def linked(score: float) -> float:
        bounded = min(1.0 - clip_value, max(clip_value, score))
        return math.log(bounded / (1.0 - bounded))

    differences = [
        linked(original_score) - linked(counterfactual_score)
        for original_score, counterfactual_score in zip(original, counterfactual)
    ]
    return max(0.0, math.fsum(differences) / len(differences))


def mean_score_maps(
    score_maps: Iterable[Mapping[str, Any]],
    *,
    missing_value: float = 0.0,
) -> dict[str, float]:
    """Average repeated score maps over their union of keys.

    ``missing_value=0`` matches the controller's intent-scorer semantics: an
    omitted intent in one repeated call contributes zero for that call.  Values
    that are present must still be valid probabilities; malformed values are
    never silently converted to zero.
    """

    missing = _probability(missing_value, name="missing_value")
    raw_samples = list(score_maps)
    if not raw_samples:
        return {}
    if any(not isinstance(sample, Mapping) for sample in raw_samples):
        raise ValueError("score_maps must contain mappings")

    samples: list[dict[str, Any]] = []
    for sample in raw_samples:
        normalized_sample: dict[str, Any] = {}
        for raw_key, value in sample.items():
            key = str(raw_key)
            if key in normalized_sample:
                raise ValueError(f"score map contains duplicate normalized key {key}")
            normalized_sample[key] = value
        samples.append(normalized_sample)

    keys = sorted({str(key) for sample in samples for key in sample})
    means: dict[str, float] = {}
    for key in keys:
        values: list[float] = []
        for sample in samples:
            if key not in sample:
                values.append(missing)
                continue
            values.append(_probability(sample[key], name=f"score for {key}"))
        means[key] = sum(values) / len(values)
    return means


def active_intents(
    intent_scores: Mapping[str, Any],
    threshold: float = 0.1,
) -> tuple[str, ...]:
    """Return deterministic intent IDs whose mean score meets ``threshold``."""

    if not isinstance(intent_scores, Mapping):
        raise TypeError("intent_scores must be a mapping")
    threshold_value = _probability(threshold, name="threshold")
    active: list[str] = []
    for raw_key, raw_value in intent_scores.items():
        key = str(raw_key)
        value = _probability(raw_value, name=f"intent score for {key}")
        if value >= threshold_value:
            active.append(key)
    return tuple(sorted(set(active)))


def estimate_intent_utility_cost(
    original_scores: Mapping[str, Any],
    counterfactual_scores: Mapping[str, Any],
    active_intents: Iterable[str],
) -> float:
    """Return the largest positive score drop among active intents."""

    if not isinstance(original_scores, Mapping) or not isinstance(
        counterfactual_scores, Mapping
    ):
        raise TypeError("intent scores must be mappings")
    if isinstance(active_intents, (str, bytes)):
        raise TypeError("active_intents must be an iterable of intent IDs")

    costs: list[float] = []
    for raw_intent in dict.fromkeys(str(item) for item in active_intents):
        if raw_intent not in original_scores:
            raise ValueError(f"active intent {raw_intent} is missing an original score")
        original = _probability(
            original_scores[raw_intent], name=f"original score for {raw_intent}"
        )
        counterfactual = _probability(
            counterfactual_scores.get(raw_intent, 0.0),
            name=f"counterfactual score for {raw_intent}",
        )
        costs.append(max(0.0, original - counterfactual))
    return max(costs, default=0.0)


def risk_utility_ratio(
    delta: Any,
    utility_cost: Any,
    epsilon: Any = 1e-6,
) -> float:
    """Return ``delta / (utility_cost + epsilon)`` for cue prioritization."""

    delta_value = _finite_number(delta, name="delta")
    utility_value = _finite_number(utility_cost, name="utility_cost")
    epsilon_value = _finite_number(epsilon, name="epsilon")
    if delta_value < 0.0:
        raise ValueError("delta must be non-negative")
    if utility_value < 0.0:
        raise ValueError("utility_cost must be non-negative")
    if epsilon_value <= 0.0:
        raise ValueError("epsilon must be positive")
    ratio = delta_value / (utility_value + epsilon_value)
    if not math.isfinite(ratio):
        raise ValueError("risk utility ratio must be finite; increase epsilon")
    return ratio


def modeled_residual_risk(
    prior_risk: Any,
    retained_deltas: Iterable[Any],
) -> float:
    """Combine retained cue effects with a prior in log-odds space.

    The prior is clamped away from the singular endpoints before taking its
    logit.  Retained deltas are finite nonnegative link-scale effects; they are
    deliberately not capped at one.  A numerically stable sigmoid guarantees
    an output in [0, 1].
    """

    prior = _finite_number(prior_risk, name="prior_risk")
    prior = min(1.0 - 1e-12, max(1e-12, prior))
    if isinstance(retained_deltas, (str, bytes)):
        raise TypeError("retained_deltas must contain numeric values")
    try:
        delta_values = [
            _finite_number(delta, name="retained delta") for delta in retained_deltas
        ]
    except TypeError as exc:
        raise ValueError("retained_deltas must contain numeric values") from exc

    if any(delta < 0.0 for delta in delta_values):
        raise ValueError("retained deltas must be nonnegative")
    if not any(delta_values):
        return prior

    log_odds = math.log(prior / (1.0 - prior)) + math.fsum(delta_values)
    if log_odds >= 0.0:
        modeled = 1.0 / (1.0 + math.exp(-log_odds))
    else:
        exp_log_odds = math.exp(log_odds)
        modeled = exp_log_odds / (1.0 + exp_log_odds)
    return min(1.0, max(0.0, modeled))


__all__ = [
    "active_intents",
    "attacker_risks_from_result",
    "canonicalize_attribute",
    "estimate_delta",
    "estimate_intent_utility_cost",
    "evidence_cues_from_chain",
    "make_counterfactual",
    "mean_score_maps",
    "modeled_residual_risk",
    "record_attribute",
    "risk_utility_ratio",
]
