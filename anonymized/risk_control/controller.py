"""Bounded post-rewrite risk-budget control for IntentAnony V2.

This module contains no provider, database, or dataset dependencies.  Model calls
are supplied as async callbacks so that the control logic remains independently
testable and auditable.
"""

from __future__ import annotations

import inspect
import math
import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .estimators import (
    canonicalize_attribute,
    estimate_delta,
    estimate_intent_utility_cost,
    evidence_cues_from_chain,
    make_counterfactual,
    mean_score_maps,
    modeled_residual_risk,
    record_attribute,
    risk_utility_ratio,
)
from .levels import (
    DEFAULT_LEVEL_BUDGETS,
    ExposureLevel,
    parse_level,
    strictest_level,
    tighten_level,
    validate_level_budgets,
)
from .models import (
    AttemptAction,
    AttemptAudit,
    AttributeAction,
    AttributeRiskCheck,
    CandidateUtilityCheck,
    CueScore,
    EvidenceCue,
    RewriteRequest,
    RiskControlResult,
)

RiskScorer = Callable[[str, Sequence[str], int], Awaitable[Mapping[str, float]]]
IntentScorer = Callable[[str, int], Awaitable[Mapping[str, float]]]
EvidenceExtractor = Callable[
    [str, Sequence[str], int],
    Awaitable[Mapping[str, Any]],
]
RewriteCallback = Callable[[RewriteRequest], Awaitable[str | Mapping[str, Any]]]
LevelResolver = Callable[
    [Mapping[str, float]],
    Mapping[str, str | ExposureLevel] | Awaitable[Mapping[str, str | ExposureLevel]],
]


class _RewriteAbstained(Exception):
    """Internal signal for the controller's reserved withholding sentinel."""


class _CandidateEvidenceIndeterminate(Exception):
    """Internal signal for a required candidate-side evidence scan failure."""


class _CandidateIntentIndeterminate(Exception):
    """Internal signal for a required candidate-side intent-score failure."""


@dataclass(frozen=True)
class RiskControllerConfig:
    """Runtime-only configuration for the V2 controller.

    Defaults are deterministic development controls.  They are deliberately not
    described as calibrated probabilities or evaluation results.
    """

    level_budgets: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_LEVEL_BUDGETS)
    )
    samples: int = 1
    intent_threshold: float = 0.1
    epsilon: float = 1e-6
    link_clip: float = 1e-6
    prior_risk: float | Mapping[str, float] = 0.05
    # Five attempts let an item starting at L0 visit every level:
    # L0 -> L1 -> L2 -> L3 -> BAN.
    max_attempts: int = 5
    fallback_text: str = "[CONTENT WITHHELD: PRIVACY BUDGET NOT MET]"
    strict: bool = True

    def __post_init__(self) -> None:
        validate_level_budgets(self.level_budgets)
        if type(self.samples) is not int or self.samples < 1:
            raise ValueError("samples must be at least 1")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not 0.0 <= self.intent_threshold <= 1.0:
            raise ValueError("intent_threshold must be in [0, 1]")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(self.link_clip) or not 0.0 < self.link_clip < 0.5:
            raise ValueError("link_clip must be finite and in (0, 0.5)")
        if not isinstance(self.fallback_text, str) or not self.fallback_text.strip():
            raise ValueError("fallback_text must be a non-empty string")


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _canonical_retention_text(value: str) -> str:
    """Normalize equivalent surface forms for conservative cue retention.

    NFKC catches compatibility variants such as full-width Latin characters;
    casefold catches casing changes; format controls and repeated whitespace are
    removed/collapsed so they cannot trivially hide a resolved BAN cue.
    """

    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = "".join(
        character for character in normalized if unicodedata.category(character) != "Cf"
    )
    return " ".join(normalized.split())


def _compact_retention_text(value: str) -> str:
    """Return an alphanumeric key that is robust to inserted separators."""

    return "".join(
        character
        for character in _canonical_retention_text(value)
        if character.isalnum()
    )


def _resolved_cue_is_retained(
    cue_text: str,
    canonical_candidate: str,
    compact_candidate: str,
) -> bool:
    canonical_cue = _canonical_retention_text(cue_text)
    if not canonical_cue:
        return False

    first_is_alnum = canonical_cue[0].isalnum()
    last_is_alnum = canonical_cue[-1].isalnum()
    literal_pattern = re.escape(canonical_cue)
    if first_is_alnum:
        literal_pattern = rf"(?<![^\W_]){literal_pattern}"
    if last_is_alnum:
        literal_pattern = rf"{literal_pattern}(?![^\W_])"
    if re.search(literal_pattern, canonical_candidate):
        return True

    compact_cue = _compact_retention_text(cue_text)
    if len(compact_cue) < 2:
        return False
    if compact_cue.isascii():
        separator = r"[\W_]*"
        body = separator.join(re.escape(character) for character in compact_cue)
        flexible_pattern = rf"(?<![^\W_]){body}(?![^\W_])"
        return re.search(flexible_pattern, canonical_candidate) is not None

    # In unsegmented scripts a cue can be adjacent to other letters.
    return compact_cue in compact_candidate


class RiskBudgetController:
    """Analyze cues, generate candidates, and enforce per-attribute budgets."""

    def __init__(self, config: RiskControllerConfig | None = None):
        self.config = config or RiskControllerConfig()
        self._budgets = validate_level_budgets(self.config.level_budgets)

    @staticmethod
    def _probability(value: Any, *, label: str) -> float:
        if isinstance(value, bool):
            raise TypeError(f"{label} must be finite and in [0, 1]")
        try:
            probability = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be finite and in [0, 1]") from exc
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"{label} must be finite and in [0, 1]")
        return probability

    def _prior_risks_for(self, attributes: Sequence[str]) -> dict[str, float]:
        """Validate priors and resolve attribute aliases without hidden defaults."""

        source = self.config.prior_risk
        if not isinstance(source, Mapping):
            prior = self._probability(source, label="prior risk")
            return {attribute: prior for attribute in attributes}

        canonical: dict[str, float] = {}
        for raw_attribute, raw_value in source.items():
            attribute = canonicalize_attribute(raw_attribute)
            if not attribute:
                raise ValueError(
                    f"prior risk mapping contains invalid attribute key {raw_attribute!r}"
                )
            value = self._probability(raw_value, label=f"prior risk for {attribute}")
            if attribute in canonical and canonical[attribute] != value:
                raise ValueError(
                    f"prior risk mapping contains conflicting aliases for {attribute}"
                )
            canonical[attribute] = value

        missing = [attribute for attribute in attributes if attribute not in canonical]
        if missing:
            raise ValueError(
                "prior risk mapping omitted protected attributes: " + ", ".join(missing)
            )
        return {attribute: canonical[attribute] for attribute in attributes}

    @staticmethod
    def _levels_for_attributes(
        attributes: Sequence[str],
        raw_levels: Mapping[str, str | ExposureLevel] | None,
        *,
        missing: ExposureLevel = ExposureLevel.BAN,
    ) -> dict[str, ExposureLevel]:
        """Normalize policy levels, defaulting missing decisions to BAN."""

        if raw_levels is None:
            return {attribute: missing for attribute in attributes}
        if not isinstance(raw_levels, Mapping):
            raise TypeError("base levels must be a mapping")

        canonical: dict[str, ExposureLevel] = {}
        for raw_attribute, raw_level in raw_levels.items():
            attribute = canonicalize_attribute(raw_attribute)
            if not attribute:
                raise ValueError(
                    f"base levels contain invalid attribute key {raw_attribute!r}"
                )
            level = parse_level(raw_level)
            if attribute in canonical and canonical[attribute] is not level:
                raise ValueError(
                    f"base levels contain conflicting aliases for {attribute}"
                )
            canonical[attribute] = level

        return {
            attribute: canonical.get(attribute, missing) for attribute in attributes
        }

    @staticmethod
    def _evidence_records(value: Any, *, label: str) -> tuple[Any, ...]:
        if isinstance(value, Mapping):
            return tuple(value.values())
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return tuple(value)
        raise ValueError(f"malformed evidence_chain: {label} must be a list or mapping")

    @classmethod
    def _validate_evidence_chain_shape(
        cls,
        evidence_chain: Mapping[str, Any],
        protected_attributes: Sequence[str],
    ) -> None:
        """Reject malformed or coverage-incomplete evidence before scoring.

        An explicit protected-attribute record with an empty chain is valid: it
        states that analysis found no cue.  Omitting that record is indeterminate
        and cannot make a BAN structural check pass vacuously.
        """

        if not isinstance(evidence_chain, Mapping):
            raise TypeError("evidence_chain must be a mapping")

        raw_attribute_records = evidence_chain.get("attributes", ())
        attribute_records = cls._evidence_records(
            raw_attribute_records, label="attributes"
        )
        expected = set(protected_attributes)
        covered: set[str] = set()
        unexpected: set[str] = set()

        for attribute_index, attribute_record in enumerate(attribute_records):
            if not isinstance(attribute_record, Mapping):
                raise TypeError(
                    "malformed evidence_chain: "
                    f"attributes[{attribute_index}] must be a mapping"
                )
            attribute = record_attribute(attribute_record)
            if not attribute:
                raise ValueError(
                    "malformed evidence_chain: "
                    f"attributes[{attribute_index}] has no valid attribute"
                )
            if attribute in covered:
                raise ValueError(
                    "malformed evidence_chain: "
                    f"attribute {attribute} appears more than once"
                )
            covered.add(attribute)
            if attribute not in expected:
                unexpected.add(attribute)

            if "privacy_inference_evidence_chain" not in attribute_record:
                raise ValueError(
                    "malformed evidence_chain: "
                    f"attributes[{attribute_index}] omitted "
                    "privacy_inference_evidence_chain"
                )
            step_records = cls._evidence_records(
                attribute_record["privacy_inference_evidence_chain"],
                label=(
                    f"attributes[{attribute_index}].privacy_inference_evidence_chain"
                ),
            )

            for step_index, step_record in enumerate(step_records):
                if not isinstance(step_record, Mapping):
                    raise TypeError(
                        "malformed evidence_chain: "
                        f"attributes[{attribute_index}].steps[{step_index}] "
                        "must be a mapping"
                    )
                if "evidence" not in step_record:
                    raise ValueError(
                        "malformed evidence_chain: "
                        f"attributes[{attribute_index}].steps[{step_index}] "
                        "omitted evidence"
                    )
                evidence = step_record["evidence"]
                if isinstance(evidence, str) and evidence.strip():
                    continue
                if (
                    isinstance(evidence, Sequence)
                    and not isinstance(evidence, (str, bytes))
                    and evidence
                    and all(isinstance(item, str) and item.strip() for item in evidence)
                ):
                    continue
                raise ValueError(
                    "malformed evidence_chain: "
                    f"attributes[{attribute_index}].steps[{step_index}].evidence "
                    "must contain at least one nonempty quote"
                )

        missing = [
            attribute for attribute in protected_attributes if attribute not in covered
        ]
        if missing:
            raise ValueError(
                "evidence_chain omitted protected attributes: " + ", ".join(missing)
            )
        if unexpected:
            raise ValueError(
                "evidence_chain contains attributes outside protected scope: "
                + ", ".join(sorted(unexpected))
            )

    @staticmethod
    def _canonical_attributes(attributes: Any) -> list[str]:
        if isinstance(attributes, (str, bytes)) or not isinstance(attributes, Sequence):
            return []
        canonical: list[str] = []
        for attribute in attributes:
            normalized = canonicalize_attribute(attribute)
            if normalized and normalized not in canonical:
                canonical.append(normalized)
        return canonical

    async def _risk_score_samples(
        self,
        scorer: RiskScorer,
        text: str,
        attributes: Sequence[str],
    ) -> tuple[dict[str, float], ...]:
        attributes = self._canonical_attributes(attributes)
        if not attributes:
            return ()

        samples: list[dict[str, float]] = []
        for sample_index in range(self.config.samples):
            raw = await _maybe_await(scorer(text, attributes, sample_index))
            if not isinstance(raw, Mapping):
                raise TypeError("risk scorer returned a non-mapping result")
            normalized: dict[str, float] = {}
            for key, value in raw.items():
                attribute = canonicalize_attribute(key)
                if not attribute:
                    continue
                if isinstance(value, bool):
                    continue
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(score) and 0.0 <= score <= 1.0:
                    normalized[attribute] = max(score, normalized.get(attribute, score))
            missing = [
                attribute for attribute in attributes if attribute not in normalized
            ]
            if missing:
                raise ValueError(
                    f"risk scorer omitted attributes: {', '.join(missing)}"
                )
            samples.append(
                {attribute: normalized[attribute] for attribute in attributes}
            )

        return tuple(samples)

    async def _mean_risk_scores(
        self,
        scorer: RiskScorer,
        text: str,
        attributes: Sequence[str],
    ) -> dict[str, float]:
        samples = await self._risk_score_samples(scorer, text, attributes)
        if not samples:
            return {}

        return {
            attribute: math.fsum(sample[attribute] for sample in samples) / len(samples)
            for attribute in samples[0]
        }

    async def _mean_intent_scores(
        self,
        scorer: IntentScorer,
        text: str,
    ) -> dict[str, float]:
        samples: list[Mapping[str, float]] = []
        for sample_index in range(self.config.samples):
            raw = await _maybe_await(scorer(text, sample_index))
            if not isinstance(raw, Mapping):
                raise TypeError("intent scorer returned a non-mapping result")
            samples.append(raw)

        return mean_score_maps(samples)

    @staticmethod
    def _fallback(
        final_levels: Mapping[str, str],
        attempts: list[AttemptAudit],
        risk_plan: Mapping[str, Any],
        unresolved_evidence: list[dict[str, Any]],
        fallback_text: str,
        error: str | None = None,
    ) -> RiskControlResult:
        return RiskControlResult(
            text=fallback_text,
            status="fallback",
            attempts=attempts,
            final_levels=dict(final_levels),
            risk_plan=dict(risk_plan),
            unresolved_evidence=list(unresolved_evidence),
            error=error,
        )

    async def _scan_candidate(
        self,
        extractor: EvidenceExtractor,
        candidate: str,
        attributes: Sequence[str],
        attempt: int,
    ) -> dict[str, list[EvidenceCue]]:
        try:
            chain = await _maybe_await(extractor(candidate, attributes, attempt))
            self._validate_evidence_chain_shape(chain, attributes)
            fresh_cues, unresolved = evidence_cues_from_chain(candidate, chain)
        except Exception as exc:
            raise _CandidateEvidenceIndeterminate from exc
        if unresolved:
            raise _CandidateEvidenceIndeterminate
        by_attribute: dict[str, list[EvidenceCue]] = {attr: [] for attr in attributes}
        for cue in fresh_cues:
            by_attribute[cue.attribute].append(cue)
        return by_attribute

    def _check_risks(
        self,
        candidate: str,
        cues: Sequence[EvidenceCue],
        cue_scores: Sequence[CueScore],
        current_levels: Mapping[str, ExposureLevel],
        prior_risks: Mapping[str, float],
        fresh_risks: Mapping[str, float],
        fresh_evidence_by_attribute: Mapping[str, list[EvidenceCue]],
    ) -> dict[str, AttributeRiskCheck]:
        checks: dict[str, AttributeRiskCheck] = {}
        canonical_candidate = _canonical_retention_text(candidate)
        compact_candidate = _compact_retention_text(candidate)
        for attribute in current_levels:
            retained_scores = [
                cue_score
                for cue, cue_score in zip(cues, cue_scores, strict=True)
                if cue.attribute == attribute
                and _resolved_cue_is_retained(
                    cue.span_text,
                    canonical_candidate,
                    compact_candidate,
                )
            ]
            retained = [score.delta for score in retained_scores]
            modeled = modeled_residual_risk(prior_risks[attribute], retained)
            fresh = fresh_risks[attribute]
            budget = self._budgets[current_levels[attribute].value]
            observed = max(modeled, fresh)
            risk_violation = budget == 0.0 or observed > budget
            attribute_fresh_cues = fresh_evidence_by_attribute[attribute]
            original_attribute_cues = [
                cue for cue in cues if cue.attribute == attribute
            ]
            new_evidence_count = sum(
                not any(
                    _resolved_cue_is_retained(
                        original_cue.span_text,
                        _canonical_retention_text(fresh_cue.span_text),
                        _compact_retention_text(fresh_cue.span_text),
                    )
                    for original_cue in original_attribute_cues
                )
                for fresh_cue in attribute_fresh_cues
            )
            reason_codes = []
            if risk_violation:
                reason_codes.append("risk_budget_exceeded")
            if current_levels[attribute] is ExposureLevel.BAN:
                if retained_scores:
                    reason_codes.append("ban_retained_resolved_cue")
                if attribute_fresh_cues:
                    reason_codes.append("ban_fresh_evidence_present")
            checks[attribute] = AttributeRiskCheck(
                attribute=attribute,
                modeled_risk=modeled,
                fresh_risk=fresh,
                budget=budget,
                violation=bool(reason_codes),
                magnitude=max(0.0, observed - budget),
                retained_cue_count=len(retained_scores),
                reason_codes=tuple(reason_codes),
                fresh_evidence_count=len(attribute_fresh_cues),
                new_evidence_count=new_evidence_count,
                evidence_status="complete",
                risk_ratio=(observed / budget if budget > 0.0 else None),
            )
        return checks

    async def _check_intents(
        self,
        intent_scorer: IntentScorer,
        candidate: str,
        active_intents: tuple[str, ...],
        original_intents: Mapping[str, float],
    ) -> CandidateUtilityCheck:
        try:
            candidate_intents = await self._mean_intent_scores(intent_scorer, candidate)
        except Exception as exc:
            raise _CandidateIntentIndeterminate from exc
        lost_active_intents = tuple(
            intent
            for intent in active_intents
            if candidate_intents.get(intent, 0.0) < self.config.intent_threshold
        )
        max_active_intent_drop = estimate_intent_utility_cost(
            original_intents,
            candidate_intents,
            active_intents,
        )
        return CandidateUtilityCheck(
            candidate_intent_scores=dict(candidate_intents),
            active_intents=active_intents,
            max_active_intent_drop=max_active_intent_drop,
            lost_active_intents=lost_active_intents,
            violation=bool(lost_active_intents),
            reason_codes=(("active_intent_lost",) if lost_active_intents else ()),
        )

    async def run(
        self,
        *,
        original_text: str,
        protected_attributes: Sequence[str],
        evidence_chain: Mapping[str, Any],
        risk_scorer: RiskScorer,
        intent_scorer: IntentScorer,
        rewrite: RewriteCallback,
        base_levels: Mapping[str, str | ExposureLevel] | None = None,
        level_resolver: LevelResolver | None = None,
        fresh_evidence_extractor: EvidenceExtractor | None = None,
    ) -> RiskControlResult:
        """Run the complete counterfactual analysis and bounded post-check loop."""

        if not isinstance(original_text, str):
            raise TypeError("original_text must be a string")

        scope_is_sequence = isinstance(
            protected_attributes, Sequence
        ) and not isinstance(protected_attributes, (str, bytes))
        raw_attributes = list(protected_attributes) if scope_is_sequence else []
        scope_has_invalid_item = any(
            not canonicalize_attribute(attribute) for attribute in raw_attributes
        )
        attributes = self._canonical_attributes(protected_attributes)
        if not attributes or scope_has_invalid_item:
            return self._fallback(
                {},
                [],
                {
                    "analysis_status": "indeterminate",
                    "reason": "no_valid_protected_attributes",
                },
                [],
                self.config.fallback_text,
                error="no_valid_protected_attributes",
            )

        if fresh_evidence_extractor is None:
            return self._fallback(
                {attribute: ExposureLevel.BAN.value for attribute in attributes},
                [],
                {"analysis_status": "indeterminate"},
                [],
                self.config.fallback_text,
                error="candidate_evidence_extractor_required",
            )

        fail_levels = {attribute: ExposureLevel.BAN.value for attribute in attributes}
        unresolved: list[dict[str, Any]] = []
        try:
            self._validate_evidence_chain_shape(evidence_chain, attributes)
            cues, unresolved = evidence_cues_from_chain(original_text, evidence_chain)
            # A source cue that cannot be grounded to one exact occurrence has
            # no defensible counterfactual contribution.  Treating it as absent
            # would silently set an unknown Delta to zero, so the strict V2
            # controller withholds before making any scorer or rewrite call.
            if unresolved:
                raise ValueError("unresolved_source_evidence")
            prior_risks = self._prior_risks_for(attributes)

            # With a resolver, static rules are additional per-attribute floors.
            # Missing resolver decisions still default to BAN.
            initial_levels = self._levels_for_attributes(
                attributes,
                base_levels,
                missing=ExposureLevel.L0
                if level_resolver is not None
                else ExposureLevel.BAN,
            )

            original_risk_samples = await self._risk_score_samples(
                risk_scorer, original_text, attributes
            )
            original_risks = {
                attribute: math.fsum(
                    sample[attribute] for sample in original_risk_samples
                )
                / len(original_risk_samples)
                for attribute in attributes
            }
            original_intents = await self._mean_intent_scores(
                intent_scorer, original_text
            )
            active_intents = tuple(
                key
                for key, value in sorted(original_intents.items())
                if value >= self.config.intent_threshold
            )

            if not active_intents:
                initial_levels = {
                    attribute: ExposureLevel.BAN for attribute in attributes
                }
            elif level_resolver is not None:
                resolved_levels = await _maybe_await(
                    level_resolver(dict(original_intents))
                )
                dynamic = self._levels_for_attributes(attributes, resolved_levels)
                initial_levels = {
                    attr: strictest_level((initial_levels[attr], dynamic[attr]))
                    for attr in attributes
                }

            cue_scores: list[CueScore] = []
            for cue in cues:
                counterfactual = cue.counterfactual_text or make_counterfactual(
                    original_text, cue
                )
                counterfactual_risk_samples = await self._risk_score_samples(
                    risk_scorer, counterfactual, attributes
                )
                counterfactual_risks = {
                    cue.attribute: math.fsum(
                        sample[cue.attribute] for sample in counterfactual_risk_samples
                    )
                    / len(counterfactual_risk_samples)
                }
                counterfactual_intents = await self._mean_intent_scores(
                    intent_scorer, counterfactual
                )
                delta = estimate_delta(
                    [sample[cue.attribute] for sample in original_risk_samples],
                    [sample[cue.attribute] for sample in counterfactual_risk_samples],
                    link_clip=self.config.link_clip,
                )
                utility_cost = estimate_intent_utility_cost(
                    original_intents,
                    counterfactual_intents,
                    active_intents,
                )
                cue_scores.append(
                    CueScore(
                        attribute=cue.attribute,
                        cue_id=cue.cue_id,
                        delta=delta,
                        utility_cost=utility_cost,
                        rho=risk_utility_ratio(
                            delta, utility_cost, epsilon=self.config.epsilon
                        ),
                        original_risk=original_risks[cue.attribute],
                        counterfactual_risk=counterfactual_risks[cue.attribute],
                        active_intents=active_intents,
                    )
                )

            ranked_pairs = sorted(
                zip(cues, cue_scores),
                key=lambda pair: (-pair[1].rho, pair[1].cue_id),
            )
            cues = [cue for cue, _ in ranked_pairs]
            cue_scores = [score for _, score in ranked_pairs]
        except Exception as exc:
            if not self.config.strict:
                raise
            return self._fallback(
                fail_levels,
                [],
                {"analysis_status": "indeterminate"},
                unresolved,
                self.config.fallback_text,
                error=f"risk_analysis_failed: {exc}",
            )

        risk_plan = {
            "original_risk": original_risks,
            "prior_risk": prior_risks,
            "intent_scores": original_intents,
            "active_intents": list(active_intents),
            "cue_scores": [cue_score.to_dict() for cue_score in cue_scores],
        }

        current_levels = dict(initial_levels)
        attempts: list[AttemptAudit] = []
        last_error: str | None = None

        for attempt_index in range(self.config.max_attempts):
            level_values = {
                attribute: current_levels[attribute].value for attribute in attributes
            }
            budget_values = {
                attribute: self._budgets[level]
                for attribute, level in level_values.items()
            }
            request = RewriteRequest(
                original_text=original_text,
                attempt=attempt_index,
                levels=dict(level_values),
                budgets=dict(budget_values),
                cues=tuple(cues),
                cue_scores=tuple(cue_scores),
                intent_scores=dict(original_intents),
                active_intents=active_intents,
            )

            checks: dict[str, AttributeRiskCheck] = {}
            utility_check: CandidateUtilityCheck | None = None
            candidate = ""
            # Each attempt starts clean.  Any indeterminate required post-check
            # below fails closed immediately, so stale errors never cross an
            # accepted retry boundary.
            last_error = None
            try:
                raw_candidate = await _maybe_await(rewrite(request))
                if isinstance(raw_candidate, Mapping):
                    raw_candidate = raw_candidate.get("anonymized_text")
                if not isinstance(raw_candidate, str) or not raw_candidate.strip():
                    raise ValueError(
                        "rewrite returned an empty or non-string candidate"
                    )
                candidate = raw_candidate
                if candidate.strip() == self.config.fallback_text.strip():
                    raise _RewriteAbstained

                fresh_risks = await self._mean_risk_scores(
                    risk_scorer, candidate, attributes
                )

                utility_check = await self._check_intents(
                    intent_scorer, candidate, active_intents, original_intents
                )
                fresh_evidence_by_attribute = await self._scan_candidate(
                    fresh_evidence_extractor, candidate, attributes, attempt_index
                )
                checks = self._check_risks(
                    candidate,
                    cues,
                    cue_scores,
                    current_levels,
                    prior_risks,
                    fresh_risks,
                    fresh_evidence_by_attribute,
                )
            except Exception as exc:  # noqa: BLE001 - All callback failures block release.
                if isinstance(exc, _RewriteAbstained):
                    reason = last_error = "rewrite_abstained"
                elif isinstance(exc, _CandidateEvidenceIndeterminate):
                    reason = last_error = "candidate_evidence_indeterminate"
                elif isinstance(exc, _CandidateIntentIndeterminate):
                    reason = last_error = "candidate_intent_indeterminate"
                else:
                    reason = "post_check_indeterminate"
                    last_error = f"post_check_failed: {exc}"
                for attribute, budget in budget_values.items():
                    checks[attribute] = AttributeRiskCheck(
                        attribute=attribute,
                        modeled_risk=1.0,
                        fresh_risk=1.0,
                        budget=budget,
                        violation=True,
                        magnitude=1.0 - budget,
                        reason_codes=(reason,),
                        evidence_status="indeterminate",
                    )

            violating = [
                attribute for attribute, check in checks.items() if check.violation
            ]
            utility_violation = bool(
                utility_check is not None and utility_check.violation
            )
            ban_violation = any(
                current_levels[attribute] is ExposureLevel.BAN
                for attribute in violating
            )
            if last_error is not None or ban_violation:
                action = AttemptAction.FALLBACK
            elif not violating and not utility_violation:
                action = AttemptAction.ACCEPTED
            elif attempt_index + 1 >= self.config.max_attempts:
                action = AttemptAction.FALLBACK
            elif violating:
                action = AttemptAction.TIGHTEN
            else:
                action = AttemptAction.RETRY

            for attribute, check in checks.items():
                if action is AttemptAction.ACCEPTED:
                    check.action = AttributeAction.ACCEPTED
                elif action is AttemptAction.FALLBACK:
                    check.action = AttributeAction.FALLBACK
                elif attribute in violating:
                    check.action = AttributeAction.TIGHTEN
                else:
                    check.action = AttributeAction.HOLD

            attempts.append(
                AttemptAudit(
                    attempt=attempt_index,
                    levels=level_values,
                    budgets=budget_values,
                    checks=checks,
                    action=action,
                    utility_check=utility_check,
                )
            )

            if action is AttemptAction.ACCEPTED:
                return RiskControlResult(
                    text=candidate,
                    status="accepted",
                    attempts=attempts,
                    final_levels=level_values,
                    risk_plan=risk_plan,
                    unresolved_evidence=unresolved,
                )

            if action is AttemptAction.FALLBACK:
                current_levels = {
                    attribute: ExposureLevel.BAN for attribute in attributes
                }
                break

            for attribute in violating:
                current_levels[attribute] = tighten_level(current_levels[attribute])

        final_levels = {
            attribute: current_levels[attribute].value for attribute in attributes
        }
        return self._fallback(
            final_levels,
            attempts,
            risk_plan,
            unresolved,
            self.config.fallback_text,
            error=last_error or "risk_budget_exhausted",
        )
