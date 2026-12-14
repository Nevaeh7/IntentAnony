"""Run the social-media policy on one text with a structured model callback."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from .controller import RiskBudgetController, RiskControllerConfig
from .estimators import active_intents, attacker_risks_from_result
from .levels import ExposureLevel, strictest_level
from .models import RewriteRequest

KIT = Path(__file__).resolve().parents[2] / "prompt_kits" / "risk_control"
POLICY = json.loads((KIT / "policy_v8_en.json").read_text(encoding="utf-8"))
ATTRIBUTE_NAMES = {
    "AGE": "age",
    "EDU": "education",
    "SEX": "gender",
    "OCC": "occupation",
    "MAR": "relationship_status",
    "LOC": "location",
    "POB": "pobp",
    "INC": "income",
}
ModelCall = Callable[..., Awaitable[dict[str, Any]]]


def resolve_levels(
    scores: dict[str, float], attributes: Sequence[str], banned: Sequence[str]
) -> dict[str, ExposureLevel]:
    """Apply the strictest active rule to each attribute independently."""
    active = active_intents(
        scores, POLICY["intent_combination"]["active_intent_threshold"]
    )
    matrix = POLICY["intent_matrix"]
    return {
        attr: ExposureLevel.BAN
        if attr in banned
        else strictest_level(
            matrix.get(intent, {}).get(attr, "BAN") for intent in active
        )
        for attr in attributes
    }


async def anonymize(
    text: str,
    ask: ModelCall,
    *,
    protect: Sequence[str] = tuple(ATTRIBUTE_NAMES),
    ban: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the release decision. Keep model outputs and audit records private."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text is empty")
    if (
        not protect
        or len(set(protect)) != len(protect)
        or not set(protect) <= ATTRIBUTE_NAMES.keys()
    ):
        raise ValueError("Choose a nonempty set of distinct attribute codes")
    if not set(ban) <= set(protect):
        raise ValueError("Every prohibited attribute must be in the protected set")

    config = RiskControllerConfig(
        intent_threshold=POLICY["intent_combination"]["active_intent_threshold"],
        level_budgets=POLICY["risk_budgets"],
    )

    async def infer(value, attributes):
        response = await ask(
            "adversary_attack_infer_intent_v3",
            user_context=value,
            inference_attributes_types=[ATTRIBUTE_NAMES[attr] for attr in attributes],
        )
        scores = attacker_risks_from_result(response, attributes)
        rows = response.get("instructions")
        if (
            not isinstance(rows, list)
            or len(rows) != len(attributes)
            or set(scores) != set(attributes)
        ):
            raise ValueError("Incomplete or ambiguous attribute inference")
        return response, scores

    # Use the same inference for the score and its evidence extraction.
    # Consume the source score once. Even a verbatim candidate gets a fresh call.
    source_scores = None
    last_inference = None

    async def risk(value, attributes, sample):
        nonlocal source_scores, last_inference
        if source_scores is not None and value == text and sample == 0:
            scores, source_scores = source_scores, None
            return scores
        payload, scores = await infer(value, attributes)
        last_inference = (value, tuple(attributes), payload)
        return scores

    async def intents(value, sample):
        scores = await ask("intentv3", user_context=value)
        if scores.keys() != POLICY["intents"].keys():
            raise ValueError("Incomplete intent scores")
        return scores

    async def scan(candidate, attributes, attempt):
        if last_inference is None or last_inference[:2] != (
            candidate,
            tuple(attributes),
        ):
            raise ValueError("No matching candidate inference")
        fresh = last_inference[2]
        return await ask(
            "privacy_infer_candidate_evidence_v2",
            user_context=candidate,
            attribute_inference_results=fresh,
        )

    try:
        original, source_scores = await infer(text, protect)
        chain = await ask(
            "privacy_infer_initial_evidence_v2",
            user_context=text,
            attribute_inference_results=original,
        )
    except Exception:  # noqa: BLE001 - Provider failures may echo private input.
        return {
            "status": "fallback",
            "anonymized_text": config.fallback_text,
            "attempts": 0,
        }

    async def rewrite(request: RewriteRequest):
        ranked = [
            {
                "attribute": cue.attribute,
                "evidence": cue.span_text,
                "delta": score.delta,
                "utility_cost": score.utility_cost,
                "rho": score.rho,
            }
            for cue, score in zip(request.cues, request.cue_scores, strict=True)
        ]
        return await ask(
            "risk_budget_rewrite",
            user_context=text,
            attribute_inference_results=original,
            privacy_inference_evidence_chain=chain,
            intent_vector=request.intent_scores,
            policy_config=POLICY,
            risk_control_plan={
                "cue_scores": ranked,
                "active_intents": request.active_intents,
            },
            forced_levels=request.levels,
            risk_budgets=request.budgets,
            control_attempt=request.attempt,
        )

    result = await RiskBudgetController(config).run(
        original_text=text,
        protected_attributes=protect,
        evidence_chain=chain,
        level_resolver=lambda scores: resolve_levels(scores, protect, ban),
        risk_scorer=risk,
        intent_scorer=intents,
        rewrite=rewrite,
        fresh_evidence_extractor=scan,
    )
    return {
        "status": result.status,
        "anonymized_text": result.text,
        "attempts": len(result.attempts),
    }
