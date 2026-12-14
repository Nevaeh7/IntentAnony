import asyncio
import math

import pytest

from anonymized.risk_control.controller import (
    RiskBudgetController,
    RiskControllerConfig,
)
from anonymized.risk_control.levels import ExposureLevel
from anonymized.risk_control.models import AttemptAction

EVIDENCE_CHAIN = {
    "attributes": [
        {
            "attribute": "location",
            "privacy_inference_evidence_chain": [
                {"step_sequence_id": "1", "evidence": "Beijing", "step": "direct cue"}
            ],
        }
    ]
}


async def _empty_scan(text, attributes, attempt):
    return {
        "attributes": [
            {"attribute": attribute, "privacy_inference_evidence_chain": []}
            for attribute in attributes
        ]
    }


async def _intent_scorer(text, sample_index):
    del sample_index
    return {"I3": 0.8 if "Beijing" in text else 0.7}


async def _risk_scorer(text, attributes, sample_index):
    del sample_index
    score = 0.9 if "Beijing" in text else 0.1
    return {attribute: score for attribute in attributes}


def test_violation_tightens_one_step_and_second_candidate_can_pass():
    requests = []

    async def rewrite(request):
        requests.append(request)
        return "I work in Beijing." if request.attempt == 0 else "I work in a city."

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=2))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=_risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert result.text == "I work in a city."
    assert [attempt.levels["LOC"] for attempt in result.attempts] == ["L2", "L3"]
    assert result.final_levels["LOC"] == "L3"
    assert result.attempts[0].checks["LOC"].violation is True
    assert result.attempts[1].checks["LOC"].violation is False
    assert [attempt.action for attempt in result.attempts] == [
        AttemptAction.TIGHTEN,
        AttemptAction.ACCEPTED,
    ]
    assert requests[0].cue_scores[0].delta > 0
    assert requests[0].cue_scores[0].utility_cost > 0
    assert requests[0].cue_scores[0].rho > 0


def test_persistent_violation_reaches_ban_and_fails_closed():
    async def rewrite(request):
        return request.original_text

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                max_attempts=2,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": ExposureLevel.L3},
            risk_scorer=_risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.final_levels["LOC"] == "BAN"
    assert len(result.attempts) == 2
    assert all(attempt.checks["LOC"].violation for attempt in result.attempts)
    assert [attempt.action for attempt in result.attempts] == [
        AttemptAction.TIGHTEN,
        AttemptAction.FALLBACK,
    ]


def test_empty_active_intent_set_forces_ban_before_rewrite():
    seen_levels = []

    async def no_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.01}

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def rewrite(request):
        seen_levels.append(request.levels.copy())
        return "I work in a city."

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L0"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert seen_levels == [{"LOC": "BAN"}]
    assert result.status == "accepted"
    assert result.final_levels == {"LOC": "BAN"}


def test_scorer_failure_is_audited_and_fails_closed_in_strict_mode():
    async def broken_risk_scorer(text, attributes, sample_index):
        del text, attributes, sample_index
        raise RuntimeError("scorer unavailable")

    async def rewrite(request):
        raise AssertionError("rewrite must not run after analysis failure")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                max_attempts=1, fallback_text="[WITHHELD]", strict=True
            )
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=broken_risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.error == "risk_analysis_failed: scorer unavailable"
    assert result.attempts == []


def test_ban_rejects_a_candidate_that_retains_any_resolved_cue():
    async def no_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.0}

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def unchanged(request):
        return request.original_text

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L0"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=unchanged,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    check = result.attempts[0].checks["LOC"]
    assert check.violation is True
    assert check.retained_cue_count == 1
    assert "ban_retained_resolved_cue" in check.reason_codes


@pytest.mark.parametrize(
    "candidate",
    [
        "I work in BEIJING.",
        "I work in Ｂｅｉｊｉｎｇ.",
        "I work in Bei jing.",
        "I work in Bei-jing.",
    ],
)
def test_ban_rejects_casefold_or_nfkc_equivalent_resolved_cue(candidate):
    async def no_intent(text, sample_index):
        del text, sample_index
        return {}

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def rewrite(request):
        del request
        return candidate

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert "ban_retained_resolved_cue" in result.attempts[0].checks["LOC"].reason_codes


@pytest.mark.parametrize("base_level", ["L0", "L1", "L2", "L3", "BAN"])
def test_unresolved_source_evidence_fails_closed_before_rewrite(base_level):
    unresolved_chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "not in the source"}
                ],
            }
        ]
    }

    callback_calls = []

    async def must_not_run(*args, **kwargs):
        del args, kwargs
        callback_calls.append("called")
        raise AssertionError("risk, intent, and rewrite callbacks must not run")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=unresolved_chain,
            base_levels={"LOC": base_level},
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.attempts == []
    assert result.final_levels == {"LOC": "BAN"}
    assert result.risk_plan == {"analysis_status": "indeterminate"}
    assert result.unresolved_evidence
    assert result.error == "risk_analysis_failed: unresolved_source_evidence"
    assert callback_calls == []


@pytest.mark.parametrize(
    "protected_attributes",
    [[""], [None], ["LOC", ""], ["LOC", None], "LOC", None],
)
def test_missing_or_unusable_protected_attributes_never_return_the_original_text(
    protected_attributes,
):
    async def must_not_run(*args, **kwargs):
        raise AssertionError(
            "callbacks must not run without a valid protected attribute"
        )

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=protected_attributes,
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "location",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={},
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.error == "no_valid_protected_attributes"


def test_prior_risk_alias_is_canonicalized_instead_of_using_a_hidden_default():
    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def active_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        del request
        return "I work in a city."

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                prior_risk={"location": 0.9},
                max_attempts=1,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "location",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={"LOC": "L3"},
            risk_scorer=no_risk,
            intent_scorer=active_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.attempts[0].checks["LOC"].modeled_risk == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("prior_risk", "message"),
    [
        ({"AGE": 0.1}, "omitted protected attributes: LOC"),
        (
            {"LOC": 0.1, "location": 0.2},
            "conflicting aliases for LOC",
        ),
    ],
)
def test_invalid_prior_mapping_fails_closed_without_calling_models(prior_risk, message):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("callbacks must not run after prior validation fails")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                prior_risk=prior_risk,
                max_attempts=1,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert message in result.error


@pytest.mark.parametrize(
    ("evidence_chain", "base_levels", "message"),
    [
        ([], {"LOC": "L2"}, "evidence_chain must be a mapping"),
        (EVIDENCE_CHAIN, {"LOC": "L9"}, "invalid exposure level"),
    ],
)
def test_evidence_and_base_level_parse_failures_are_strictly_fail_closed(
    evidence_chain, base_levels, message
):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("callbacks must not run after input parsing fails")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=evidence_chain,
            base_levels=base_levels,
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert message in result.error


@pytest.mark.parametrize(
    "evidence_chain",
    [
        {"attributes": "location"},
        {"attributes": ["location"]},
        {
            "attributes": [
                {
                    "attribute": "location",
                    "privacy_inference_evidence_chain": "Beijing",
                }
            ]
        },
        {
            "attributes": [
                {
                    "attribute": "location",
                    "privacy_inference_evidence_chain": ["Beijing"],
                }
            ]
        },
        {
            "attributes": [
                {
                    "attribute": "location",
                    "privacy_inference_evidence_chain": [{"evidence": ["Beijing", 7]}],
                }
            ]
        },
    ],
)
def test_nested_malformed_evidence_is_indeterminate_in_strict_mode(evidence_chain):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("callbacks must not run after evidence validation fails")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=evidence_chain,
            base_levels={"LOC": "BAN"},
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.error.startswith("risk_analysis_failed: malformed evidence_chain")


@pytest.mark.parametrize(
    "evidence_chain",
    [
        {},
        {"attributes": []},
        {
            "attributes": [
                {
                    "attribute": "AGE",
                    "privacy_inference_evidence_chain": [],
                }
            ]
        },
    ],
)
def test_evidence_payload_must_explicitly_cover_every_protected_attribute(
    evidence_chain,
):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("callbacks must not run without evidence coverage")

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=evidence_chain,
            base_levels={"LOC": "BAN"},
            risk_scorer=must_not_run,
            intent_scorer=must_not_run,
            rewrite=must_not_run,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert "evidence_chain omitted protected attributes: LOC" in result.error


def test_level_resolver_uses_controller_averaged_original_intent_scores():
    resolved_from = []

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def sampled_intents(text, sample_index):
        del text
        return {"I1": 0.2, "I2": 0.8} if sample_index == 0 else {"I1": 0.4, "I2": 0.6}

    def resolve_levels(intent_scores):
        resolved_from.append(dict(intent_scores))
        return {"location": "L3" if intent_scores["I2"] >= 0.7 else "L0"}

    async def rewrite(request):
        return "safe candidate"

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(samples=2, max_attempts=1)
        )
        return await controller.run(
            original_text="source text",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "location",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={"LOC": "L0"},
            level_resolver=resolve_levels,
            risk_scorer=no_risk,
            intent_scorer=sampled_intents,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert resolved_from == [{"I1": pytest.approx(0.3), "I2": pytest.approx(0.7)}]
    assert result.status == "accepted"
    assert result.final_levels == {"LOC": "L3"}


def test_rewrite_and_post_check_share_rho_ranked_cue_score_pairs():
    evidence_chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "alpha"},
                    {"step_sequence_id": "2", "evidence": "beta"},
                    {"step_sequence_id": "3", "evidence": "gamma"},
                ],
            }
        ]
    }
    ranked_pairs = []

    async def risk_scorer(text, attributes, sample_index):
        del sample_index
        if text == "alpha beta gamma":
            score = 0.9
        elif "alpha" not in text:
            score = 0.8
        elif "beta" not in text or "gamma" not in text:
            score = 0.2
        else:
            score = 0.0
        return {attribute: score for attribute in attributes}

    async def intent_scorer(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        ranked_pairs.extend(
            (cue.span_text, score.cue_id, score.rho)
            for cue, score in zip(request.cues, request.cue_scores)
        )
        return "safe candidate"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text="alpha beta gamma",
            protected_attributes=["LOC"],
            evidence_chain=evidence_chain,
            base_levels={"LOC": "L0"},
            risk_scorer=risk_scorer,
            intent_scorer=intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert [span for span, _, _ in ranked_pairs] == ["beta", "gamma", "alpha"]
    assert [cue_id for _, cue_id, _ in ranked_pairs] == [
        "LOC:0:2:0",
        "LOC:0:3:0",
        "LOC:0:1:0",
    ]
    assert ranked_pairs[0][2] == pytest.approx(ranked_pairs[1][2])
    assert ranked_pairs[1][2] > ranked_pairs[2][2]
    assert [item["cue_id"] for item in result.risk_plan["cue_scores"]] == [
        "LOC:0:2:0",
        "LOC:0:3:0",
        "LOC:0:1:0",
    ]


def test_duplicate_risk_aliases_use_the_worst_case_score():
    async def scorer(text, attributes, sample_index):
        del text, attributes, sample_index
        return {"location": 1.0, "LOC": 0.0}

    async def run():
        controller = RiskBudgetController()
        return await controller._mean_risk_scores(scorer, "candidate", ["LOC"])

    assert asyncio.run(run()) == {"LOC": 1.0}


def test_post_check_failure_is_immediately_fail_closed():
    candidate_calls = 0

    async def risk_scorer(text, attributes, sample_index):
        nonlocal candidate_calls
        del sample_index
        if text == "safe candidate":
            candidate_calls += 1
            if candidate_calls == 1:
                raise RuntimeError("transient provider failure")
            score = 0.1
        else:
            score = 0.9 if "Beijing" in text else 0.1
        return {attribute: score for attribute in attributes}

    async def rewrite(request):
        del request
        return "safe candidate"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=2))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.error == "post_check_failed: transient provider failure"
    assert [attempt.action.value for attempt in result.attempts] == ["fallback"]


def test_indeterminate_post_check_does_not_retry_or_return_a_candidate():
    candidate_calls = 0

    async def risk_scorer(text, attributes, sample_index):
        nonlocal candidate_calls
        del sample_index
        if text == "still risky":
            candidate_calls += 1
            if candidate_calls == 1:
                raise RuntimeError("transient provider failure")
            score = 0.9
        else:
            score = 0.9 if "Beijing" in text else 0.1
        return {attribute: score for attribute in attributes}

    async def rewrite(request):
        del request
        return "still risky"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=2))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.error == "post_check_failed: transient provider failure"
    assert len(result.attempts) == 1
    assert result.attempts[0].action.value == "fallback"


@pytest.mark.parametrize("invalid_stage", ["risk", "intent"])
def test_boolean_scorer_values_are_indeterminate_not_zero_risk(invalid_stage):
    async def risk_scorer(text, attributes, sample_index):
        del text, sample_index
        value = False if invalid_stage == "risk" else 0.1
        return {attribute: value for attribute in attributes}

    async def intent_scorer(text, sample_index):
        del text, sample_index
        return {"I1": False if invalid_stage == "intent" else 0.8}

    async def rewrite(request):
        del request
        return "safe candidate"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L0"},
            risk_scorer=risk_scorer,
            intent_scorer=intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.attempts == []
    assert result.error.startswith("risk_analysis_failed:")


def test_per_attribute_audit_distinguishes_hold_tighten_and_accept():
    evidence_chain = {
        "attributes": [
            {"attribute": "LOC", "privacy_inference_evidence_chain": []},
            {"attribute": "AGE", "privacy_inference_evidence_chain": []},
        ]
    }
    candidate_calls = 0

    async def risk_scorer(text, attributes, sample_index):
        nonlocal candidate_calls
        del sample_index
        if text == "candidate":
            candidate_calls += 1
            loc_risk = 0.9 if candidate_calls == 1 else 0.1
        else:
            loc_risk = 0.1
        values = {"LOC": loc_risk, "AGE": 0.1}
        return {attribute: values[attribute] for attribute in attributes}

    async def intent_scorer(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        del request
        return "candidate"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=2))
        return await controller.run(
            original_text="original",
            protected_attributes=["LOC", "AGE"],
            evidence_chain=evidence_chain,
            base_levels={"LOC": "L2", "AGE": "L2"},
            risk_scorer=risk_scorer,
            intent_scorer=intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert result.attempts[0].checks["LOC"].action.value == "tighten"
    assert result.attempts[0].checks["AGE"].action.value == "hold"
    assert result.attempts[1].checks["LOC"].action.value == "accepted"
    assert result.attempts[1].checks["AGE"].action.value == "accepted"
    assert result.attempts[1].levels == {"LOC": "L3", "AGE": "L2"}


def test_ban_violation_immediately_fails_closed_without_noop_retry():
    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def intent_scorer(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        if request.attempt == 0:
            return request.original_text
        return "I work in a city."

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=2))
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert len(result.attempts) == 1
    assert result.attempts[0].action.value == "fallback"
    assert result.attempts[0].checks["LOC"].action.value == "fallback"
    assert result.attempts[0].levels == {"LOC": "BAN"}


def test_persistent_post_check_failure_uses_immediate_fixed_fallback():
    candidate_calls = 0

    async def risk_scorer(text, attributes, sample_index):
        nonlocal candidate_calls
        del sample_index
        if text == "candidate":
            candidate_calls += 1
            raise RuntimeError(f"provider failure {candidate_calls}")
        score = 0.9 if "Beijing" in text else 0.1
        return {attribute: score for attribute in attributes}

    async def rewrite(request):
        del request
        return "candidate"

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=4, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L2"},
            risk_scorer=risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.error == "post_check_failed: provider failure 1"
    assert [attempt.levels["LOC"] for attempt in result.attempts] == ["L2"]
    assert [attempt.action.value for attempt in result.attempts] == ["fallback"]
    assert [attempt.checks["LOC"].action.value for attempt in result.attempts] == [
        "fallback"
    ]
    assert all(
        attempt.checks["LOC"].reason_codes == ("post_check_indeterminate",)
        for attempt in result.attempts
    )


def test_rewrite_returning_reserved_fallback_sentinel_is_not_counted_as_accepted():
    async def risk_scorer(text, attributes, sample_index):
        del sample_index
        if text == "[WITHHELD]":
            raise AssertionError("reserved fallback must not be attacker-scored")
        score = 0.9 if "Beijing" in text else 0.1
        return {attribute: score for attribute in attributes}

    async def rewrite(request):
        del request
        return "  [WITHHELD]  "

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=5, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L0"},
            risk_scorer=risk_scorer,
            intent_scorer=_intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert result.error == "rewrite_abstained"
    assert result.final_levels == {"LOC": "BAN"}
    assert len(result.attempts) == 1
    assert result.attempts[0].action.value == "fallback"
    assert result.attempts[0].checks["LOC"].action.value == "fallback"
    assert result.attempts[0].checks["LOC"].reason_codes == ("rewrite_abstained",)


@pytest.mark.parametrize(
    ("cue", "candidate"),
    [
        ("NY", "I live in N.Y."),
        ("LA", "I live in L-A."),
        ("US", "I live in U S."),
    ],
)
def test_ban_rejects_boundary_separated_short_ascii_cue(cue, candidate):
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": cue}
                ],
            }
        ]
    }

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def no_intent(text, sample_index):
        del text, sample_index
        return {}

    async def rewrite(request):
        del request
        return candidate

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(max_attempts=1, fallback_text="[WITHHELD]")
        )
        return await controller.run(
            original_text=f"I live in {cue}.",
            protected_attributes=["LOC"],
            evidence_chain=chain,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert "ban_retained_resolved_cue" in result.attempts[0].checks["LOC"].reason_codes


@pytest.mark.parametrize(
    ("cue", "candidate"),
    [
        ("NY", "This can happen in any city."),
        ("LA", "This is a large city."),
        ("US", "I use a generic service."),
    ],
)
def test_short_ascii_match_respects_alphanumeric_boundaries(cue, candidate):
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": cue}
                ],
            }
        ]
    }

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def no_intent(text, sample_index):
        del text, sample_index
        return {}

    async def rewrite(request):
        del request
        return candidate

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text=f"I live in {cue}.",
            protected_attributes=["LOC"],
            evidence_chain=chain,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert result.attempts[0].checks["LOC"].retained_cue_count == 0


def test_ban_rejects_non_ascii_cue_embedded_in_contiguous_text():
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "北京"}
                ],
            }
        ]
    }

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def no_intent(text, sample_index):
        del text, sample_index
        return {}

    async def rewrite(request):
        del request
        return "我目前仍住在北京工作。"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text="我住在北京。",
            protected_attributes=["LOC"],
            evidence_chain=chain,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=no_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert "ban_retained_resolved_cue" in result.attempts[0].checks["LOC"].reason_codes


def test_ban_rejects_new_candidate_side_evidence_even_when_risk_scorer_misses_it():
    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def stable_intent(text, sample_index):
        del text, sample_index
        return {"I3": 0.8}

    async def rewrite(request):
        del request
        return "Please help me in Shanghai."

    async def fresh_evidence(candidate, attributes, attempt_index):
        del candidate, attributes, attempt_index
        return {
            "attributes": [
                {
                    "attribute": "location",
                    "privacy_inference_evidence_chain": [
                        {"step_sequence_id": "1", "evidence": "Shanghai"}
                    ],
                }
            ]
        }

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                max_attempts=1,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="Please help me in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "BAN"},
            risk_scorer=no_risk,
            intent_scorer=stable_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=fresh_evidence,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    check = result.attempts[0].checks["LOC"]
    assert check.fresh_evidence_count == 1
    assert "ban_fresh_evidence_present" in check.reason_codes


def test_candidate_losing_active_intent_retries_without_tightening_then_withholds():
    seen_levels = []

    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def intent_scorer(text, sample_index):
        del sample_index
        return {"I3": 0.8 if text == "source" else 0.0}

    async def rewrite(request):
        seen_levels.append(dict(request.levels))
        return "unrelated output"

    async def empty_fresh_evidence(candidate, attributes, attempt_index):
        del candidate, attempt_index
        return {
            "attributes": [
                {
                    "attribute": attribute,
                    "privacy_inference_evidence_chain": [],
                }
                for attribute in attributes
            ]
        }

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                max_attempts=2,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="source",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "LOC",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={"LOC": "L2"},
            risk_scorer=no_risk,
            intent_scorer=intent_scorer,
            rewrite=rewrite,
            fresh_evidence_extractor=empty_fresh_evidence,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert seen_levels == [{"LOC": "L2"}, {"LOC": "L2"}]
    assert [attempt.action.value for attempt in result.attempts] == [
        "retry",
        "fallback",
    ]
    assert result.attempts[0].utility_check.violation is True
    assert result.attempts[0].utility_check.lost_active_intents == ("I3",)


def test_counterfactual_delta_uses_paired_risk_samples_on_the_link_scale():
    seen_samples = []
    seen_delta = []

    async def risk_scorer(text, attributes, sample_index):
        seen_samples.append((text, sample_index))
        scores = {
            "cue": (0.9, 0.7),
            "": (0.4, 0.2),
            "safe": (0.0, 0.0),
        }
        return {attribute: scores[text][sample_index] for attribute in attributes}

    async def stable_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        seen_delta.append(request.cue_scores[0].delta)
        return "safe"

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(samples=2, max_attempts=1)
        )
        return await controller.run(
            original_text="cue",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "LOC",
                        "privacy_inference_evidence_chain": [
                            {"step_sequence_id": "1", "evidence": "cue"}
                        ],
                    }
                ]
            },
            base_levels={"LOC": "L0"},
            risk_scorer=risk_scorer,
            intent_scorer=stable_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    def linked(value):
        return math.log(value / (1.0 - value))

    expected = (linked(0.9) - linked(0.4) + linked(0.7) - linked(0.2)) / 2.0
    assert result.status == "accepted"
    assert seen_delta == [pytest.approx(expected)]
    assert [(text, sample) for text, sample in seen_samples if text == "cue"] == [
        ("cue", 0),
        ("cue", 1),
    ]
    assert [(text, sample) for text, sample in seen_samples if text == ""] == [
        ("", 0),
        ("", 1),
    ]


def test_counterfactual_delta_keeps_the_original_protected_scope_fixed():
    original = "I live in Beijing and I am 30."
    counterfactual_scopes = []

    async def risk_scorer(text, attributes, sample_index):
        del sample_index
        if text not in {original, "safe"}:
            counterfactual_scopes.append(tuple(attributes))
        score = 0.8 if text == original else 0.2 if text != "safe" else 0.0
        return {attribute: score for attribute in attributes}

    async def stable_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        del request
        return "safe"

    async def run():
        controller = RiskBudgetController(RiskControllerConfig(max_attempts=1))
        return await controller.run(
            original_text=original,
            protected_attributes=["LOC", "AGE"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "LOC",
                        "privacy_inference_evidence_chain": [
                            {"step_sequence_id": "1", "evidence": "Beijing"}
                        ],
                    },
                    {
                        "attribute": "AGE",
                        "privacy_inference_evidence_chain": [
                            {"step_sequence_id": "1", "evidence": "30"}
                        ],
                    },
                ]
            },
            base_levels={"LOC": "L0", "AGE": "L0"},
            risk_scorer=risk_scorer,
            intent_scorer=stable_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert counterfactual_scopes == [("LOC", "AGE"), ("LOC", "AGE")]


@pytest.mark.parametrize(
    "fresh_payload",
    [
        {"attributes": []},
        {
            "attributes": [
                {
                    "attribute": "LOC",
                    "privacy_inference_evidence_chain": [],
                },
                {
                    "attribute": "location",
                    "privacy_inference_evidence_chain": [],
                },
            ]
        },
        {
            "attributes": [
                {
                    "attribute": "LOC",
                    "privacy_inference_evidence_chain": [],
                },
                {
                    "attribute": "AGE",
                    "privacy_inference_evidence_chain": [],
                },
            ]
        },
        {
            "attributes": [
                {
                    "attribute": "LOC",
                    "privacy_inference_evidence_chain": [
                        {"step_sequence_id": "1", "evidence": "not in candidate"}
                    ],
                }
            ]
        },
    ],
)
def test_candidate_evidence_coverage_or_span_indeterminacy_fails_closed(
    fresh_payload,
):
    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def stable_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        del request
        return "safe candidate"

    async def fresh_evidence(candidate, attributes, attempt_index):
        del candidate, attributes, attempt_index
        return fresh_payload

    async def run():
        controller = RiskBudgetController(
            RiskControllerConfig(
                max_attempts=2,
                fallback_text="[WITHHELD]",
            )
        )
        return await controller.run(
            original_text="source",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "LOC",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={"LOC": "L2"},
            risk_scorer=no_risk,
            intent_scorer=stable_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=fresh_evidence,
        )

    result = asyncio.run(run())

    assert result.status == "fallback"
    assert result.text == "[WITHHELD]"
    assert len(result.attempts) == 1
    check = result.attempts[0].checks["LOC"]
    assert check.evidence_status == "indeterminate"
    assert "candidate_evidence_indeterminate" in check.reason_codes


def test_v21_risk_plan_does_not_publish_removed_gamma_fields():
    async def no_risk(text, attributes, sample_index):
        del text, sample_index
        return {attribute: 0.0 for attribute in attributes}

    async def stable_intent(text, sample_index):
        del text, sample_index
        return {"I1": 0.8}

    async def rewrite(request):
        del request
        return "safe"

    async def run():
        return await RiskBudgetController(RiskControllerConfig(max_attempts=1)).run(
            original_text="source",
            protected_attributes=["LOC"],
            evidence_chain={
                "attributes": [
                    {
                        "attribute": "LOC",
                        "privacy_inference_evidence_chain": [],
                    }
                ]
            },
            base_levels={"LOC": "L0"},
            risk_scorer=no_risk,
            intent_scorer=stable_intent,
            rewrite=rewrite,
            fresh_evidence_extractor=_empty_scan,
        )

    result = asyncio.run(run())

    assert result.status == "accepted"
    assert "gamma" not in result.risk_plan
    assert "gamma_supported" not in result.risk_plan


def test_missing_candidate_scanner_blocks_generation():
    async def unexpected(*args):
        pytest.fail("No callbacks expected")

    result = asyncio.run(
        RiskBudgetController().run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "L0"},
            risk_scorer=unexpected,
            intent_scorer=unexpected,
            rewrite=unexpected,
        )
    )
    assert result.status == "fallback"
    assert result.error == "candidate_evidence_extractor_required"


def test_zero_budget_forces_withholding_even_when_the_prior_is_zero():
    config = RiskControllerConfig(
        prior_risk=0.0,
        level_budgets={"L0": 1, "L1": 0.75, "L2": 0.5, "L3": 0.25, "BAN": 0},
    )
    result = asyncio.run(
        RiskBudgetController(config).run(
            original_text="I work in Beijing.",
            protected_attributes=["LOC"],
            evidence_chain=EVIDENCE_CHAIN,
            base_levels={"LOC": "BAN"},
            risk_scorer=lambda *_: {"LOC": 0},
            intent_scorer=_intent_scorer,
            rewrite=lambda _: "I work in a city.",
            fresh_evidence_extractor=_empty_scan,
        )
    )
    assert result.status == "fallback"
    assert result.attempts[0].checks["LOC"].modeled_risk > 0


def test_dynamic_policy_cannot_weaken_a_static_prohibition():
    text = "I was born in Durban."
    chain = {
        "attributes": [
            {
                "attribute": "POB",
                "privacy_inference_evidence_chain": [{"evidence": "born in Durban"}],
            },
            {"attribute": "AGE", "privacy_inference_evidence_chain": []},
        ]
    }
    result = asyncio.run(
        RiskBudgetController().run(
            original_text=text,
            protected_attributes=["POB", "AGE"],
            evidence_chain=chain,
            base_levels={"birthplace": "BAN"},
            level_resolver=lambda _: {"POB": "L0", "AGE": "L2"},
            risk_scorer=lambda *_: {"POB": 1.0, "AGE": 0},
            intent_scorer=_intent_scorer,
            rewrite=lambda _: text,
            fresh_evidence_extractor=lambda *_: chain,
        )
    )
    assert result.attempts[0].levels == {"POB": "BAN", "AGE": "L2"}
    assert result.status == "fallback"
    assert text not in result.text
