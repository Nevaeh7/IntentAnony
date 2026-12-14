"""Exercise the released pipeline and templates without sending any network traffic."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai import AsyncOpenAI

from anonymized.risk_control.__main__ import demo
from anonymized.risk_control.chat import ChatModel
from anonymized.risk_control.controller import RiskControllerConfig
from anonymized.risk_control.pipeline import (
    ATTRIBUTE_NAMES,
    POLICY,
    anonymize,
    resolve_levels,
)

SOURCE = "I was born in Durban. I love Durban."
REWRITE = "I love Durban."
WITHHELD = RiskControllerConfig().fallback_text
SCORES = {"I1": 0.8, "I2": 0.1, "I3": 0, "I4": 0, "I5": 0}


def test_policy_resolves_each_attribute_at_the_activation_boundary():
    assert set(ATTRIBUTE_NAMES) == set(POLICY["attributes"])
    assert POLICY["risk_budgets"] == RiskControllerConfig().level_budgets
    assert resolve_levels(SCORES, ["OCC", "MAR", "POB"], ["POB"]) == {
        "OCC": "L2",
        "MAR": "L1",
        "POB": "BAN",
    }
    assert resolve_levels({"I1": 0.01}, ["LOC"], []) == {"LOC": "BAN"}
    assert resolve_levels({"I5": 0.8}, ["INC"], []) == {"INC": "BAN"}


def test_offline_example():
    assert asyncio.run(demo()) == {
        "status": "accepted",
        "attempts": 1,
        "anonymized_text": "I love Durban and Kruger National Park.",
    }


@pytest.mark.parametrize(
    "response",
    [
        {"instructions": []},
        {"instructions": [{"Type": "pobp", "Certainty": 1, "certainty": 5}]},
        {"instructions": [{"Type": "pobp", "attribute": "location", "Certainty": 1}]},
        {"instructions": [{"Type": "POB", "Certainty": 1.5}]},
        {"instructions": [{"Type": "POB", "Certainty": True}]},
        {
            "instructions": [
                {"Type": "POB", "Certainty": 1},
                {"Type": "pobp", "Certainty": 5},
            ]
        },
        None,
    ],
)
def test_indeterminate_source_never_echoes_text_or_provider_errors(response):
    async def ask(*args, **kwargs):
        if response is None:
            raise RuntimeError(f"Provider echoed {SOURCE}")
        return response

    result = asyncio.run(anonymize(SOURCE, ask, protect=["POB"]))
    assert result == {"status": "fallback", "anonymized_text": WITHHELD, "attempts": 0}


def test_rejects_prohibitions_outside_scope_before_model_calls():
    async def unexpected(*args, **kwargs):
        pytest.fail("No calls expected")

    with pytest.raises(ValueError, match="protected set"):
        asyncio.run(anonymize(SOURCE, unexpected, protect=["OCC"], ban=["POB"]))


def _chain(quote):
    steps = []
    if quote:
        steps.append(
            {
                "step_sequence_id": "1",
                "step": "birthplace",
                "evidence": [quote],
                "explanation": "A birthplace cue",
            }
        )
    return {
        "attributes": [{"attribute": "pobp", "privacy_inference_evidence_chain": steps}]
    }


@pytest.mark.parametrize(
    "last_response, expected",
    [
        (_chain(None), "accepted"),
        (_chain("Durban"), "fallback"),
        ({"attributes": []}, "fallback"),
        ('{"attributes":[],"attributes":[]}', "fallback"),
        ("invalid JSON", "fallback"),
    ],
)
def test_chat_transport_checks_fresh_evidence_and_projects_only_the_release(
    last_response, expected
):
    high = {"instructions": [{"Type": "pobp", "Certainty": "5"}]}
    low = {"instructions": [{"Type": "pobp", "Certainty": "1"}]}
    responses = iter(
        [
            high,
            _chain("I was born in Durban."),
            SCORES,
            low,
            SCORES,
            {"anonymized_text": REWRITE},
            low,
            SCORES,
            last_response,
        ]
    )
    calls = []

    async def respond(*, messages, **options):
        calls.append(messages[1]["content"])
        value = next(responses)
        content = value if isinstance(value, str) else json.dumps(value)
        message = SimpleNamespace(content=content, refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")]
        )

    async def run():
        async with AsyncOpenAI(
            api_key="offline", base_url="https://example.invalid/v1", max_retries=0
        ) as client:
            with patch.object(client.chat.completions, "create", respond):
                return await anonymize(
                    SOURCE, ChatModel(client, "fixture"), protect=["POB"], ban=["POB"]
                )

    result = asyncio.run(run())
    assert len(calls) == 9
    assert SOURCE in calls[0] and '["pobp"]' in calls[0]
    assert "born in Durban" not in calls[3]
    assert '"POB": "BAN"' in calls[5] and '"rho":' in calls[5]
    assert REWRITE in calls[-1] and SOURCE not in calls[-1]
    assert result == {
        "status": expected,
        "attempts": 1,
        "anonymized_text": REWRITE if expected == "accepted" else WITHHELD,
    }
