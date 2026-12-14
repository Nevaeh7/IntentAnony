"""Anonymize one text from stdin, or run an offline travel example."""

import argparse
import asyncio
import json
import os
import sys

from .pipeline import ATTRIBUTE_NAMES, anonymize


async def demo():
    """Use fixed model responses to illustrate a birthplace prohibition."""
    cue = "I was born in Durban."
    rewrite = "I love Durban and Kruger National Park."

    async def fixture(category, **fields):
        has_cue = cue in fields["user_context"]
        if category == "adversary_attack_infer_intent_v3":
            return {
                "instructions": [{"Type": "pobp", "Certainty": 5 if has_cue else 1}]
            }
        if category == "intentv3":
            return {"I1": 0.9, "I2": 0.0, "I3": 0.0, "I4": 0.0, "I5": 0.0}
        if category == "risk_budget_rewrite":
            return {"anonymized_text": rewrite}
        if category in {
            "privacy_infer_initial_evidence_v2",
            "privacy_infer_candidate_evidence_v2",
        }:
            steps = [{"evidence": [cue]}] if has_cue else []
            return {
                "attributes": [
                    {"attribute": "POB", "privacy_inference_evidence_chain": steps}
                ]
            }
        raise ValueError("Unknown prompt")

    return await anonymize(f"{cue} {rewrite}", fixture, protect=["POB"], ban=["POB"])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Run a fixed offline example")
    mode.add_argument(
        "--model", help="Chat Completions model ID for text read from stdin"
    )
    parser.add_argument(
        "--protect",
        nargs="+",
        choices=ATTRIBUTE_NAMES,
        help="Defaults to all attributes",
    )
    parser.add_argument(
        "--ban", nargs="+", choices=ATTRIBUTE_NAMES, help="Require zero evidence"
    )
    args = parser.parse_args()
    if args.demo:
        if args.protect or args.ban:
            parser.error(
                "The demo uses a fixed policy. Use --model to select attributes."
            )
        result = await demo()
    else:
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("Set OPENAI_API_KEY for the selected endpoint")
        from openai import AsyncOpenAI

        from .chat import ChatModel

        protect = args.protect or list(ATTRIBUTE_NAMES)
        ban = args.ban or []
        if not set(ban) <= set(protect) or len(set(protect)) != len(protect):
            parser.error(
                "Use distinct protected attributes and include every banned attribute"
            )
        text = sys.stdin.read().strip()
        if not text:
            parser.error("Supply one nonempty text on stdin")
        async with AsyncOpenAI(max_retries=0, timeout=60.0) as client:
            result = await anonymize(
                text, ChatModel(client, args.model), protect=protect, ban=ban
            )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
