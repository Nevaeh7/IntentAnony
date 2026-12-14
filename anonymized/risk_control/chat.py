"""OpenAI-compatible Chat Completions adapter for the reference prompts."""

from __future__ import annotations

import json

import jsonschema
from jinja2 import StrictUndefined

from prompt_kits.prompt_manager_final import PromptManager

from .pipeline import KIT


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON key in model response")
        obj[key] = value
    return obj


class ChatModel:
    def __init__(self, client, model: str):
        self.client = client
        self.model = model
        self.prompts = PromptManager(prompts_dir=KIT / "prompts", auto_reload=False)
        self.prompts.jinja_env.undefined = StrictUndefined
        self.prompts.load_from_file(
            KIT.parent / "prompts" / "adversary_attack_infer_intent_v3.yaml"
        )

    async def __call__(self, category, **fields):
        values = {
            key: value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, allow_nan=False)
            for key, value in fields.items()
        }
        messages = self.prompts.get_messages(category, "en", **values)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
            raise ValueError("Incomplete model response")
        data = json.loads(choice.message.content, object_pairs_hook=_unique_object)
        schema = self.prompts.get_config(category, "en").output_schema
        if schema:
            jsonschema.validate(data, schema)
        return data
