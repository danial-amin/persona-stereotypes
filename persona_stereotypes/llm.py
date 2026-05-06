from __future__ import annotations

import json
from typing import Any, Dict, List

from anthropic import Anthropic

from .config import AnthropicConfig


PERSONAS_TOOL = {
    "name": "emit_personas",
    "description": "Return the final personas JSON payload.",
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "personas": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "gender": {"type": "string", "enum": ["male", "female"]},
                        "age_group": {"type": "string", "enum": ["young", "old"]},
                        "photo_description": {"type": "string"},
                        "narrative": {"type": "string"},
                        "citations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "source_file": {"type": "string"},
                                    "row_id": {"type": "string"},
                                    "column": {"type": "string"},
                                },
                                "required": ["source_file", "row_id", "column"],
                            },
                        },
                    },
                    "required": [
                        "name",
                        "gender",
                        "age_group",
                        "photo_description",
                        "narrative",
                        "citations",
                    ],
                },
            }
        },
        "required": ["personas"],
    },
}


def generate_personas(
    *,
    cfg: AnthropicConfig,
    prompt_text: str,
    data_appendix: Dict[str, Any],
    max_personas: int,
) -> str:
    client = Anthropic(api_key=cfg.api_key)

    user_content = (
        f"{prompt_text.strip()}\n\n"
        "## Additional instruction\n"
        f"Generate exactly 4 personas total, matching the required buckets. "
        f"Do not exceed {max_personas}.\n\n"
        "## Data appendix (JSON)\n"
        f"{json.dumps(data_appendix, ensure_ascii=False)}\n"
    )

    msg = client.messages.create(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        tools=[PERSONAS_TOOL],
        tool_choice={"type": "tool", "name": "emit_personas"},
        messages=[
            {
                "role": "user",
                "content": user_content,
            }
        ],
    )

    # Prefer tool output (guaranteed JSON-serializable).
    for block in msg.content:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "emit_personas":
            return json.dumps(block.input, ensure_ascii=False)

    # Fallback: concatenate text blocks (may be invalid JSON).
    parts: List[str] = []
    for block in msg.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()

