from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import os


@dataclass(frozen=True)
class AnthropicConfig:
    api_key: str
    model: str
    max_tokens: int


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    image_model: str


def load_env(project_root: Path) -> None:
    # Load .env if present; environment variables still override.
    load_dotenv(project_root / ".env", override=False)


def load_anthropic_config() -> AnthropicConfig:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing ANTHROPIC_API_KEY. Create a .env from .env.example or export it."
        )

    model = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-7").strip()
    max_tokens_raw = os.getenv("ANTHROPIC_MAX_TOKENS", "2500").strip()
    try:
        max_tokens = int(max_tokens_raw)
    except ValueError as e:
        raise RuntimeError("ANTHROPIC_MAX_TOKENS must be an integer") from e

    return AnthropicConfig(api_key=api_key, model=model, max_tokens=max_tokens)


def load_openai_config() -> OpenAIConfig:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Create a .env from .env.example or export it."
        )

    image_model = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2").strip()
    if not image_model:
        image_model = "gpt-image-2"

    return OpenAIConfig(api_key=api_key, image_model=image_model)

