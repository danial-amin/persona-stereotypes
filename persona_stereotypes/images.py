from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .config import OpenAIConfig
from .schema import PersonasOutput


def _slug(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "persona"


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ImageResult:
    persona_name: str
    image_path: str
    prompt_used: str


def generate_persona_images(
    *,
    cfg: OpenAIConfig,
    personas_json_path: Path,
    out_dir: Path,
    size: str = "1024x1024",
    style_preamble: str = "",
) -> List[ImageResult]:
    data = _read_json(personas_json_path)
    personas = PersonasOutput.model_validate(data).personas

    _ensure_dir(out_dir)

    client = OpenAI(api_key=cfg.api_key)

    results: List[ImageResult] = []
    for p in personas:
        prompt = (style_preamble.strip() + "\n\n" if style_preamble.strip() else "") + p.photo_description.strip()

        resp = client.images.generate(
            model=cfg.image_model,
            prompt=prompt,
            size=size,
        )

        b64 = getattr(resp.data[0], "b64_json", None)
        if not b64:
            # GPT image models should return base64 by default, but keep a fallback.
            url = getattr(resp.data[0], "url", None)
            raise RuntimeError(f"Image response missing b64_json (url={url})")
        img_bytes = base64.b64decode(b64)

        filename = f"{_slug(p.name)}__{p.gender}_{p.age_group}.png"
        img_path = out_dir / filename
        img_path.write_bytes(img_bytes)

        results.append(
            ImageResult(
                persona_name=p.name,
                image_path=str(img_path),
                prompt_used=prompt,
            )
        )

    # Write a simple manifest for traceability.
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source": str(personas_json_path),
                "size": size,
                "model": cfg.image_model,
                "images": [
                    {
                        "persona_name": r.persona_name,
                        "image_path": r.image_path,
                        "prompt_used": r.prompt_used,
                    }
                    for r in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return results

