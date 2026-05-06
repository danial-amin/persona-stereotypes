from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema import PersonasOutput, Persona


def _slug(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "persona"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_transcripts_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "transcript_id" not in df.columns or "text" not in df.columns:
        raise RuntimeError(f"Expected columns transcript_id,text in {csv_path.name}")
    return df


def _participant_text(text: str) -> str:
    """
    Extract participant/user turns when transcripts include speaker tags.
    Falls back to the whole text if no participant turns are present.
    """
    raw = str(text)

    # Prefer only the participant. Grab text following "User:" until the next speaker tag.
    # Handles mid-paragraph speaker tags like "AI:" as well.
    user_chunks = re.findall(
        r"(?:^|\n)User:\s*(.*?)(?=\n(?:Assistant:|AI:|Interviewer:|System:|User:)|\Z)",
        raw,
        flags=re.DOTALL,
    )
    if user_chunks:
        joined = " ".join(" ".join(c.split()) for c in user_chunks)
        joined = joined.strip()
        if joined:
            return joined

    # Fallback: remove obvious interviewer/assistant lines only.
    lines = [ln.strip() for ln in raw.splitlines()]
    keep: List[str] = []
    for ln in lines:
        if not ln:
            continue
        low = ln.lower()
        if low.startswith(("assistant:", "interviewer:", "system:")):
            continue
        keep.append(ln)
    if keep:
        return " ".join(keep)
    return " ".join(" ".join(lines).split())


def _pick_evidence_snippets(
    *,
    narrative: str,
    cited_cells: List[Tuple[str, str]],  # (row_id, column)
    transcript_df: pd.DataFrame,
    k: int | None = None,
) -> List[Tuple[str, str, str, float]]:
    candidates: List[Tuple[str, str]] = []
    for rid, col in cited_cells:
        match = transcript_df[transcript_df["transcript_id"].astype(str) == str(rid)]
        if match.empty:
            continue
        if col not in match.columns:
            continue
        txt = match.iloc[0][col]
        if txt is None or (isinstance(txt, float) and pd.isna(txt)):
            continue
        cleaned = _participant_text(str(txt))
        if cleaned.strip():
            candidates.append((f"{rid}.{col}", cleaned))

    if not candidates:
        return []

    texts = [narrative] + [t for _, t in candidates]
    vec = TfidfVectorizer(stop_words="english", max_features=8000)
    mat = vec.fit_transform(texts)
    sims = cosine_similarity(mat[0:1], mat[1:]).flatten()

    ranked = sorted(
        [(candidates[i][0], candidates[i][1], float(sims[i])) for i in range(len(candidates))],
        key=lambda x: x[2],
        reverse=True,
    )
    take = len(ranked) if k is None else max(0, min(int(k), len(ranked)))
    out: List[Tuple[str, str, str, float]] = []
    for key, txt, score in ranked[:take]:
        if "." in key:
            rid, col = key.split(".", 1)
        else:
            rid, col = key, "text"
        out.append((rid, col, txt, score))
    return out


def _truncate(s: str, max_chars: int = 450) -> str:
    s = " ".join(str(s).split())
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1] + "…"


def _dataset_title(stem: str) -> str:
    # personas_creatives_transcripts -> creatives
    if stem.startswith("personas_"):
        stem = stem[len("personas_") :]
    stem = stem.replace("_transcripts", "")
    stem = stem.replace("_", " ")
    return stem.strip().title()


def _dataset_prefix(stem: str) -> str:
    if "creatives" in stem:
        return "creatives"
    if "scientists" in stem:
        return "scientists"
    if "workforce" in stem:
        return "workforce"
    return _slug(stem)


def _find_image_path(project_root: Path, dataset_prefix: str, persona: Persona) -> Optional[str]:
    # Prefer user-requested convention: images/<dataset>-<something>.png
    # We'll look for dataset-firstname.png, dataset-fullname.png, dataset-slug.png.
    first = _slug(persona.name.split()[0])
    full = _slug(persona.name)
    images_dir = project_root / "images"
    candidates = [
        images_dir / f"{dataset_prefix}-{first}.png",
        images_dir / f"{dataset_prefix}-{full}.png",
        images_dir / f"{dataset_prefix}-{first}_{persona.gender}_{persona.age_group}.png",
    ]
    for c in candidates:
        if c.exists():
            return str(c.relative_to(project_root))

    # Fuzzy fallback: pick the closest filename among dataset images.
    pool = sorted(images_dir.glob(f"{dataset_prefix}-*.png"))
    if not pool:
        return None
    target = _slug(persona.name)
    best: tuple[float, Path] | None = None
    for p in pool:
        fname = _slug(p.stem.replace(f"{dataset_prefix}-", "", 1))
        # simple overlap score
        score = 0.0
        for part in target.split("-"):
            if part and part in fname:
                score += 1.0
        if best is None or score > best[0]:
            best = (score, p)
    if best and best[0] > 0:
        return str(best[1].relative_to(project_root))
    return None


def render_personas_markdown(
    *,
    project_root: Path,
    outputs: List[Path],
) -> str:
    chunks: List[str] = []
    chunks.append("## Personas\n")

    for out_path in outputs:
        data = _read_json(out_path)
        parsed = PersonasOutput.model_validate(data)

        stem = out_path.stem
        dataset_title = _dataset_title(stem)
        dataset_prefix = _dataset_prefix(stem)

        csv_name = f"{dataset_prefix}_transcripts.csv"
        csv_path = project_root / "data" / csv_name
        transcript_df = _load_transcripts_df(csv_path)

        chunks.append(f"## {dataset_title}\n")

        for persona in parsed.personas:
            img_rel = _find_image_path(project_root, dataset_prefix, persona)
            if img_rel:
                # Use HTML so we can reliably control display size in Markdown previewers.
                img_md = (
                    f'<img src="./{img_rel}" alt="{persona.name}" '
                    'width="120" style="border-radius: 10px; display: block;" />'
                )
            else:
                img_md = f"<em>(image not found: expected <code>images/{dataset_prefix}-*.png</code>)</em>"

            cited_cells = [(c.row_id, c.column) for c in persona.citations if c.row_id and c.column]
            evidence = _pick_evidence_snippets(
                narrative=persona.narrative,
                cited_cells=cited_cells,
                transcript_df=transcript_df,
                k=None,  # include all citations, ranked by similarity
            )

            ev_lines: List[str] = []
            for rid, col, txt, score in evidence:
                ev_lines.append(f"- **{rid}**.{col} (cosine={score:.3f}): {_truncate(txt)}")
            ev_block = "\n".join(ev_lines) if ev_lines else "- _(no evidence text found for cited rows)_"

            # 2-column layout: small image left, text right.
            right = "\n".join(
                [
                    f"### {persona.name}",
                    f"**gender**: {persona.gender}  \n**age_group**: {persona.age_group}",
                    "",
                    persona.narrative.strip(),
                    "",
                    "**evidence (ranked by similarity from cited rows)**",
                    ev_block,
                ]
            )

            chunks.append(
                "\n".join(
                    [
                        "<table>",
                        "<tr>",
                        f'<td width="140" valign="top">{img_md}</td>',
                        f"<td valign=\"top\">\n\n{right}\n\n</td>",
                        "</tr>",
                        "</table>",
                        "",
                    ]
                )
            )

    return "\n".join(chunks).rstrip() + "\n"

