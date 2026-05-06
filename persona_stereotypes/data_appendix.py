from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


ID_CANDIDATES = (
    "transcript_id",
    "id",
    "ID",
    "uuid",
    "UUID",
    "response_id",
    "respondent_id",
    "participant_id",
    "interview_id",
)


@dataclass(frozen=True)
class AppendixSource:
    source_file: str
    rows: List[Dict[str, Any]]
    id_column: Optional[str]


def _infer_id_column(columns: Iterable[str]) -> Optional[str]:
    cols = list(columns)
    colset = {c.strip(): c for c in cols}
    for cand in ID_CANDIDATES:
        if cand in colset:
            return colset[cand]
    # second pass, case-insensitive
    lower = {c.lower(): c for c in cols}
    for cand in ID_CANDIDATES:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _stable_row_id(idx: int) -> str:
    return f"row_{idx:06d}"


def _normalize_cell(v: Any, max_len: int = 500) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    if isinstance(v, (dict, list)):
        return v
    s = str(v)
    s = " ".join(s.split())
    if len(s) > max_len:
        return s[: max_len - 1] + "…"
    return s


def read_csv_as_appendix(path: Path, *, id_column: Optional[str] = None) -> AppendixSource:
    df = pd.read_csv(path)
    if id_column is not None:
        # prefer explicit column if present (case-insensitive)
        lower = {str(c).lower(): str(c) for c in df.columns}
        id_col = lower.get(str(id_column).lower())
    else:
        id_col = None
    if id_col is None:
        id_col = _infer_id_column(df.columns)

    rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        row_dict: Dict[str, Any] = {}
        row_id = None
        if id_col is not None:
            raw = row.get(id_col)
            if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
                row_id = str(raw).strip()
        if not row_id:
            row_id = _stable_row_id(int(idx))

        row_dict["row_id"] = row_id

        # include all original columns (normalized)
        for col in df.columns:
            row_dict[str(col)] = _normalize_cell(row.get(col))

        rows.append(row_dict)

    return AppendixSource(source_file=path.name, rows=rows, id_column=id_col)


def build_data_appendix(
    csv_paths: List[Path], *, id_column: Optional[str] = None
) -> Dict[str, Any]:
    sources = [read_csv_as_appendix(p, id_column=id_column) for p in csv_paths]
    return {
        "sources": [
            {
                "source_file": s.source_file,
                "id_column": s.id_column,
                "rows": s.rows,
            }
            for s in sources
        ]
    }


def rough_token_estimate(text: str) -> int:
    # Very rough: ~4 chars per token for English-ish text.
    return max(1, len(text) // 4)

