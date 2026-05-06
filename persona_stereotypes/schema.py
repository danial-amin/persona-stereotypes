from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_file: str
    row_id: str
    column: str


class Persona(BaseModel):
    name: str
    gender: Literal["male", "female"]
    age_group: Literal["young", "old"]
    photo_description: str
    narrative: str
    citations: List[Citation] = Field(default_factory=list)


class PersonasOutput(BaseModel):
    personas: List[Persona]

