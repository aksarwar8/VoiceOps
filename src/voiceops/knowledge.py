"""Structural knowledge preprocessing and shared lexical tokenization."""

import re
import unicodedata
from collections.abc import Iterable
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints, model_validator

from voiceops.models import FactCategory, KnowledgeFact, RecordId, Text

_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_TOKEN = re.compile(rf"(?<![\w.])-{_NUMBER}|{_NUMBER}|[^\W\d_]+(?:'[^\W\d_]+)*")
_NEGATIVE_STEMS = {"can't": "can", "won't": "will", "shan't": "shall", "ain't": "be"}
ChunkId = Annotated[
    str, StringConstraints(max_length=80, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*:[0-9]+$")
]


def tokenize(text: str) -> tuple[str, ...]:
    """Normalize lexical tokens while retaining decimal numbers and negation."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("−", "-")
    tokens = []
    for token in _TOKEN.findall(normalized):
        if token.endswith("n't") and len(token) > 3:
            tokens.extend((_NEGATIVE_STEMS.get(token, token[:-3]), "not"))
        elif token.startswith("."):
            tokens.append(f"0{token}")
        elif token.startswith("-."):
            tokens.append(f"-0{token[1:]}")
        else:
            tokens.append(token)
    return tuple(tokens)


class KnowledgeChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    chunk_id: ChunkId
    fact_id: RecordId
    business_id: RecordId
    category: FactCategory
    title: Text
    content: Text
    is_synthetic: StrictBool

    @model_validator(mode="after")
    def require_indexable_source(self) -> Self:
        if self.chunk_id.rpartition(":")[0] != self.fact_id:
            raise ValueError("chunk_id must use its fact_id as its prefix")
        if not tokenize(self.title) or not tokenize(self.content):
            raise ValueError("title and content must contain searchable tokens")
        return self


def validate_chunks(chunks: Iterable[KnowledgeChunk]) -> tuple[KnowledgeChunk, ...]:
    """Check chunk records and IDs and return a canonical corpus order."""
    checked = []
    seen: set[str] = set()
    for candidate in chunks:
        if not isinstance(candidate, KnowledgeChunk):
            raise TypeError("retrieval requires KnowledgeChunk records")
        chunk = KnowledgeChunk.model_validate(candidate)
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk ID {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
        checked.append(chunk)
    return tuple(sorted(checked, key=lambda chunk: (chunk.business_id, chunk.chunk_id)))


def build_chunks(facts: Iterable[KnowledgeFact]) -> tuple[KnowledgeChunk, ...]:
    """Create one stable, source-addressable chunk per knowledge fact."""
    chunks = []
    for fact in facts:
        if not isinstance(fact, KnowledgeFact):
            raise TypeError("knowledge preprocessing requires KnowledgeFact records")
        chunks.append(
            KnowledgeChunk(
                chunk_id=f"{fact.id}:0",
                fact_id=fact.id,
                business_id=fact.business_id,
                category=fact.category,
                title=fact.title,
                content=fact.content,
                is_synthetic=fact.is_synthetic,
            )
        )
    return validate_chunks(chunks)
