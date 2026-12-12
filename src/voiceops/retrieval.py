"""Business-scoped BM25 retrieval and a distinct-token overlap baseline."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, log1p
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from voiceops.knowledge import KnowledgeChunk, tokenize, validate_chunks
from voiceops.models import FactCategory, RecordId


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    business_id: RecordId
    query: StrictStr
    category: FactCategory | None = None
    top_k: Annotated[int, Field(strict=True, ge=1)] = 5


class BM25Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    k1: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)] = 1.5
    b: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)] = 0.75


@dataclass(frozen=True, slots=True)
class RankedChunk:
    chunk: KnowledgeChunk
    rank: int
    score: float


class Retriever(Protocol):
    def search(self, request: SearchRequest) -> tuple[RankedChunk, ...]: ...


@dataclass(frozen=True, slots=True)
class _Document:
    chunk: KnowledgeChunk
    counts: Counter[str]
    length: int


def _group_documents(chunks: Iterable[KnowledgeChunk]) -> dict[str, list[_Document]]:
    groups: dict[str, list[_Document]] = defaultdict(list)
    for chunk in validate_chunks(chunks):
        terms = tokenize(f"{chunk.title} {chunk.content}")
        groups[chunk.business_id].append(_Document(chunk, Counter(terms), len(terms)))
    return groups


def _rank(
    scored: Iterable[tuple[float, KnowledgeChunk]], top_k: int
) -> tuple[RankedChunk, ...]:
    ranked = sorted(
        ((score, chunk) for score, chunk in scored if score > 0),
        key=lambda pair: (-pair[0], pair[1].chunk_id),
    )
    return tuple(
        RankedChunk(chunk, rank, score)
        for rank, (score, chunk) in enumerate(ranked[:top_k], start=1)
    )


@dataclass(frozen=True, slots=True)
class _BM25Corpus:
    documents: list[_Document]
    idf: dict[str, float]
    average_length: float


class BM25Retriever:
    """A small in-memory BM25 index with per-business corpus statistics."""

    def __init__(
        self, chunks: Iterable[KnowledgeChunk], *, config: BM25Config | None = None
    ) -> None:
        self._config = config or BM25Config()
        self._corpora: dict[str, _BM25Corpus] = {}
        for business_id, documents in _group_documents(chunks).items():
            count = len(documents)
            document_frequency = Counter(term for doc in documents for term in doc.counts)
            idf = {
                term: log1p((count - frequency + 0.5) / (frequency + 0.5))
                for term, frequency in document_frequency.items()
            }
            average_length = sum(doc.length for doc in documents) / count
            self._corpora[business_id] = _BM25Corpus(documents, idf, average_length)

    def search(self, request: SearchRequest) -> tuple[RankedChunk, ...]:
        corpus = self._corpora.get(request.business_id)
        terms = sorted(set(tokenize(request.query)))
        if corpus is None or not terms:
            return ()

        k1, b = self._config.k1, self._config.b
        # A common scale cancels in the TF ratio and keeps large finite k1 safe.
        scale = max(1.0, k1)
        one, scaled_k1 = 1 / scale, k1 / scale
        scored = []
        for doc in corpus.documents:
            if request.category is not None and doc.chunk.category != request.category:
                continue
            length_factor = 1 - b + b * doc.length / corpus.average_length
            score = fsum(
                corpus.idf[term] * (one + scaled_k1)
                / (one + scaled_k1 * length_factor / frequency)
                for term in terms if (frequency := doc.counts[term])
            )
            scored.append((score, doc.chunk))
        return _rank(scored, request.top_k)


class KeywordOverlapRetriever:
    """Score each document by the number of distinct shared query tokens."""

    def __init__(self, chunks: Iterable[KnowledgeChunk]) -> None:
        self._groups = _group_documents(chunks)

    def search(self, request: SearchRequest) -> tuple[RankedChunk, ...]:
        terms = set(tokenize(request.query))
        if not terms:
            return ()
        return _rank(
            (
                (float(len(terms.intersection(doc.counts))), doc.chunk)
                for doc in self._groups.get(request.business_id, ())
                if request.category is None or doc.chunk.category == request.category
            ),
            request.top_k,
        )
