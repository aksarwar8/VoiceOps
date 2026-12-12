"""Evaluate lexical retrieval on implementation-authored synthetic questions."""

import argparse
import json
import platform
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from importlib.resources import as_file, files
from math import ceil, log2
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

from voiceops.dataset import load_dataset, load_json
from voiceops.knowledge import KnowledgeChunk, build_chunks, tokenize, validate_chunks
from voiceops.models import RecordId, Text
from voiceops.retrieval import BM25Config, BM25Retriever, KeywordOverlapRetriever, Retriever, SearchRequest

CUTOFFS = (1, 3, 5)


class Split(StrEnum):
    DEVELOPMENT = "development"
    PROVISIONAL_REVIEW = "provisional_review"


class QuestionKind(StrEnum):
    DIRECT = "direct"
    PARAPHRASE = "paraphrase"
    MULTI_FACT = "multi_fact"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: RecordId
    split: Split
    kind: QuestionKind
    question: Text
    answerable: StrictBool
    relevant_fact_ids: tuple[RecordId, ...]

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.answerable != bool(self.relevant_fact_ids):
            raise ValueError("answerable questions require labels and unanswerable questions require none")
        if self.answerable == (self.kind == QuestionKind.UNANSWERABLE):
            raise ValueError("question kind and answerability disagree")
        if self.kind == QuestionKind.MULTI_FACT and len(self.relevant_fact_ids) < 2:
            raise ValueError("multi-fact questions require at least two labels")
        if len(set(self.relevant_fact_ids)) != len(self.relevant_fact_ids):
            raise ValueError("relevant fact IDs must be unique per question")
        if not tokenize(self.question):
            raise ValueError("question must contain searchable tokens")
        return self


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: RecordId
    provenance: Literal["synthetic_implementation_authored"]
    description: Text
    business_id: RecordId
    cases: tuple[BenchmarkCase, ...]

    @model_validator(mode="after")
    def check_splits(self) -> Self:
        ids = {case.id for case in self.cases}
        questions = {tokenize(case.question) for case in self.cases}
        if len(ids) != len(self.cases):
            raise ValueError("duplicate evaluation question ID")
        if len(questions) != len(self.cases):
            raise ValueError("duplicate normalized question across the benchmark")
        for split in Split:
            if {case.answerable for case in self.cases if case.split == split} != {True, False}:
                raise ValueError(f"{split} must include answerable and unanswerable questions")
        return self

    def validate_labels(self, chunks: Sequence[KnowledgeChunk]) -> None:
        facts = {chunk.fact_id for chunk in chunks if chunk.business_id == self.business_id}
        for case in self.cases:
            unknown = set(case.relevant_fact_ids) - facts
            if unknown:
                raise ValueError(f"{case.id} labels unknown or out-of-business facts: {sorted(unknown)}")


def load_benchmark(path: str | Path) -> Benchmark:
    return Benchmark.model_validate(load_json(path))


@dataclass(frozen=True, slots=True)
class Metrics:
    recall: float
    precision: float
    hit_rate: float
    mrr: float
    ndcg: float


def metrics_at_k(
    ranked_fact_ids: Sequence[str], relevant_fact_ids: Collection[str], k: int
) -> Metrics:
    """Score binary fact relevance, ignoring repeated credit for the same fact."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    remaining = set(relevant_fact_ids)
    if not remaining:
        raise ValueError("ranking metrics require an answerable question")
    gold_count = len(remaining)
    hits = []
    for rank, fact_id in enumerate(ranked_fact_ids[:k], start=1):
        if fact_id in remaining:
            hits.append(rank)
            remaining.remove(fact_id)

    dcg = sum(1 / log2(rank + 1) for rank in hits)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, gold_count) + 1))
    return Metrics(
        recall=len(hits) / gold_count,
        precision=len(hits) / k,
        hit_rate=float(bool(hits)),
        mrr=1 / hits[0] if hits else 0.0,
        ndcg=dcg / ideal,
    )


class Outcome(StrEnum):
    COMPLETE_RECALL = "complete_recall"
    PARTIAL_RECALL = "partial_recall"
    NO_RESULTS = "no_results"
    NO_RELEVANT_IN_TOP_K = "no_relevant_in_top_k"
    NONEMPTY_ON_UNANSWERABLE = "nonempty_on_unanswerable"
    EMPTY_ON_UNANSWERABLE = "empty_on_unanswerable"


def _outcome(metrics: Metrics | None, nonempty: bool) -> Outcome:
    if metrics is None:
        return Outcome.NONEMPTY_ON_UNANSWERABLE if nonempty else Outcome.EMPTY_ON_UNANSWERABLE
    if not nonempty:
        return Outcome.NO_RESULTS
    if metrics.recall == 0:
        return Outcome.NO_RELEVANT_IN_TOP_K
    if metrics.recall < 1:
        return Outcome.PARTIAL_RECALL
    return Outcome.COMPLETE_RECALL


@dataclass(frozen=True, slots=True)
class RankedFact:
    rank: int
    chunk_id: str
    fact_id: str
    score: float


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    id: str
    split: Split
    kind: QuestionKind
    question: str
    answerable: bool
    relevant_fact_ids: tuple[str, ...]
    ranking: tuple[RankedFact, ...]
    metrics: dict[int, Metrics]
    outcomes: dict[int, Outcome]


def _summarize(queries: Sequence[QueryEvaluation]) -> dict[str, object]:
    answerable = [query for query in queries if query.answerable]
    unanswerable = [query for query in queries if not query.answerable]
    return {
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "answerable_macro": {
            k: {
                field: fmean(getattr(query.metrics[k], field) for query in answerable)
                for field in Metrics.__dataclass_fields__
            }
            for k in CUTOFFS
        },
        "unanswerable_nonempty_rate": {
            k: fmean(
                query.outcomes[k] == Outcome.NONEMPTY_ON_UNANSWERABLE for query in unanswerable
            )
            for k in CUTOFFS
        },
    }


def _measure_engine(
    retriever: Retriever, benchmark: Benchmark, repeats: int
) -> tuple[list[QueryEvaluation], dict[str, object]]:
    queries = []
    all_samples: list[int] = []
    medians: dict[str, float] = {}
    for case in benchmark.cases:
        request = SearchRequest(
            business_id=benchmark.business_id, query=case.question, top_k=max(CUTOFFS)
        )
        hits = retriever.search(request)
        ranked = tuple(
            RankedFact(hit.rank, hit.chunk.chunk_id, hit.chunk.fact_id, hit.score) for hit in hits
        )
        fact_ids = tuple(hit.fact_id for hit in ranked)
        metrics = {}
        if case.answerable:
            metrics = {k: metrics_at_k(fact_ids, case.relevant_fact_ids, k) for k in CUTOFFS}
        outcomes = {k: _outcome(metrics.get(k), bool(ranked[:k])) for k in CUTOFFS}
        queries.append(
            QueryEvaluation(**case.model_dump(), ranking=ranked, metrics=metrics, outcomes=outcomes)
        )

        samples = []
        for _ in range(repeats):
            start = perf_counter_ns()
            retriever.search(request)
            samples.append(perf_counter_ns() - start)
        all_samples.extend(samples)
        medians[case.id] = median(samples) / 1e6

    p95_index = ceil(0.95 * len(all_samples)) - 1
    return queries, {
        "query_mean_ms": fmean(all_samples) / 1e6,
        "query_p50_ms": median(all_samples) / 1e6,
        "query_p95_ms": sorted(all_samples)[p95_index] / 1e6,
        "per_query_p50_ms": medians,
    }


def evaluate(
    chunks: Sequence[KnowledgeChunk],
    benchmark: Benchmark,
    *,
    config: BM25Config | None = None,
    repeats: int = 20,
) -> tuple[dict[str, object], dict[str, object]]:
    """Return deterministic ranking evidence and a separate timing report."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    config = config or BM25Config()
    chunks = validate_chunks(chunks)
    benchmark.validate_labels(chunks)
    factories: dict[str, Callable[[Sequence[KnowledgeChunk]], Retriever]] = {
        "keyword_overlap": KeywordOverlapRetriever,
        "bm25": lambda corpus: BM25Retriever(corpus, config=config),
    }
    engines = {}
    timings = {}
    for name, build in factories.items():
        start = perf_counter_ns()
        retriever = build(chunks)
        indexing_ms = (perf_counter_ns() - start) / 1e6
        queries, latency = _measure_engine(retriever, benchmark, repeats)
        engines[name] = {
            "overall": _summarize(queries),
            "splits": {
                split: _summarize([query for query in queries if query.split == split])
                for split in Split
            },
            "queries": [asdict(query) for query in queries],
        }
        timings[name] = {"indexing_ms": indexing_ms, **latency}
    corpus_json = json.dumps([chunk.model_dump(mode="json") for chunk in chunks], sort_keys=True)
    evidence = {
        "schema_version": 1,
        "benchmark_version": benchmark.version,
        "benchmark_provenance": benchmark.provenance,
        "benchmark_sha256": sha256(benchmark.model_dump_json().encode()).hexdigest(),
        "corpus_sha256": sha256(corpus_json.encode()).hexdigest(),
        "business_id": benchmark.business_id,
        "chunk_count": len(chunks),
        "question_count": len(benchmark.cases),
        "cutoffs": CUTOFFS,
        "bm25_config": config.model_dump(),
        "engines": engines,
    }
    timing = {
        "schema_version": 1,
        "benchmark_sha256": evidence["benchmark_sha256"],
        "corpus_sha256": evidence["corpus_sha256"],
        "platform": platform.system(),
        "python": platform.python_version(),
        "query_repeats": repeats,
        "engines": timings,
    }
    return evidence, timing


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare BM25 and keyword overlap on the VoiceOps benchmark.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/retrieval-evaluation"))
    parser.add_argument("--repeats", type=int, default=20, help="timed searches per question and engine")
    args = parser.parse_args()
    data = files("voiceops").joinpath("data")
    try:
        with as_file(data.joinpath("rooftop_solar.json")) as path:
            chunks = build_chunks(load_dataset(path).knowledge_facts)
        with as_file(data.joinpath("retrieval_benchmark.json")) as path:
            benchmark = load_benchmark(path)
        evidence, timing = evaluate(chunks, benchmark, repeats=args.repeats)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, report in (("rankings.json", evidence), ("timing.json", timing)):
            path = args.output_dir / name
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {path}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"\n{evidence['question_count']} synthetic questions on {evidence['chunk_count']} chunks")
    print("Answerable macro averages across both splits")
    print(f"{'Engine':<17} {'K':>2} {'Recall':>8} {'Prec.':>8} {'Hit rate':>8} {'MRR':>8} {'nDCG':>8}")
    for name, engine in evidence["engines"].items():
        overall = engine["overall"]
        for k, metrics in overall["answerable_macro"].items():
            scores = " ".join(f"{value:8.4f}" for value in metrics.values())
            print(f"{name:<17} {k:>2} {scores}")
        print(f"  Nonempty on unanswerable @5: {overall['unanswerable_nonempty_rate'][5]:.1%}")
        elapsed = timing["engines"][name]
        print(
            f"  Index: {elapsed['indexing_ms']:.3f} ms | search median: "
            f"{elapsed['query_p50_ms']:.3f} ms | p95: {elapsed['query_p95_ms']:.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
