from collections import Counter
from importlib.resources import as_file, files
from math import log2

import pytest
from pydantic import ValidationError

from voiceops.dataset import load_dataset
from voiceops.knowledge import build_chunks, tokenize
from voiceops.retrieval_eval import Benchmark, BenchmarkCase, Metrics, evaluate, load_benchmark, metrics_at_k


@pytest.fixture
def benchmark_and_chunks():
    data = files("voiceops").joinpath("data")
    with as_file(data.joinpath("retrieval_benchmark.json")) as path:
        benchmark = load_benchmark(path)
    with as_file(data.joinpath("rooftop_solar.json")) as path:
        chunks = build_chunks(load_dataset(path).knowledge_facts)
    return benchmark, chunks


def test_binary_ranking_metrics_at_each_cutoff():
    ranking = ["wrong", "one", "other", "two"]
    expected = {"one", "two"}
    assert metrics_at_k(ranking, expected, 1) == Metrics(0, 0, 0, 0, 0)
    at_three = metrics_at_k(ranking, expected, 3)
    assert at_three == Metrics(0.5, 1 / 3, 1, 0.5, (1 / log2(3)) / (1 + 1 / log2(3)))
    at_five = metrics_at_k(ranking, expected, 5)
    assert at_five == Metrics(
        1, 2 / 5, 1, 0.5, (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3))
    )


def test_metrics_pad_precision_and_do_not_double_count_fact_ids():
    assert metrics_at_k(["one", "one"], ["one"], 5) == Metrics(1, 1 / 5, 1, 1, 1)
    assert metrics_at_k([], ["one"], 5) == Metrics(0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="answerable"):
        metrics_at_k(["one"], [], 5)
    with pytest.raises(ValueError, match="positive integer"):
        metrics_at_k(["one"], ["one"], 0)


def test_fixture_label_integrity_and_split_isolation(benchmark_and_chunks):
    benchmark, chunks = benchmark_and_chunks
    benchmark.validate_labels(chunks)
    assert len(chunks) == 9
    assert len(benchmark.cases) == 36
    assert benchmark.provenance == "synthetic_implementation_authored"
    assert Counter(case.kind for case in benchmark.cases) == {
        "direct": 11, "paraphrase": 7, "multi_fact": 6, "ambiguous": 3, "unanswerable": 9,
    }
    assert Counter((case.split, case.answerable) for case in benchmark.cases) == {
        ("development", True): 18,
        ("development", False): 6,
        ("provisional_review", True): 9,
        ("provisional_review", False): 3,
    }
    assert {label for case in benchmark.cases for label in case.relevant_fact_ids} == {
        chunk.fact_id for chunk in chunks
    }
    dev = [case for case in benchmark.cases if case.split == "development"]
    review = [case for case in benchmark.cases if case.split == "provisional_review"]
    assert {case.id for case in dev}.isdisjoint(case.id for case in review)
    assert {tokenize(case.question) for case in dev}.isdisjoint(tokenize(case.question) for case in review)


@pytest.mark.parametrize(
    ("update", "expected_error"),
    [
        ({"relevant_fact_ids": []}, "require labels"),
        ({"answerable": False}, "require none"),
        ({"kind": "unanswerable"}, "answerability disagree"),
        ({"kind": "multi_fact"}, "at least two"),
        ({"relevant_fact_ids": ["fact-one", "fact-one"]}, "must be unique"),
    ],
)
def test_rejects_invalid_case_labels(benchmark_and_chunks, update, expected_error):
    benchmark, _ = benchmark_and_chunks
    first = benchmark.cases[0]
    with pytest.raises(ValidationError, match=expected_error):
        BenchmarkCase.model_validate({**first.model_dump(), **update})


def test_rejects_duplicate_questions_across_splits(benchmark_and_chunks):
    benchmark, _ = benchmark_and_chunks
    raw = benchmark.model_dump()
    first = raw["cases"][0]
    duplicated = {**first, "id": "review-dup", "split": "provisional_review"}
    duplicated["question"] = first["question"].upper().rstrip("?") + "!"
    raw["cases"] += (duplicated,)
    with pytest.raises(ValidationError, match="duplicate normalized question"):
        Benchmark.model_validate(raw)
    raw["cases"] = (*raw["cases"][:-1], {**duplicated, "id": first["id"]})
    with pytest.raises(ValidationError, match="duplicate evaluation question ID"):
        Benchmark.model_validate(raw)


def test_rejects_unknown_and_foreign_business_fact_labels(benchmark_and_chunks):
    benchmark, chunks = benchmark_and_chunks
    raw = benchmark.model_dump()
    first = raw["cases"][0]
    raw["cases"] = ({**first, "relevant_fact_ids": ["fact-other"]}, *raw["cases"][1:])
    wrong = Benchmark.model_validate(raw)
    foreign = chunks[0].model_copy(update={
        "chunk_id": "fact-other:0", "fact_id": "fact-other", "business_id": "other",
    })
    for corpus in (chunks, (*chunks, foreign)):
        with pytest.raises(ValueError, match="out-of-business facts"):
            evaluate(corpus, wrong, repeats=1)


def test_load_benchmark_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text('{"cases": [], "cases": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_benchmark(path)


def test_reports_reproduce_rankings_independently_of_timing(benchmark_and_chunks):
    benchmark, chunks = benchmark_and_chunks
    evidence, timing = evaluate(chunks, benchmark, repeats=1)
    again, _ = evaluate(tuple(reversed(chunks)), benchmark, repeats=2)
    assert evidence == again
    assert evidence["cutoffs"] == (1, 3, 5)
    assert "query_repeats" not in evidence
    assert timing["query_repeats"] == 1
    assert evidence["corpus_sha256"] == timing["corpus_sha256"]
    for name, engine in evidence["engines"].items():
        queries = engine["queries"]
        answerable = [row for row in queries if row["answerable"]]
        unanswerable = [row for row in queries if not row["answerable"]]
        assert len(answerable) == 27 and len(unanswerable) == 9
        assert all(not row["metrics"] for row in unanswerable)
        assert all("score" in hit for row in queries for hit in row["ranking"])
        summary = engine["overall"]
        assert set(summary["answerable_macro"]) == {1, 3, 5}
        for k in evidence["cutoffs"]:
            nonempty = sum(bool(row["ranking"][:k]) for row in unanswerable)
            assert summary["unanswerable_nonempty_rate"][k] == nonempty / 9
            assert summary["answerable_macro"][k]["recall"] == pytest.approx(
                sum(row["metrics"][k]["recall"] for row in answerable) / 27
            )
        assert set(timing["engines"][name]["per_query_p50_ms"]) == {row["id"] for row in queries}
