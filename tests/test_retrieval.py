from math import isfinite, log

import pytest
from pydantic import ValidationError

from voiceops.knowledge import KnowledgeChunk, build_chunks, tokenize
from voiceops.models import BusinessPolicy, KnowledgeFact
from voiceops.retrieval import (
    BM25Config,
    BM25Retriever,
    KeywordOverlapRetriever,
    SearchRequest,
)


def fact(id="fact-one", *, title="Title", content="Solar battery", category="service", business="first"):
    return KnowledgeFact(
        id=id,
        business_id=business,
        created_at="2026-01-05T09:00:00Z",
        category=category,
        title=title,
        content=content,
        is_synthetic=True,
    )


def search(index, query, **kwargs):
    return index.search(SearchRequest(query=query, **{"business_id": "first", **kwargs}))


def test_tokenization_preserves_numbers_and_negation():
    assert tokenize("ＦＵＬＬ Grid-tied ６.５kW; not 7.25 kW.") == (
        "full", "grid", "tied", "6.5", "kw", "not", "7.25", "kw",
    )
    assert tokenize("I can’t, won't and didn't. There is no storage, never.") == (
        "i", "can", "not", "will", "not", "and", "did", "not",
        "there", "is", "no", "storage", "never",
    )
    assert tokenize("−5, .5, −.75, 5-7; 20%") == ("-5", "0.5", "-0.75", "5", "7", "20")
    assert tokenize("—!? _") == ()
    assert tokenize("Straße STRASSE") == ("strasse", "strasse")


def test_structural_chunking_is_stable_and_preserves_metadata():
    one = fact()
    two = fact("fact-two", category="process", business="second")
    chunks = build_chunks(fact for fact in (two, one))
    assert chunks == build_chunks([one, two])
    assert [chunk.chunk_id for chunk in chunks] == ["fact-one:0", "fact-two:0"]
    assert chunks[1].model_dump() == {
        "chunk_id": "fact-two:0",
        "fact_id": two.id,
        "business_id": two.business_id,
        "category": two.category,
        "title": two.title,
        "content": two.content,
        "is_synthetic": True,
    }


def test_invalid_duplicate_chunks_and_policies_are_rejected():
    one = fact()
    chunk, = build_chunks([one])
    with pytest.raises(ValueError, match="duplicate chunk ID"):
        build_chunks([one, one])
    with pytest.raises(ValueError, match="duplicate chunk ID"):
        BM25Retriever([chunk, chunk])
    with pytest.raises(ValidationError, match="searchable tokens"):
        build_chunks([fact(content="---")])
    with pytest.raises(ValidationError, match="fact_id as its prefix"):
        BM25Retriever([chunk.model_copy(update={"fact_id": "other"})])
    with pytest.raises(ValidationError, match="valid boolean"):
        KnowledgeChunk.model_validate({**chunk.model_dump(), "is_synthetic": "true"})
    policy = BusinessPolicy(
        id="policy-one", business_id=one.business_id, created_at=one.created_at,
        category="privacy", title="Private", rule="Never retrieve this",
    )
    with pytest.raises(TypeError, match="KnowledgeFact"):
        build_chunks([policy])


def test_default_bm25_matches_hand_calculation_for_multiple_terms():
    chunks = build_chunks([
        fact("fact-a", title="sun", content="sun sun roof"),
        fact("fact-b", title="roof", content="shade"),
    ])
    hits = search(BM25Retriever(chunks), "SUN roof sun")
    assert [hit.chunk.fact_id for hit in hits] == ["fact-a", "fact-b"]
    # N=2, avgdl=3, lengths 4 and 2, df(sun)=1 and df(roof)=2.
    # At k1=1.5 and b=.75, the denominator adds 1.875 or 1.125 to TF.
    expected_a = log(2) * 7.5 / 4.875 + log(1.2) * 2.5 / 2.875
    expected_b = log(1.2) * 2.5 / 2.125
    assert [hit.score for hit in hits] == pytest.approx([expected_a, expected_b])


def test_tf_saturates_and_length_normalization_penalizes_longer_documents():
    chunks = build_chunks([
        fact("fact-a", title="Sun", content="roof"),
        fact("fact-b", title="Sun", content="sun roof"),
        fact("fact-c", title="Sun", content="sun " * 49 + "roof"),
        fact("fact-d", title="Sun", content="roof " * 20),
    ])
    index = BM25Retriever(chunks, config=BM25Config(b=0))
    scores = {hit.chunk.fact_id: hit.score for hit in search(index, "sun")}
    assert scores["fact-a"] == scores["fact-d"]
    assert scores["fact-a"] < scores["fact-b"] < scores["fact-c"] < 2.5 * scores["fact-a"]
    scores = {
        hit.chunk.fact_id: hit.score for hit in search(BM25Retriever(chunks), "sun")
    }
    assert scores["fact-a"] > scores["fact-d"]


def test_maximum_finite_k1_returns_a_finite_score():
    index = BM25Retriever(build_chunks([fact()]), config=BM25Config(k1=1.7e308))
    assert isfinite(search(index, "solar")[0].score)


@pytest.mark.parametrize("engine", [BM25Retriever, KeywordOverlapRetriever])
def test_ties_are_sorted_by_chunk_id_and_keep_sequential_ranks(engine):
    chunks = build_chunks([fact("fact-b"), fact("fact-a")])
    hits = search(engine(reversed(chunks)), "solar")
    assert [hit.chunk.chunk_id for hit in hits] == ["fact-a:0", "fact-b:0"]
    assert hits[0].score == hits[1].score
    assert [hit.rank for hit in hits] == [1, 2]
    assert search(engine(chunks), "solar solar", top_k=1) == hits[:1]


@pytest.mark.parametrize("engine", [BM25Retriever, KeywordOverlapRetriever])
def test_empty_and_out_of_vocabulary_searches_return_no_hits(engine):
    index = engine(build_chunks([fact()]))
    for query in ("", "  \t", "!!!", "geothermal"):
        assert search(index, query) == ()
    assert search(engine([]), "solar") == ()
    assert search(index, "solar", business_id="unknown") == ()


@pytest.mark.parametrize("value", [0, -1, True, 1.25, "3"])
def test_top_k_rejects_invalid_values(value):
    with pytest.raises(ValidationError):
        SearchRequest(business_id="first", query="solar", top_k=value)


@pytest.mark.parametrize("options", [
    {"k1": 0}, {"k1": -1}, {"k1": float("inf")}, {"k1": float("nan")}, {"k1": True},
    {"b": -0.1}, {"b": 1.1}, {"b": float("nan")}, {"b": "0.75"},
])
def test_bm25_rejects_invalid_configuration(options):
    with pytest.raises(ValidationError):
        BM25Config(**options)


@pytest.mark.parametrize("engine", [BM25Retriever, KeywordOverlapRetriever])
def test_business_statistics_isolation_and_category_filtering(engine):
    company = [
        fact("fact-a", content="solar survey", category="process"),
        fact("fact-b", content="solar array solar panels"),
        fact("fact-c", content="monitoring data", category="support"),
    ]
    different = fact("fact-other", content="solar " * 100, business="second")
    mixed = engine(build_chunks([*company, different]))
    alone = engine(build_chunks(company))
    expected = search(alone, "solar")
    assert len(expected) == 2
    assert search(mixed, "solar") == expected
    own = search(mixed, "solar", category="process")
    assert [hit.chunk.fact_id for hit in own] == ["fact-a"]
    assert own[0].score == next(hit.score for hit in expected if hit.chunk.fact_id == "fact-a")
    assert search(mixed, "solar", category="support") == ()
    their_hits = search(mixed, "solar", business_id="second")
    assert [hit.chunk.fact_id for hit in their_hits] == ["fact-other"]
