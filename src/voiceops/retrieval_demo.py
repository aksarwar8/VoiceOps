"""Search the bundled fictional business knowledge from the command line."""

import argparse
from importlib.resources import as_file, files

from voiceops.dataset import load_dataset
from voiceops.knowledge import build_chunks
from voiceops.models import FactCategory
from voiceops.retrieval import BM25Retriever, SearchRequest


def main() -> int:
    parser = argparse.ArgumentParser(description="Search VoiceOps knowledge using BM25.")
    parser.add_argument("business_id")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category", choices=list(FactCategory))
    args = parser.parse_args()

    try:
        request = SearchRequest(**vars(args))
        with as_file(files("voiceops").joinpath("data", "rooftop_solar.json")) as path:
            dataset = load_dataset(path)
        if not any(business.id == request.business_id for business in dataset.businesses):
            raise ValueError("unknown business ID in the bundled dataset")
        hits = BM25Retriever(build_chunks(dataset.knowledge_facts)).search(request)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print("BM25 search (scores are ranking values)")
    if not hits:
        print("No matching knowledge facts.")
    for hit in hits:
        chunk = hit.chunk
        synthetic = " | synthetic" if chunk.is_synthetic else ""
        print(f"{hit.rank}. {chunk.title} | score {hit.score:.6f} | {chunk.category}{synthetic}")
        print(f"   Source {chunk.fact_id} | chunk {chunk.chunk_id}")
        print(f"   {chunk.content}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
