from faq_rag import config
from faq_rag.retrieval import bm25, store

CANDIDATES = 20  # results taken from each retriever before merging
RRF_K = 60


def fuse(result_lists, k):
    """Reciprocal Rank Fusion: score = sum of 1 / (RRF_K + rank)."""
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            scores[doc["id"]] = scores.get(doc["id"], 0) + 1 / (RRF_K + rank)
            docs[doc["id"]] = doc
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [docs[i] for i in best]


def retrieve(question, k=config.TOP_K):
    return fuse(
        [store.retrieve(question, CANDIDATES), bm25.retrieve(question, CANDIDATES)], k
    )