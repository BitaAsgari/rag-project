import re

from rank_bm25 import BM25Okapi

from faq_rag import config
from faq_rag.data import load_faq, normalize

_index = None


def tokenize(text):
    """Split into words; half-spaces also split, so both spellings match."""
    return re.findall(r"\w+", normalize(text).lower())


def _get_index():
    global _index
    if _index is None:
        df = load_faq()
        docs = (df["question"] + "\n" + df["answer"]).tolist()
        _index = (
            BM25Okapi([tokenize(d) for d in docs]),
            df["id"].astype(str).tolist(),
            docs,
        )
    return _index


def retrieve(question, k=config.TOP_K):
    """Return up to k FAQ entries that share words with the question."""
    bm25, ids, docs = _get_index()
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
    return [{"id": ids[i], "text": docs[i]} for i in best if scores[i] > 0]