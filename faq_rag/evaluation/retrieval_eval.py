import sqlite3

from faq_rag import config
from faq_rag.evaluation.metrics import hit_at_k, reciprocal_rank


def evaluate_retrieval(retrieve_fn=None, k=config.TOP_K):
    """Run every synthetic question through the retriever and print metrics.

    retrieve_fn(question, k) must return a list of dicts with an "id" key.
    Passing a different function lets you compare retrieval methods.
    """

    if retrieve_fn is None:
        from faq_rag.retrieval.search import get_retriever
        retrieve_fn = get_retriever()

    con = sqlite3.connect(config.EVAL_DB)
    rows = con.execute("SELECT chunk_id, question FROM synthetic_qa").fetchall()
    con.close()

    hits_1 = hits_k = rr_sum = 0
    failures = []
    for chunk_id, question in rows:
        ids = [d["id"] for d in retrieve_fn(question, k=k)]
        hits_1 += hit_at_k(ids, chunk_id, 1)
        hits_k += hit_at_k(ids, chunk_id, k)
        rr_sum += reciprocal_rank(ids, chunk_id)
        if chunk_id not in ids:
            failures.append((chunk_id, question, ids))

    n = len(rows)
    print(f"mode: {config.RETRIEVAL_MODE}   model: {config.EMBED_MODEL}   text: {config.EMBED_TEXT}")
    print(f"questions: {n}")
    print(f"Hit@1: {hits_1 / n:.3f}   Hit@{k}: {hits_k / n:.3f}   MRR@{k}: {rr_sum / n:.3f}")
    for chunk_id, question, ids in failures[:5]:
        print(f"MISS  expected={chunk_id} got={ids}  q={question}")
    return {"hit@1": hits_1 / n, f"hit@{k}": hits_k / n, f"mrr@{k}": rr_sum / n}