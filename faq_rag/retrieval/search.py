from faq_rag import config


def get_retriever():
    """Return the retrieve function selected by RETRIEVAL_MODE."""
    if config.RETRIEVAL_MODE == "vector":
        from faq_rag.retrieval.store import retrieve
    elif config.RETRIEVAL_MODE == "bm25":
        from faq_rag.retrieval.bm25 import retrieve
    elif config.RETRIEVAL_MODE == "hybrid":
        from faq_rag.retrieval.hybrid import retrieve
    else:
        raise ValueError("RETRIEVAL_MODE must be 'vector', 'bm25' or 'hybrid'")
    return retrieve