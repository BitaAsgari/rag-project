import chromadb
from sentence_transformers import SentenceTransformer

from faq_rag import config
from faq_rag.data import load_faq, normalize

_embedder = None
_collection = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBED_MODEL)
    return _embedder


def build_index():
    """Embed the FAQ entries and store them (with the full text) in Chroma."""
    global _collection
    df = load_faq()
    documents = (df["question"] + "\n" + df["answer"]).tolist()
    if config.EMBED_TEXT == "question":
        texts = df["question"].tolist()
    elif config.EMBED_TEXT == "qa":
        texts = documents
    else:
        raise ValueError("EMBED_TEXT must be 'question' or 'qa'")
    vectors = _get_embedder().encode_document(
        [config.PASSAGE_PREFIX + t for t in texts], normalize_embeddings=True
    ).tolist()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass  # first run: nothing to delete
    col = client.create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    col.add(
        ids=df["id"].astype(str).tolist(),
        embeddings=vectors,
        documents=documents,
        metadatas=[{"category": str(c)} for c in df["category"]],
    )
    _collection = None
    return col.count()

def retrieve(question, k=config.TOP_K):
    """Return the k closest FAQ entries as a list of dicts."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _collection = client.get_collection(config.COLLECTION)
    
    qv = _get_embedder().encode_query(
        [config.QUERY_PREFIX + normalize(question)], normalize_embeddings=True
    ).tolist()

    res = _collection.query(query_embeddings=qv, n_results=k)
    return [
        {"id": i, "text": t, "distance": d}
        for i, t, d in zip(res["ids"][0], res["documents"][0], res["distances"][0])
    ]