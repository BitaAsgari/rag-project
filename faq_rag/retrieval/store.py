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
    """Embed the questions and store them (with the full text) in Chroma."""
    global _collection
    df = load_faq()
    vectors = _get_embedder().encode(
        df["question"].tolist(), normalize_embeddings=True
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
        documents=(df["question"] + "\n" + df["answer"]).tolist(),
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
    qv = _get_embedder().encode(
        [normalize(question)], normalize_embeddings=True
    ).tolist()
    res = _collection.query(query_embeddings=qv, n_results=k)
    return [
        {"id": i, "text": t, "distance": d}
        for i, t, d in zip(res["ids"][0], res["documents"][0], res["distances"][0])
    ]