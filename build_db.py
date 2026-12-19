import pandas as pd, chromadb
from sentence_transformers import SentenceTransformer

def norm(t):
    return (str(t).replace("ي", "ی").replace("ك", "ک")
                  .replace("پاسخ:", "").strip())

df = pd.read_csv("faq_qa_pairs.csv")
df["question"] = df["question"].map(norm)
df["answer"] = df["answer"].map(norm)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
vectors = model.encode(df["question"].tolist(), normalize_embeddings=True).tolist()

client = chromadb.PersistentClient(path="./faq_db")
client.delete_collection("faq") if "faq" in [c.name for c in client.list_collections()] else None
col = client.create_collection("faq", metadata={"hnsw:space": "cosine"})

col.add(
    ids=[str(i) for i in range(len(df))],
    embeddings=vectors,
    documents=(df["question"] + "\n" + df["answer"]).tolist(),
)
print("دیتابیس ساخته شد:", col.count(), "ردیف")