import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

MODEL_ID = "gemini-flash-lite-latest"

def norm(t):
    return str(t).replace("ي", "ی").replace("ك", "ک").strip()

embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
col = chromadb.PersistentClient(path="./faq_db").get_collection("faq")

llm = genai.Client(http_options=types.HttpOptions(api_version="v1beta")) 

def ask(q, k=4):
    qv = embedder.encode([norm(q)], normalize_embeddings=True).tolist()
    docs = col.query(query_embeddings=qv, n_results=k)["documents"][0]
    context = "\n\n---\n\n".join(docs)
    prompt = f"""فقط بر اساس متن‌های زیر به سؤال پاسخ بده.
اگر جواب در متن‌ها نیست، بگو «اطلاعاتی در این مورد ندارم».

متن‌ها:
{context}

سؤال: {q}"""
    return llm.models.generate_content(model=MODEL_ID, contents=prompt).text

while True:
    q = input("\nسؤال (خروج: exit): ")
    if q.strip() == "exit":
        break
    print(ask(q))