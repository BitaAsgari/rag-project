import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "faq_qa_pairs.csv"
EVAL_DB = ROOT / "data" / "synthetic_qa.db"
CHROMA_DIR = ROOT / "faq_db"

EMBED_MODEL = os.getenv("EMBED_MODEL", "codefuse-ai/F2LLM-v2-0.6B")
EMBED_TEXT = os.getenv("EMBED_TEXT", "qa")  # "question" or "qa"
# each model/text combination gets its own collection
COLLECTION = f"faq_{EMBED_MODEL.split('/')[-1]}_{EMBED_TEXT}"
# e5 models expect these prefixes
QUERY_PREFIX = "query: " if "e5" in EMBED_MODEL else ""
PASSAGE_PREFIX = "passage: " if "e5" in EMBED_MODEL else ""
LLM_MODEL = "gemini-flash-lite-latest"
TOP_K = 4
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")  # "vector", "bm25" or "hybrid"