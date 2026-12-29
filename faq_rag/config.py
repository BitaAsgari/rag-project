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
# name: (OpenAI-compatible base URL, API key variable, default model)
LLM_PROVIDERS = {
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-flash-lite-latest",
    ),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL")  # empty: the provider's default
TOP_K = 4
# the LLM that grades answers in eval-gen (a different one than the answering LLM)
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "groq")
JUDGE_MODEL = os.getenv("JUDGE_MODEL")
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")  # "vector", "bm25" or "hybrid"