from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "faq_qa_pairs.csv"
EVAL_DB = ROOT / "data" / "synthetic_qa.db"
CHROMA_DIR = ROOT / "faq_db"

COLLECTION = "faq"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "gemini-flash-lite-latest"
TOP_K = 4