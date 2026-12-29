import json
import sqlite3
import time

from faq_rag import config
from faq_rag.data import load_faq
from faq_rag.generation.llm import generate

PROMPT = """You are building a test set for an FAQ search system.
Below is one FAQ entry (in Persian). Write {n} NEW questions that a real user
might ask and that THIS entry answers.

Rules:
- Write in Persian, in different styles (formal, casual, short, long).
- Do not copy the wording of the original question; paraphrase it.
- Each question must make sense on its own (never say "this text" or "the entry").
- For each question also write a short reference answer based only on the entry.

Return only JSON: a list of objects with the keys "question" and "reference_answer".

FAQ entry:
{chunk}
"""


def _init_db():
    config.EVAL_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.EVAL_DB)
    con.execute(
        """CREATE TABLE IF NOT EXISTS synthetic_qa (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               chunk_id TEXT NOT NULL,
               question TEXT NOT NULL,
               reference_answer TEXT)"""
    )
    return con


def generate_synthetic(n_per_chunk=3, limit=None, pause=4):
    """Ask the LLM for questions about each chunk and store them in SQLite.

    Chunks that already have questions are skipped, so the command can be
    stopped and run again (useful with free-tier rate limits).
    """
    df = load_faq()
    con = _init_db()
    done = {r[0] for r in con.execute("SELECT DISTINCT chunk_id FROM synthetic_qa")}
    processed = 0
    for _, row in df.iterrows():
        chunk_id = str(row["id"])
        if chunk_id in done:
            continue
        if limit is not None and processed >= limit:
            break
        chunk = f"{row['question']}\n{row['answer']}"
        try:
            items = json.loads(
                generate(PROMPT.format(n=n_per_chunk, chunk=chunk), json_output=True)
            )
            if isinstance(items, dict):
                 # JSON mode returns an object: take the list inside it
                items = next((v for v in items.values() if isinstance(v, list)), [])
            items = [i for i in items if isinstance(i, dict) and i.get("question")]
        except Exception as error:
            print(f"chunk {chunk_id}: skipped ({type(error).__name__})")
            continue
        for item in items:
            con.execute(
                "INSERT INTO synthetic_qa (chunk_id, question, reference_answer) "
                "VALUES (?, ?, ?)",
                (chunk_id, item["question"], item.get("reference_answer")),
            )
        con.commit()
        processed += 1
        print(f"chunk {chunk_id}: {len(items)} questions")
        time.sleep(pause)
    con.close()