"""Score generated answers with RAGAS faithfulness and answer relevancy."""
import asyncio
import random
import sqlite3

import pandas as pd
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness
from sentence_transformers import SentenceTransformer

from faq_rag import config
from faq_rag.generation.llm import answer, provider_settings
from faq_rag.retrieval.search import get_retriever

OUTPUT_CSV = config.ROOT / "generation_eval.csv"


class LocalEmbedding(BaseRagasEmbedding):
    """Let RAGAS use the same local embedding model as the retriever."""

    def __init__(self):
        super().__init__()
        self.model = SentenceTransformer(config.EMBED_MODEL)

    def embed_text(self, text, **kwargs):
        return self.model.encode(text, normalize_embeddings=True).tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


def _sample_questions(n, seed=42):
    con = sqlite3.connect(config.EVAL_DB)
    rows = con.execute("SELECT question FROM synthetic_qa ORDER BY id").fetchall()
    con.close()
    questions = [r[0] for r in rows]
    return random.Random(seed).sample(questions, min(n, len(questions)))


async def _run(questions, pause):
    url, api_key, model = provider_settings(config.JUDGE_PROVIDER, config.JUDGE_MODEL)
    client = AsyncOpenAI(base_url=url, api_key=api_key, max_retries=5)
    judge = llm_factory(model, client=client, max_tokens=4096)
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=LocalEmbedding())
    relevancy.prompt.instruction += " Write the question in the language of the answer."
    retrieve = get_retriever()

    rows = []
    for i, question in enumerate(questions, start=1):
        try:
            docs = retrieve(question)
            reply = answer(question, docs)
            f = await faithfulness.ascore(
                user_input=question,
                response=reply,
                retrieved_contexts=[d["text"] for d in docs],
            )
            r = await relevancy.ascore(user_input=question, response=reply)
        except Exception as error:
            print(f"{i}/{len(questions)} skipped ({type(error).__name__}: {error})")
        else:
            rows.append(
                {
                    "question": question,
                    "answer": reply,
                    "faithfulness": f.value,
                    "answer_relevancy": r.value,
                }
            )
            print(f"{i}/{len(questions)} faithfulness={f.value:.2f} relevancy={r.value:.2f}")
        await asyncio.sleep(pause)
    return rows, model


def evaluate_generation(n=20, pause=10):
    """Answer n test questions, grade the answers and save them to a CSV file."""
    rows, judge_model = asyncio.run(_run(_sample_questions(n), pause))
    if not rows:
        print("Nothing was scored.")
        return None
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    scores = table[["faithfulness", "answer_relevancy"]].mean().to_dict()
    print(f"\nanswers: {config.LLM_PROVIDER}   judge: {judge_model}   scored: {len(table)}")
    for name, value in scores.items():
        print(f"{name}: {value:.3f}")
    return scores