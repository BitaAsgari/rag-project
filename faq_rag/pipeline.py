from langfuse import get_client

from faq_rag import config
from faq_rag.generation.llm import answer


def ask(question, retrieve):
    """Retrieve and answer one question, recorded as a single Langfuse trace."""
    langfuse = get_client()
    with langfuse.start_as_current_observation(name="rag", input=question) as trace:
        with langfuse.start_as_current_observation(
            name="retrieval",
            as_type="retriever",
            input=question,
            metadata={
                "mode": config.RETRIEVAL_MODE,
                "embed_model": config.EMBED_MODEL,
                "k": config.TOP_K,
            },
        ) as span:
            docs = retrieve(question)
            span.update(output=docs)
        reply = answer(question, docs)
        trace.update(output=reply)
    return reply