import time

from google import genai
from google.genai import types
from langfuse import get_client

from faq_rag import config

_client = None

ANSWER_PROMPT = """فقط بر اساس متن‌های زیر به سؤال پاسخ بده.
اگر جواب در متن‌ها نیست، بگو «اطلاعاتی در این مورد ندارم».

متن‌ها:
{context}

سؤال: {question}"""


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))
    return _client


def generate(prompt, json_output=False, retries=3):
    """Send a prompt to Gemini; retry a few times on temporary errors."""
    cfg = (
        types.GenerateContentConfig(response_mime_type="application/json")
        if json_output
        else None
    )
    
    with get_client().start_as_current_observation(
        name="gemini", as_type="generation", model=config.LLM_MODEL, input=prompt
    ) as generation:
        for attempt in range(retries):
            try:
                response = _get_client().models.generate_content(
                    model=config.LLM_MODEL, contents=prompt, config=cfg
                )
                usage = response.usage_metadata
                generation.update(
                    output=response.text,
                    usage_details={
                        "input": usage.prompt_token_count or 0,
                        "output": usage.candidates_token_count or 0,
                    },
                )
                return response.text
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))

def answer(question, docs):
    """Answer a question using only the retrieved FAQ entries."""
    context = "\n\n---\n\n".join(d["text"] for d in docs)
    return generate(ANSWER_PROMPT.format(context=context, question=question))