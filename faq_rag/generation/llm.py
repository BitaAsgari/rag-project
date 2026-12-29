import os
import time

from langfuse import get_client
from openai import OpenAI

from faq_rag import config

_client = None

ANSWER_PROMPT = """فقط بر اساس متن‌های زیر به سؤال پاسخ بده.
اگر جواب در متن‌ها نیست، بگو «اطلاعاتی در این مورد ندارم».

متن‌ها:
{context}

سؤال: {question}"""


def provider_settings(provider, model=None):
    """Return (base_url, api_key, model) for one of the configured providers."""
    if provider not in config.LLM_PROVIDERS:
        raise ValueError(f"Provider must be one of {list(config.LLM_PROVIDERS)}")
    url, key_name, default_model = config.LLM_PROVIDERS[provider]
    api_key = os.getenv(key_name)
    if not api_key:
        raise ValueError(f"Set {key_name}")
    return url, api_key, model or default_model


def _get_client():
    """Return (client, model) for the provider selected by LLM_PROVIDER."""
    global _client
    if _client is None:
        url, api_key, model = provider_settings(config.LLM_PROVIDER, config.LLM_MODEL)
        client = OpenAI(base_url=url, api_key=api_key, max_retries=0)
        _client = (client, model)
    return _client


def generate(prompt, json_output=False, retries=3):
    """Send a prompt to the LLM; retry a few times on temporary errors."""
    client, model = _get_client()
    options = {"response_format": {"type": "json_object"}} if json_output else {}
    with get_client().start_as_current_observation(
        name=config.LLM_PROVIDER, as_type="generation", model=model, input=prompt
    ) as generation:
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    **options,
                )
                reply = response.choices[0].message.content
                usage = response.usage
                generation.update(
                    output=reply,
                    usage_details={
                        "input": usage.prompt_tokens if usage else 0,
                        "output": usage.completion_tokens if usage else 0,
                    },
                )
                return reply
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))


def answer(question, docs):
    """Answer a question using only the retrieved FAQ entries."""
    context = "\n\n---\n\n".join(d["text"] for d in docs)
    return generate(ANSWER_PROMPT.format(context=context, question=question))