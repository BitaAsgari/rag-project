FROM python:3.11-slim

WORKDIR /app

# CPU-only torch keeps the image much smaller than the default GPU build
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY faq_rag ./faq_rag
RUN pip install --no-cache-dir -e ".[api]"

COPY data ./data

EXPOSE 8000
CMD ["sh", "-c", "faq-rag build && exec faq-rag serve --host 0.0.0.0"]