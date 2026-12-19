# Order Intelligence API image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    SUPPORT_LLM=stub \
    EMBEDDING_BACKEND=tfidf \
    RERANKER=none

WORKDIR /app

# 1. dependencies first, so this layer is cached until the requirements change
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. then the code, models and data the service reads
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY src/ src/
COPY models/ models/
COPY prompts/ prompts/
COPY scripts/partD_build_index.py scripts/
COPY data/restaurants.csv data/help_center.json data/

# 3. rebuild the (gitignored) Chroma store inside the image so /support/ask works offline
#    (the slim image serves the documented fallback path: stub LLM + TF-IDF retrieval, no PyTorch)
RUN python scripts/partD_build_index.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
