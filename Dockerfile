# Vehicle Recall RAG Assistant: one container with the API, the UI, the
# embedding model and a prebuilt FAISS index.
#
# Build:  docker build -t vehicle-recall-rag .
# Run:    docker run -p 8080:8080 -e LLM_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... vehicle-recall-rag
#         (without a key it runs the offline extractive backend)

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache \
    PORT=8080

WORKDIR /app

# CPU-only torch first: the default wheel bundles CUDA and adds GBs for nothing.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY data/snapshot/ data/snapshot/

# Bake the embedding model and the index into the image at build time, so a
# cold start (e.g. Cloud Run scaling from zero) never downloads anything.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -m src.ingest build
# Everything is local now: stop huggingface_hub from calling the network at runtime.
ENV HF_HUB_OFFLINE=1

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8080
# Cloud Run / Azure inject $PORT; default 8080 locally.
CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${PORT}"]
