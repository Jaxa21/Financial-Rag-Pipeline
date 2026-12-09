FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/huggingface \
    OUTPUT_DIR=/data

WORKDIR /app

COPY requirements.txt ./
RUN grep -v -E '^(nvidia-|cuda-|triton)' requirements.txt > requirements-cpu.txt \
    && pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu \
    && rm requirements-cpu.txt

ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBEDDING_MODEL'])"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

COPY sample_data ./sample_data
COPY eval ./eval

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown -R app:app /data /opt/huggingface
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "financial_rag.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
