# LIAR Shortcut Audit inference API (CPU). Owner: Omarfahdi.
# Model weights are never baked into the image: mount a bundle at /model at run time.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    LIAR_MODEL_BUNDLE=/model

WORKDIR /app

# CPU-only torch first, so `pip install .` does not pull the multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home --uid 10001 app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "liar_shortcut_audit.api:app", "--host", "0.0.0.0", "--port", "8000"]
