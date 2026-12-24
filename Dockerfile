FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root user for safer container runtime.
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt ./
# Install lightweight core runtime (no multi-GB PyTorch/CUDA weights baked in).
RUN pip install --upgrade pip && \
    pip install starlette uvicorn python-multipart pypdf python-dotenv pillow pandas streamlit

COPY --chown=appuser:appuser . .

USER appuser

# Default port for both Streamlit (8501) and custom Starlette web UI.
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/api/status')" || exit 1

# Never bake API keys into the image; pass GROQ_API_KEY at runtime if desired.
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8501"]
