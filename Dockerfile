# Backend (FastAPI). Build context: repo root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# deps first so this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# non-root user; /app is owned by it so `python -m eval.run_bench` can still write results/
RUN useradd --create-home --uid 1000 app && chown app:app /app

# loading.py sets ROOT = /app, so these folders must sit directly under it
COPY --chown=app:app api/ api/
COPY --chown=app:app src/ src/
COPY --chown=app:app eval/ eval/
COPY --chown=app:app xgboost_scratch_mod.py .
COPY --chown=app:app Processed_Datasets/ Processed_Datasets/
COPY --chown=app:app Models/ Models/
COPY --chown=app:app results/ results/

USER app
EXPOSE 8000

# models are loaded at startup, so allow a generous start period
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
