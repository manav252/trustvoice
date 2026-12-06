# TrustVoice API + test page (CPU). Models are fetched and hash-checked at build time.
#   docker build -t trustvoice . && docker run -p 7860:7860 trustvoice
# Port 7860 is the Hugging Face Spaces default; override with -e PORT=8000.
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates unzip ffmpeg \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchaudio==2.11.0 \
 && pip install --no-cache-dir -r requirements-serve.txt

COPY . .
ENV TRUSTVOICE_DATA_ROOT=/opt/trustvoice-data \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_XET=1 \
    PYTHONUNBUFFERED=1
RUN bash scripts/fetch_aasist.sh \
 && bash scripts/fetch_rawnet2.sh \
 && python scripts/fetch_ecapa.py \
 && chown -R app:app /opt /app

# Code version for the system fingerprint (the image has no .git):
#   docker build --build-arg TRUSTVOICE_CODE_COMMIT=$(git rev-parse HEAD) -t trustvoice .
ARG TRUSTVOICE_CODE_COMMIT=
ENV HF_HUB_OFFLINE=1 TRUSTVOICE_THREADS=2 TRUSTVOICE_CODE_COMMIT=${TRUSTVOICE_CODE_COMMIT}
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
