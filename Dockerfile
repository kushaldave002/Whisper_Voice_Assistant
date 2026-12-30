# CPU image for local smoke tests. CUDA inference is faster on the host or Colab;
# this image does not ship NVIDIA drivers or a CUDA torch wheel.
FROM python:3.11-slim-bookworm AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

COPY app.py evaluate.py ./
COPY voice_ui/ ./voice_ui/

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS transcription
RUN pip install --no-cache-dir openai-whisper numpy fastapi uvicorn python-multipart
ENV TRANSCRIBE_ONLY=1 WHISPER_MODEL=tiny.en

FROM base AS assistant
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
