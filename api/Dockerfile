FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
    "piper-tts==1.3.0" \
    "fastapi==0.115.6" \
    "uvicorn[standard]==0.34.0" \
    "pydantic==2.10.4"

COPY api/ /app/api/
COPY configs/ /app/configs/

ENV PYTHONPATH=/app

EXPOSE 8080
CMD ["uvicorn", "api.app:app", "--host=0.0.0.0", "--port=8080"]

