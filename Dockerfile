FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=10000

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 10000

CMD ["sh", "-c", "exec python -m uvicorn churnguard.api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
