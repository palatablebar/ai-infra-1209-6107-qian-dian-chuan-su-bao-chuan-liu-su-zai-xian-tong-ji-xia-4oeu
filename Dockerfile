FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CHARTER_DB_PATH=/app/data/charter_rank.sqlite3 \
    CHARTER_RECEIPT_DIR=/app/data/receipts

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests
COPY src ./src

RUN mkdir -p /app/data/receipts

EXPOSE 8000

CMD ["python3", "-m", "diving_charter_rank.server", "--host", "0.0.0.0", "--port", "8000"]
