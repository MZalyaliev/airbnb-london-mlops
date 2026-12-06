FROM python:3.11-slim-bookworm

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/__init__.py src/model.py src/preprocessing.py src/
COPY api/app.py api/
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
