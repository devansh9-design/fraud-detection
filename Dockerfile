# FastAPI scoring service. Build: docker build -t fraud-api .   Run: docker run -p 8000:8000 fraud-api
FROM scratch AS source
COPY src/ src/
COPY api/ api/
COPY models/model.joblib models/model.joblib
COPY app/demo_transactions.csv app/demo_transactions.csv

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-api.txt .
RUN --mount=type=secret,id=ca_bundle if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi; pip install --no-cache-dir -r requirements-api.txt

RUN useradd --create-home appuser
COPY --from=source --chown=appuser / /app/
ENV PYTHONPATH=/app/src MPLBACKEND=Agg OMP_NUM_THREADS=2
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:'+os.getenv('PORT','8000')+'/health')"
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
