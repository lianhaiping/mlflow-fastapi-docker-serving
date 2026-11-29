# Dockerfile - the recipe for the fraud scoring image. Build from the repo root:
#     docker build -t fraud-scoring:v1 serving
# Each instruction adds a layer; Docker reuses unchanged layers, so the slow package install
# is redone only when requirements-serve.txt changes, not when the code or the model changes.

# 1. Start from a small official Python image (Debian Linux + Python 3.12, about 50 MB)
FROM python:3.12-slim

# 2. Settings for Python and the service: no .pyc files, logs straight to the console,
#    and where the app finds the model inside the image
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/model

# 3. XGBoost needs the OpenMP library for multi-threading; the slim image leaves it out
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 4. Python packages first (slow, rarely changes), then the code and the model (fast, often change)
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY app/ app/
COPY model/xgboost-model.json model/scoring.json model/

# 5. Run as an ordinary user, not root: if the service were ever compromised, it could not
#    change the system inside the container
RUN useradd --create-home --uid 1000 appuser
USER appuser

# 6. The port the service listens on, and how Docker checks it is healthy (every 30 s)
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" || exit 1

# 7. What runs when a container starts: uvicorn serving the FastAPI app on all interfaces
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
