# Dockerfile: the recipe for building this app's image.
# Each instruction creates a cached "layer". Docker reuses unchanged layers on
# rebuilds, so the slow steps (installing libraries, downloading the model)
# come first and the code, which changes most often, comes last.

# Start from an official slim Linux image with Python 3.12 already installed.
FROM python:3.12-slim

# PYTHONUNBUFFERED: print logs immediately (otherwise they can lag in Docker).
# PIP_NO_CACHE_DIR: don't keep pip's download cache, which keeps the image smaller.
# HF_HOME: where the AI model gets saved inside the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.models

WORKDIR /app

# Install the CPU-only build of PyTorch first. The default build includes GPU
# (CUDA) libraries that add several gigabytes and aren't needed here.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model during the build, so the container starts
# without needing the internet and without a slow first search.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the application code last (it changes the most).
COPY *.py ./
COPY static ./static

# Run as a regular user instead of root: if the app were ever compromised,
# the attacker wouldn't have admin rights inside the container.
RUN useradd --create-home appuser \
    && mkdir -p papers cache \
    && chown -R appuser /app
USER appuser

EXPOSE 8000

# --host 0.0.0.0 makes the server reachable from outside the container.
# (The default, 127.0.0.1, would only accept connections from inside it.)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
