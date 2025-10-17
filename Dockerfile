FROM python:3.10-slim

# Create non-root user
RUN useradd -m -u 1000 gbmuser && \
    mkdir -p /home/gbmuser/app && \
    chown -R gbmuser:gbmuser /home/gbmuser

WORKDIR /home/gbmuser/app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY --chown=gbmuser:gbmuser requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY --chown=gbmuser:gbmuser . .

# Install package
RUN pip install --no-cache-dir -e .

USER gbmuser

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "gbm_demand.cli", "--help"]

