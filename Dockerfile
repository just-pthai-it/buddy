# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
ARG PREFETCH_MARKER_MODELS=false

WORKDIR /app

# Install runtime dependencies first to maximize cache reuse.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Optional build-time warmup: download Marker OCR/model assets into image cache
# so first /ingest request doesn't spend minutes fetching model files.
RUN if [ "$PREFETCH_MARKER_MODELS" = "true" ]; then \
      python -c "import fitz; d=fitz.open(); p=d.new_page(); p.insert_text((72, 72), 'Marker warmup'); d.save('/tmp/marker_warmup.pdf'); d.close()" \
      && marker_single /tmp/marker_warmup.pdf --output_dir /tmp/marker_warmup --output_format markdown \
      && rm -rf /tmp/marker_warmup /tmp/marker_warmup.pdf; \
    fi

# Copy application source and install package (without reinstalling deps).
COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps .

COPY data ./data
COPY templates ./templates
COPY static ./static

CMD ["vna-web"]
