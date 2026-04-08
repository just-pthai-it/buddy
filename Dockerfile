FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY templates ./templates
COPY static ./static

RUN pip install --no-cache-dir -e .

CMD ["vna-web"]
