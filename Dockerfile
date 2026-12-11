FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

COPY src ./src
COPY tests ./tests
COPY docs ./docs
COPY pyproject.toml README.md ./

EXPOSE 8000

CMD ["python3", "-m", "magnesium_flux_accum.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
