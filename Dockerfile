FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Create non-root user for container security
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip==26.3 && \
    pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

# Default command satisfies the <3-minute one-command automated evaluation routine.
# For web dashboard hosting (e.g., Render/HF Spaces), run: python -m src.main --serve
CMD ["python", "-m", "src.main", "--accounts", "50", "--days", "504", "--seed", "42"]
