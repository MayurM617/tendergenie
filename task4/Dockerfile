FROM python:3.11-slim

WORKDIR /app

# 1. Install dependencies in their own layer for cache efficiency
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Create a non-root user
RUN useradd -m appuser
USER appuser

# 3. Copy application code (weights are mounted as a volume at runtime)
COPY --chown=appuser:appuser app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]