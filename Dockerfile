# Serving image: only the API, the exported champion and its runtime deps.
# Build after `python -m hpm.export` has written model/.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY hpm/__init__.py hpm/config.py hpm/api.py hpm/
COPY model/ model/

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "hpm.api:app", "--host", "0.0.0.0", "--port", "8000"]
