# Serving image: the API, the demo page and the committed champions.
# No MLflow and no training code needed at run time.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY mldemo/__init__.py mldemo/config.py mldemo/reinforcement.py mldemo/api.py mldemo/
COPY static/ static/
COPY models/ models/

RUN useradd --create-home --uid 10001 appuser
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "mldemo.api:app", "--host", "0.0.0.0", "--port", "8000"]
