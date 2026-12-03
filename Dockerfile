# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv /opt/venv && \
    groupadd --system visionguard && \
    useradd --system --gid visionguard --create-home visionguard

WORKDIR /app

COPY pyproject.toml README.md ./
# The training toolchain (DVC, MLflow, Keras Tuner, plotting libraries) belongs
# in the development environment, not in the serving image. Install only the
# web application's runtime dependencies, then install the local package
# without resolving its full training dependency set.
RUN pip install --upgrade pip && \
    pip install \
      "flask>=3.1,<4" \
      "gunicorn>=23,<24" \
      "numpy>=2.1,<2.3" \
      "pillow>=11,<13" \
      "psycopg[binary]>=3.2,<4" \
      "pyyaml>=6.0,<7" \
      "python-dotenv>=1.1,<2" \
      "requests>=2.32,<3" \
      "sqlalchemy>=2.0,<3" \
      "tensorflow-cpu==2.21.0"

COPY src ./src
RUN pip install --no-deps .

COPY models/champion.keras /app/models/champion.keras

RUN chown -R visionguard:visionguard /app
USER visionguard

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "visionguard.web.app:create_app()"]
