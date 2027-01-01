FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app/src UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv pip install --no-cache-dir uv==0.14.0 && uv sync --locked --no-default-groups --no-python-downloads
COPY src src
COPY docs/manifest.json docs/manifest.json
RUN chmod 755 docs && chmod 644 docs/manifest.json
USER 10001:10001
CMD ["uvicorn","recall.api:app","--host","0.0.0.0","--port","8000"]
