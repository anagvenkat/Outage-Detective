FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra llm --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra llm --no-editable

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home app && mkdir .cache && chown app .cache
COPY --from=build /app/.venv ./.venv
COPY data ./data
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --start-period=180s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health')"]
# The first start downloads the models and builds the index. Mount /app/.cache to keep them.
CMD ["outage", "serve", "--host", "0.0.0.0"]
