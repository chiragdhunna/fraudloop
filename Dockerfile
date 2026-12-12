FROM ghcr.io/astral-sh/uv:0.11.19 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable \
    && groupadd --gid 10001 sentinel \
    && useradd --uid 10001 --gid sentinel --no-create-home sentinel \
    && mkdir -p /state \
    && chown sentinel:sentinel /state

ENV PATH="/app/.venv/bin:$PATH" SENTINEL_STATE_DIR=/state
USER sentinel
EXPOSE 8000
ENTRYPOINT ["sentinel"]
CMD ["serve", "--host", "0.0.0.0", "--no-access-log"]
