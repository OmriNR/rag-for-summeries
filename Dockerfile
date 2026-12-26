FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# Dependencies first, so code changes do not re-download torch.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project

COPY src ./src
COPY main.py ./
RUN uv sync --frozen --no-dev --no-cache

CMD [".venv/bin/python", "main.py"]

