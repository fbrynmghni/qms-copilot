FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1

# Libraries first: this layer is reused when only our code changes
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project

# Our code, the procedures and the saved models
COPY README.md ./
COPY src ./src
COPY data/documents ./data/documents
COPY models/api_models.joblib ./models/
RUN uv sync --locked --no-default-groups

# Run as a normal user, not as root
RUN useradd --create-home app && mkdir vector_db && chown app vector_db
USER app

# Download the embedding model and build the search index now, not on the first question
RUN .venv/bin/python -m qms_copilot.docqa.index

EXPOSE 8000
CMD [".venv/bin/fastapi", "run", "src/qms_copilot/api/main.py", "--port", "8000"]