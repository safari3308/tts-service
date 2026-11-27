FROM python:3.10-slim

# 1. System dependencies (cached across builds)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Install Python dependencies before copying application code
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# 3. GitHub-hosted Vietnamese Kokoro packages (bustable independently)
ARG CACHE_BUST=1
RUN pip install --no-cache-dir "git+https://github.com/safari3308/vig2p.git@main"
RUN pip install --no-cache-dir "kokoro-vietnamese[onnx] @ git+https://github.com/safari3308/Kokoro-Vietnamese.git@main"

# 4. Copy application source & install package in editable/no-deps mode
COPY pyproject.toml app.py ./
COPY proto ./proto
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

ENV PYTHONUNBUFFERED=1 \
    GRPC_ENABLE_FORK_SUPPORT=0 \
    GRPC_VERBOSITY=ERROR \
    HTTP_HOST=0.0.0.0 \
    HTTP_PORT=8000 \
    GRPC_HOST=0.0.0.0 \
    GRPC_PORT=50051

EXPOSE 8000 50051

CMD ["python", "-m", "tts_service"]
