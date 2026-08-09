# Use Python Slim base image
FROM python:3.10-slim

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

# 🌟 1. Install required system tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    espeak-ng \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 🌟 2. Install PyTorch with CUDA 12.1 support (for RTX 3060 Ti GPU)
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 🌟 3. Install ONNX Runtime GPU and core libraries
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    python-multipart \
    soundfile \
    ffsubsync \
    kokoro \
    onnxruntime-gpu

# 🌟 4. Install custom fixed forks (vig2p & Kokoro-Vietnamese)
RUN pip install --no-cache-dir "git+https://github.com/safari3308/vig2p.git@main"
RUN pip install --no-cache-dir "kokoro-vietnamese[onnx] @ git+https://github.com/safari3308/Kokoro-Vietnamese.git@main"

COPY app.py /app/
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
