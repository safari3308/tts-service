FROM python:3.10-slim

# 1. Cài đặt System packages (Docker sẽ cache tầng này mãi mãi nếu không đổi OS)
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Tạo requirements.txt tạm hoặc COPY file dependency tách biệt
# Chỉ copy các file cấu hình dependency TRƯỚC khi copy source code!
COPY requirements.txt .

# 3. Dùng Pip Cache Mount để lưu lại các file .whl (PyTorch, CUDA, ONNX)
# Dù có clear cache của Docker thì pip vẫn dùng lại wheel đã tải trong host
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# 4: Tạo mốc phá cache riêng cho các repo GitHub
ARG CACHE_BUST=1
RUN pip install --no-cache-dir "git+https://github.com/safari3308/vig2p.git@main"
RUN pip install --no-cache-dir "kokoro-vietnamese[onnx] @ git+https://github.com/safari3308/Kokoro-Vietnamese.git@main"

# 🌟 5. ĐẶT CODE ỨNG DỤNG Ở DÒNG CUỐI CÙNG
# Mỗi khi bạn chỉnh sửa app.py, Docker CHỈ REBUILD TỪ DÒNG NÀY TRỞ ĐI (mất 1-2 giây)
COPY app.py /app/

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
