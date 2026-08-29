# ==============================================================================
# DOUYIN AI MULTIMODAL VIDEO STUDIO — PRODUCTION DOCKERFILE (PHA 10)
# Multi-stage Edge-Optimized Container with OpenVINO & Streamlit
# ==============================================================================

FROM python:3.10-slim as base

# Đặt biến môi trường hệ thống
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true

# Cài đặt thư viện hệ thống C++ & FFmpeg cho OpenCV / MediaPipe / OpenVINO
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Thiết lập thư mục làm việc
WORKDIR /app

# Sao chép và cài đặt các phụ thuộc Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Sao chép toàn bộ mã nguồn dự án
COPY . /app

# Tạo thư mục dữ liệu và phân quyền
RUN mkdir -p 1_Input_Raw 2_Output_Finished 3_Processed_Raw test_results configs models

# Mở cổng Streamlit Web UI
EXPOSE 8501

# Lệnh mặc định: Khởi chạy Streamlit Web AI Studio
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
