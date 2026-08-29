#!/bin/bash
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$PROJECT_DIR/automation_log.txt"

cd "$PROJECT_DIR" || exit

# Kích hoạt môi trường ảo nếu có
if [ -d "$PROJECT_DIR/ai_env/bin" ]; then
    source "$PROJECT_DIR/ai_env/bin/activate" 2>/dev/null || true
fi

echo "========================================================" >> "$LOG_FILE"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] BẮT ĐẦU CHẠY DÂY CHUYỀN DOUYIN -> AI TRACKER" >> "$LOG_FILE"

PYTHON_BIN="python3"
if [ -f "$PROJECT_DIR/ai_env/bin/python" ]; then
    PYTHON_BIN="$PROJECT_DIR/ai_env/bin/python"
elif command -v python &>/dev/null; then
    PYTHON_BIN="python"
fi

# Bước 1: Scraper (Tải video Douyin)
echo "[$(date +'%H:%M:%S')] -> Bước 1: Đang cào video từ Douyin..." | tee -a "$LOG_FILE"
$PYTHON_BIN douyin_scraper.py >> "$LOG_FILE" 2>&1

# Bước 2: AI Tracker & Video Processing (YOLO Pose + Face Mask + Lách bản quyền)
echo "[$(date +'%H:%M:%S')] -> Bước 2: Đang nhận diện AI, dán mặt nạ & biên tập lách bản quyền..." | tee -a "$LOG_FILE"
$PYTHON_BIN tracker.py >> "$LOG_FILE" 2>&1

echo "[$(date +'%Y-%m-%d %H:%M:%S')] HOÀN THÀNH TOÀN BỘ DÂY CHUYỀN! Video thành phẩm trong 'TikTok_Output/'" | tee -a "$LOG_FILE"
echo "========================================================" >> "$LOG_FILE"
