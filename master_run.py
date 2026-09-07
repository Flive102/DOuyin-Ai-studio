"""
master_run.py — Bộ điều phối dây chuyền tự động Douyin -> AI Tracker
Hỗ trợ chạy trên cả Windows, macOS và Linux.
"""
import os
import sys
import subprocess
from datetime import datetime

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(PROJECT_DIR, 'automation_log.txt')
PYTHON_EXE = sys.executable

def log(msg):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    formatted = f"[{timestamp}] {msg}"
    print(formatted)
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(formatted + '\n')
    except Exception:
        pass

def run_step(step_name, script_name):
    script_path = os.path.join(PROJECT_DIR, script_name)
    if not os.path.exists(script_path):
        log(f"⚠️ Bỏ qua {step_name}: Không tìm thấy tệp {script_name}")
        return False
    log(f"🚀 Bắt đầu: {step_name} ({script_name})...")
    res = subprocess.run([PYTHON_EXE, script_path], cwd=PROJECT_DIR)
    if res.returncode == 0:
        log(f"✅ Hoàn thành: {step_name}")
        return True
    else:
        log(f"❌ Lỗi ở bước: {step_name} (Mã lỗi: {res.returncode})")
        return False

def main():
    log("=" * 60)
    log("BẮT ĐẦU CHẠY DÂY CHUYỀN DOUYIN -> AI TRACKER")
    log("=" * 60)

    # Bước 1: Cào video mới từ Douyin
    ok1 = run_step("Bước 1: Cào video Douyin", "douyin_scraper.py")

    # Bước 2: AI YOLO Tracking, dán mặt nạ, lách bản quyền đa tầng
    ok2 = run_step("Bước 2: AI Tracker & Video Processing", "tracker.py")

    log("=" * 60)
    if ok1 and ok2:
        log("🎉 HOÀN THÀNH XUẤT SẮC TOÀN BỘ DÂY CHUYỀN! Video nằm trong 'TikTok_Output/'")
    else:
        log("⚠️ Dây chuyền hoàn tất với một số cảnh báo. Vui lòng kiểm tra log.")
    log("=" * 60)

if __name__ == '__main__':
    main()
