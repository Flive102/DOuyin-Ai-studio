import os
import sys
import glob
import shutil
import json
import subprocess
import importlib.util
from datetime import datetime, timedelta
from video_quality_gate import VideoQualityGate

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# --- CẤU HÌNH ---
INPUT_DIR = '1_Input_Raw'
COOKIE_FILE = 'douyin_cookie.txt'
STATE_FILE = 'last_index.txt' 
HISTORY_FILE = 'download_history.txt' 
COOLDOWN_FILE = 'channel_cooldowns.json' # Nhà giam giữ các kênh chạm đáy

MAX_TOTAL_CLIPS = 10
START_DEPTH = 10       
MAX_DEPTH = 100        
COOLDOWN_DAYS = 7     # Số ngày cho kênh "nghỉ ngơi" trước khi quét lại

os.makedirs(INPUT_DIR, exist_ok=True)

def get_f2_command_prefix():
    """Tìm kiếm lệnh thực thi f2 CLI khả dụng trên hệ thống (đa nền tảng)."""
    run_f2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_f2.py')
    if os.path.exists(run_f2):
        return [sys.executable, run_f2]
    which_f2 = shutil.which('f2')
    if which_f2:
        return [which_f2]
    if importlib.util.find_spec('f2') is not None:
        return [sys.executable, '-m', 'f2.cli.cli_commands']
    return None

# Khởi tạo AI Quality Gate (Pha 5) — Chỉ nhận video từ 5.0s đến 20.0s
quality_gate = VideoQualityGate(pass_threshold=60.0, min_duration_sec=5.0, max_duration_sec=20.0)

def load_history():
    if not os.path.exists(HISTORY_FILE): return set()
    with open(HISTORY_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        return set(line.strip() for line in f if line.strip())

def load_cooldowns():
    if os.path.exists(COOLDOWN_FILE):
        try:
            with open(COOLDOWN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                return json.load(f)
        except Exception: pass
    return {}

def save_cooldowns(cooldowns):
    with open(COOLDOWN_FILE, 'w', encoding='utf-8') as f:
        json.dump(cooldowns, f, indent=4)

def is_cooling_down(url, cooldowns):
    """Kiểm tra xem kênh có đang bị đóng băng không. Đã hết hạn thì thả ra."""
    if url in cooldowns:
        cooldown_date = datetime.strptime(cooldowns[url], '%Y-%m-%d')
        if datetime.now() - cooldown_date < timedelta(days=COOLDOWN_DAYS):
            return True # Vẫn đang chịu án đóng băng
        else:
            # Đã hết 7 ngày, ân xá cho kênh này!
            del cooldowns[url]
            save_cooldowns(cooldowns)
            return False
    return False

def parse_netscape_cookies(filepath):
    # Hỗ trợ đọc cả Netscape format và JSON format (từ douyin_cookies.json)
    target_files = [filepath, 'douyin_cookies.json'] if filepath != 'douyin_cookies.json' else [filepath]
    for target in target_files:
        if not os.path.exists(target):
            continue
        try:
            with open(target, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read().strip()
            if not content:
                continue
            if content.startswith('[') and content.endswith(']'):
                data = json.loads(content)
                if isinstance(data, list):
                    cookie_list = [f"{c['name']}={c['value']}" for c in data if isinstance(c, dict) and 'name' in c and 'value' in c]
                    if cookie_list:
                        return "; ".join(cookie_list)
            # Netscape TSV format
            cookie_parts = []
            for line in content.splitlines():
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.strip().split('\t')
                if len(parts) >= 7:
                    cookie_parts.append(f"{parts[5]}={parts[6]}")
            if cookie_parts:
                return "; ".join(cookie_parts)
        except Exception:
            continue
    return ""

def rescue_one_video_only(history_set):
    mp4_files = glob.glob(f"{INPUT_DIR}/*/**/*.mp4", recursive=True)
    total_pulled = len(mp4_files)
    
    if not mp4_files:
        for item in os.listdir(INPUT_DIR):
            item_path = os.path.join(INPUT_DIR, item)
            if os.path.isdir(item_path): shutil.rmtree(item_path, ignore_errors=True)
        return 0, total_pulled

    mp4_files.sort(key=lambda x: os.path.basename(x), reverse=True)
    saved_count = 0
    
    for mp4_file in mp4_files:
        filename = os.path.basename(mp4_file)
        dest = os.path.join(INPUT_DIR, filename)
        
        if filename in history_set:
            os.remove(mp4_file)
            continue
            
        if saved_count < 1:
            shutil.move(mp4_file, dest)

            # 🎯 PHA 5: AI VIDEO QUALITY GATE CHECK
            q_res = quality_gate.evaluate(dest)
            if not q_res['pass']:
                reasons_str = "; ".join(q_res['reasons']) if q_res['reasons'] else "Dưới ngưỡng 60 điểm"
                print(f"   🚫 AI QUALITY GATE LOẠI BỎ: {filename} | Điểm: {q_res['score']}/100 | Lý do: {reasons_str}")
                try:
                    os.remove(dest)
                except Exception:
                    pass
                continue  # Tiếp tục tìm clip khác trong đợt tải
            else:
                print(f"   ✅ AI QUALITY GATE DUYỆT ĐẠT CHUẨN: {filename} | Điểm: {q_res['score']}/100")

            history_set.add(filename)
            with open(HISTORY_FILE, 'a', encoding='utf-8') as hf:
                hf.write(filename + '\n')
            print(f"   🎯 Bắt được ĐÚNG 1 CLIP MỚI ĐẠT CHUẨN: {filename}")
            saved_count += 1
        else:
            os.remove(mp4_file)

    for item in os.listdir(INPUT_DIR):
        item_path = os.path.join(INPUT_DIR, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path, ignore_errors=True)
            
    return saved_count, total_pulled

def run_scraper():
    f2_cmd = get_f2_command_prefix()
    if f2_cmd is None:
        print("❌ Thư viện/CLI 'f2' chưa được cài đặt!")
        print("💡 Vui lòng chạy: pip install f2")
        return

    if not os.path.exists('channels.txt'):
        print("❌ Thiếu channels.txt"); return
    with open('channels.txt', 'r', encoding='utf-8', errors='ignore') as f:
        channels = [line.strip() for line in f if line.strip()]
    channel_index_map = {url: idx for idx, url in enumerate(channels)}  # O(1) lookup, tránh .index() O(n)

    start_index = 0
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r', encoding='utf-8', errors='ignore') as sf:
                start_index = (int(sf.read().strip()) + 1) % len(channels)
        except Exception: start_index = 0

    rotated_channels = channels[start_index:] + channels[:start_index]
    
    print(f"🚀 Scraper V10.4 (Cơ Chế Đóng Băng Thông Minh): Bắt đầu từ kênh #{start_index + 1}")
    
    cookie_str = parse_netscape_cookies(COOKIE_FILE)
    cookie_args = ['-k', cookie_str] if cookie_str else []
    
    history_set = load_history()
    cooldowns = load_cooldowns()
    
    total_count = 0
    last_processed_idx = start_index
    channel_depth = {url: START_DEPTH for url in channels}

    while total_count < MAX_TOTAL_CLIPS:
        keep_digging = False 
        
        for url in rotated_channels:
            if total_count >= MAX_TOTAL_CLIPS: 
                break
                
            current_real_idx = channel_index_map[url]  # O(1) thay vì O(n)
            
            # 🎯 KIỂM TRA LỆNH ĐÓNG BĂNG NGAY TỪ VÒNG GỬI XE
            if is_cooling_down(url, cooldowns):
                print(f"\n❄️ [Kênh #{current_real_idx + 1}] Đang trong thời gian đóng băng {COOLDOWN_DAYS} ngày. Bỏ qua siêu tốc!")
                continue
                
            current_depth = channel_depth[url]
            
            if current_depth > MAX_DEPTH:
                continue 
                
            keep_digging = True
            print(f"\n📡 [Kênh #{current_real_idx + 1}] Đang yêu cầu kéo {current_depth} clip...")
            
            cmd = f2_cmd + [
                'dy', '-u', url,
                '-M', 'post',
                '-p', INPUT_DIR,
                '-o', str(current_depth)
            ] + cookie_args
            env_vars = os.environ.copy()
            env_vars['PYTHONIOENCODING'] = 'utf-8'
            subprocess.run(cmd, cwd=os.getcwd(), env=env_vars)
            
            saved_this_round, total_pulled = rescue_one_video_only(history_set)
            
            if saved_this_round > 0:
                total_count += saved_this_round
                last_processed_idx = current_real_idx 
                print(f"✅ Đã chốt 1 clip. CHUYỂN KÊNH NGAY! (Tổng: {total_count}/{MAX_TOTAL_CLIPS})")
            else:
                # 🎯 KHI KÊNH CHẠM ĐÁY: ĐƯA VÀO NHÀ GIAM COOLDOWN
                if total_pulled < current_depth:  # Fix: bao gồm cả kênh trả về 0 video (private/lỗi)
                    print(f"🛑 CHẠM ĐÁY! Kênh chỉ có {total_pulled} clip. Đóng băng kênh này {COOLDOWN_DAYS} ngày!")
                    cooldowns[url] = datetime.now().strftime('%Y-%m-%d')
                    save_cooldowns(cooldowns)
                    channel_depth[url] = 999  # Ép bỏ qua trong vòng lặp hiện tại
                else:
                    channel_depth[url] += 5
                    if channel_depth[url] <= MAX_DEPTH:
                        print(f"🤷 Toàn đồ cũ! Vòng sau sẽ đào sâu xuống {channel_depth[url]} clip.")
                    else:
                        print(f"⚠️ Kênh này đã vét sạch đến giới hạn. Khóa tạm thời cho đợt chạy này!")

        if not keep_digging:
            print(f"\n🏁 Mọi kênh đều đã chạm đáy hoặc đang bị đóng băng. Nghỉ thôi!")
            break

    if total_count > 0:
        print(f"\n🎉 Đã gom đủ {total_count} clip chuẩn bị xuất xưởng!")

    with open(STATE_FILE, 'w', encoding='utf-8') as sf:
        sf.write(str(last_processed_idx))
    print(f"💾 Lưu vị trí cuối: Kênh #{last_processed_idx + 1}")

if __name__ == "__main__":
    run_scraper()