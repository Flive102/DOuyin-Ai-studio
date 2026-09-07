# BÁO CÁO TỔNG HỢP TOÀN BỘ LỖI VÀ VẤN ĐỀ CỦA DỰ ÁN
**Dự án:** DOuyin-Ai-studio (Douyin to AI Multimodal Video Processing Pipeline)  
**Thời gian thực hiện quét & kiểm thử:** 2026-09-05  
**Hệ điều hành kiểm thử:** Windows 11 (AMD64) | Python 3.11.0  
**Người thực hiện:** Antigravity AI Pair Programmer  

---

## 📑 MỤC LỤC
1. [TỔNG QUAN TÌNH TRẠNG DỰ ÁN](#1-tổng-quan-tình-trạng-dự-án)
2. [CÁC LỖI NGHIÊM TRỌNG GÂY CRASH HỆ THỐNG (CRITICAL BUGS)](#2-các-lỗi-nghiêm-trọng-gây-crash-hệ-thống-critical-bugs)
3. [LỖI MÔI TRƯỜNG & KHÔNG TƯƠNG THÍCH HỆ ĐIỀU HÀNH (ENVIRONMENT & OS ISSUES)](#3-lỗi-môi-trường--không-tương-thích-hệ-điều-hành-environment--os-issues)
4. [LỖI LOGIC XỬ LÝ VIDEO & BẢN QUYỀN (PIPELINE & LOGIC BUGS)](#4-lỗi-logic-xử-lý-video--bản-quyền-pipeline--logic-bugs)
5. [LỖI GIAO DIỆN WEB & HẠ TẦNG DEVOPS (UI & DEVOPS MISMATCHES)](#5-lỗi-giao-diện-web--hạ-tầng-devops-ui--devops-mismatches)
6. [KẾT QUẢ KIỂM THỬ THỰC TẾ 23 TEST SUITES (TEST EXECUTION AUDIT)](#6-kết-quả-kiểm-thử-thực-tế-23-test-suites-test-execution-audit)
7. [KIỂM ĐỊNH TÀI NGUYÊN, MÔ HÌNH AI & CƠ SỞ DỮ LIỆU](#7-kiểm-định-tài-nguyên-mô-hình-ai--cơ-sở-dữ-liệu)
8. [LỘ TRÌNH VÀ GIẢI PHÁP KHẮC PHỤC TRIỆT ĐỂ (REMEDIATION PLAN)](#8-lộ-trình-và-giải-pháp-khắc-phục-triệt-để-remediation-plan)

---

## 1. TỔNG QUAN TÌNH TRẠNG DỰ ÁN

Hệ thống đã được quét toàn diện qua 4 cấp độ:
- **Cấp độ 1: Cú pháp & Khả năng nạp (AST & Module Import Audit)** trên toàn bộ 41 tệp Python.
- **Cấp độ 2: Kiểm thử hồi quy tự động (23 Test Suites)** bao gồm Unit Tests, Video Integration Tests trên video thực và Stress/Edge-case Audit Tests.
- **Cấp độ 3: Rà soát tĩnh (Static Analysis & Ruff/Flake8 Linter)**.
- **Cấp độ 4: Tích hợp dây chuyền chính (End-to-End Execution)** qua `master_run.py`, `douyin_scraper.py`, `tracker.py` và `app.py`.

### Đánh giá chung:
- **Điểm mạnh:** Lõi thuật toán AI ở các file độc lập (`face_pose_3d.py`, `smart_camera.py`, `smart_lock.py`, `model_loader.py`, `fast_inference.py`, `pose_fx.py`, `beat_sync.py`, `video_db.py`, `video_quality_gate.py`) được thiết kế thuật toán rất tốt, vượt qua 100% assertions của 23 bộ test suite.
- **Điểm nghẽn nghiêm trọng:** **Dây chuyền thực thi chính (`master_run.py`, `douyin_scraper.py`, `tracker.py`) hiện tại KHÔNG THỂ CHẠY ĐƯỢC TRÊN WINDOWS** do dính 3 lỗi crash chí mạng (lỗi giải nén dictionary, lỗi nhị phân macOS và lỗi mã hóa tiếng Việt Windows console).

---

## 2. CÁC LỖI NGHIÊM TRỌNG GÂY CRASH HỆ THỐNG (CRITICAL BUGS)

### 🔴 LỖI 1: `tracker.py` Crash toàn bộ khi xử lý video (`ValueError: too many values to unpack`)
- **Tệp tin:** [`tracker.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/tracker.py#L161)
- **Dòng lỗi:** 161
- **Đoạn mã hiện tại:**
  ```python
  # 🔍 PHA 5: AI VIDEO QUALITY GATE (KIỂM ĐỊNH ĐỘ NÉT, ÁNH SÁNG, TỈ LỆ NGƯỜI)
  q_decision, q_score, q_details = quality_gate.evaluate(video_file)
  if q_decision != 'PASS':
      ...
  ```
- **Nguyên nhân:**
  Phương thức `VideoQualityGate.evaluate()` trong [`video_quality_gate.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/video_quality_gate.py#L323-L341) trả về một Dictionary chứa 6 khóa:
  ```python
  return {
      'pass': bool,
      'score': float,
      'reasons': list,
      'details': dict,
      'meta': dict,
      'eval_time_ms': float
  }
  ```
  Khi thực hiện unpack dictionary sang 3 biến (`q_decision, q_score, q_details`), Python sẽ cố unpack các keys của dict và ném lỗi runtime:
  ```text
  ValueError: too many values to unpack (expected 3, got 6)
  ```
  Kể cả nếu dict chỉ có 3 keys thì giá trị unpack nhận được là chuỗi tên khóa (`'pass'`, `'score'`) chứ không phải giá trị logic (`True`/`False`).
- **Hậu quả:** `tracker.py` văng lỗi và dừng hoạt động 100% ngay trên video đầu tiên, làm toàn bộ pipeline biên tập video bị tê liệt.
- **Cách khắc phục:**
  Sửa dòng 161-165 của `tracker.py`:
  ```python
  q_res = quality_gate.evaluate(video_file)
  if not q_res['pass']:
      print(f"   ⛔ [Pha 5] Video không đạt chuẩn AI Quality Gate ({q_res['score']:.1f}/100): {q_res.get('reasons', [])}. Bỏ qua!")
      return
  q_score = q_res['score']
  q_details = q_res['details']
  print(f"   ✅ [Pha 5] AI Quality Gate: PASS (Điểm: {q_score:.1f}/100)")
  ```

---

### 🔴 LỖI 2: `master_run.py` Crash ngay khi vừa khởi động (`UnicodeEncodeError` trên Windows Console)
- **Tệp tin:** [`master_run.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/master_run.py#L17)
- **Dòng lỗi:** 17 (gọi từ dòng 40)
- **Đoạn mã hiện tại:**
  ```python
  def log(msg):
      timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
      formatted = f"[{timestamp}] {msg}"
      print(formatted)
      ...
  def main():
      ...
      log("BẮT ĐẦU CHẠY DÂY CHUYỀN DOUYIN -> AI TRACKER")
  ```
- **Thông báo lỗi thực tế khi chạy:**
  ```text
  UnicodeEncodeError: 'charmap' codec can't encode character '\u1eae' in position 23: character maps to <undefined>
  ```
- **Nguyên nhân:**
  Trên Windows, mã hóa ngõ ra tiêu chuẩn (stdout) mặc định thường là `cp1252` hoặc `cp437`, không thể hiển thị các ký tự tiếng Việt có dấu (`Ắ`, `Â`, `Ề`). Các tệp khác như `test_phase1.py`, `tracker.py` đều có đoạn cấu hình UTF-8, nhưng `master_run.py` lại bị bỏ sót.
- **Hậu quả:** File điều phối trung tâm của dự án không thể chạy được trên môi trường Windows nếu không gán cờ môi trường đặc biệt.
- **Cách khắc phục:** Thêm đoạn mã sau vào đầu `master_run.py`:
  ```python
  if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
      try:
          sys.stdout.reconfigure(encoding='utf-8', errors='replace')
      except Exception:
          pass
  ```

---

### 🔴 LỖI 3: `douyin_scraper.py` Không thể thực thi trên Windows (Lỗi tệp nhị phân macOS / Lệnh shell sai)
- **Tệp tin:** [`douyin_scraper.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/douyin_scraper.py#L21) và [`douyin_scraper.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/douyin_scraper.py#L169)
- **Dòng lỗi:** 21, 169
- **Đoạn mã hiện tại:**
  ```python
  F2_PATH = os.path.join(os.getcwd(), 'f2_env', 'bin', 'f2')
  ...
  cmd = f"\"{F2_PATH}\" dy -u '{url}' -M post -p '{INPUT_DIR}' -o {current_depth} {cookie_arg}"
  os.system(cmd)
  ```
- **Nguyên nhân kép:**
  1. `F2_PATH` trỏ tới `f2_env/bin/f2`. Đây là một file script shell Unix được đóng gói từ macOS với shebang `#!/Users/apple/Desktop/tiktok/f2_env/bin/python3.11`. Trên Windows, tệp này không có đuôi `.exe`, Windows Shell (`cmd.exe`) lập tức báo lỗi:
     ```text
     '"c:\Users\Nhat\Downloads\tiktok\tiktok\f2_env\bin\f2"' is not recognized as an internal or external command, operable program or batch file.
     ```
  2. Gói thư viện `f2` hoàn toàn chưa được cài đặt trong môi trường Python của máy (`python -c "import f2"` trả về `ModuleNotFoundError: No module named 'f2'`).
  3. Lệnh `os.system` dùng dấu nháy đơn `'{url}'` và `'{INPUT_DIR}'`. Trong Windows `cmd.exe`, dấu nháy đơn `'` không được hiểu là quote mà là một ký tự chuỗi thông thường, khiến URL bị truyền sai thành `'https://...'` dẫn đến lỗi phân giải URL.
- **Hậu quả:** Bước 1 (Cào video Douyin) bị hỏng hoàn toàn trên Windows, không tải được bất kỳ video nào.
- **Cách khắc phục:**
  - Cài đặt `f2` CLI trên môi trường Windows (`pip install f2`).
  - Dùng `shutil.which('f2')` hoặc gọi trực tiếp qua module Python: `sys.executable -m f2.cli.cli_commands`.
  - Dùng `subprocess.run([...])` truyền tham số dạng danh sách (list) thay vì nối chuỗi với `os.system` và dấu nháy đơn.

---

## 3. LỖI MÔI TRƯỜNG & KHÔNG TƯƠNG THÍCH HỆ ĐIỀU HÀNH (ENVIRONMENT & OS ISSUES)

### ⚠️ LỖI 4: Thư mục môi trường ảo `ai_env/` và `f2_env/` là rác tồn đọng từ macOS
- **Vị trí:** [`ai_env/`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/ai_env) và [`f2_env/`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/f2_env)
- **Chi tiết:**
  - Cả 2 thư mục đều chứa file `.DS_Store`, cấu trúc `bin/` (Mach-O symlinks), `src/node-v18.20.2-darwin-x64`.
  - Không có thư mục `Scripts/` của Windows, không có `python.exe`.
  - Khi chạy các công cụ tự động như `pytest` hay indexer, hệ thống quét đệ quy qua hàng chục nghìn file trong các thư mục này gây treo (hang) và quá tải CPU.
- **Khắc phục:** Cần xóa bỏ hoặc đưa 2 thư mục này vào `.gitignore` và hướng dẫn người dùng tạo venv chuẩn theo từng hệ điều hành.

---

### ⚠️ LỖI 5: Tệp Shell script `master_run.sh` không chạy được trên Windows và trỏ sai môi trường ảo
- **Tệp tin:** [`master_run.sh`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/master_run.sh#L8-L17)
- **Chi tiết:**
  - Dòng 8-10: Cố gắng `source "$PROJECT_DIR/ai_env/bin/activate"` vốn chỉ hoạt động trên Linux/macOS.
  - Dự án thiếu tệp `master_run.bat` hoặc `master_run.ps1` tương ứng cho người dùng Windows.

---

### ⚠️ LỖI 6: Lỗi tiềm ẩn Crash Unicode trên `douyin_scraper.py` và `config_manager.py`
- **Tệp tin:** [`douyin_scraper.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/douyin_scraper.py) và [`config_manager.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/config_manager.py)
- **Chi tiết:**
  Cả hai tệp đều chứa các lệnh `print()` có ký tự tiếng Việt hoặc Emoji (ví dụ: `print("❄️ [Kênh...] Đang trong thời gian đóng băng...")`), nhưng không cấu hình `sys.stdout.reconfigure(encoding='utf-8')`. Khi chạy trực tiếp trong terminal Windows mặc định sẽ gây `UnicodeEncodeError`.

---

## 4. LỖI LOGIC XỬ LÝ VIDEO & BẢN QUYỀN (PIPELINE & LOGIC BUGS)

### 🔴 LỖI 7: Lệnh FFmpeg trong `tracker.py` triệt tiêu toàn bộ âm thanh (`-an`)
- **Tệp tin:** [`tracker.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/tracker.py#L499)
- **Dòng lỗi:** 499
- **Đoạn mã hiện tại:**
  ```python
  ffmpeg_cmd = [
      'ffmpeg', '-y', '-i', temp_file, 
      '-filter_complex', f'[0:v]{vf_filter}[outv]',
      '-map', '[outv]', '-an',
      ...
  ```
- **Chi tiết:** Tham số `-an` (`audio none`) nói cho FFmpeg bỏ qua hoàn toàn track âm thanh của video.
- **Hậu quả:** Toàn bộ video thành phẩm xuất ra thư mục `TikTok_Output/` **hoàn toàn không có tiếng (mute)**! Trong khi đó, toàn bộ Pha 7 được xây dựng để trích xuất âm thanh, phân tích STFT nhịp beat, tính toán Speed Ramping và virality score. Video không có tiếng thì không thể đăng lên TikTok/Reels.
- **Khắc phục:** Cần remux lại track audio từ video gốc (hoặc audio đã qua xử lý tốc độ) vào video thành phẩm.

---

### ⚠️ LỖI 8: Tự động xóa vĩnh viễn video đầu vào `1_Input_Raw` mà không có chế độ sao lưu
- **Tệp tin:** [`tracker.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/tracker.py#L514)
- **Chi tiết:**
  ```python
  if os.path.exists(final_output):
      os.remove(temp_file)
      os.remove(video_file)  # Xóa video gốc
  ```
  Nếu quá trình phân tích Pha 7 sau đó (dòng 525-567) gặp sự cố (ví dụ lỗi ghi DB hoặc lỗi trích xuất thumbnail), video gốc đã bị xóa vĩnh viễn và không thể phục hồi để render lại.

---

### ⚠️ LỖI 9: Telemetry OpenVINO INT8 bị ghi nhận sai lệch (False Negative) vào SQLite
- **Tệp tin:** [`tracker.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/tracker.py#L537)
- **Đoạn mã hiện tại:**
  ```python
  'openvino_acceleration_used': 1 if yolo_telemetry.get('engine') == 'openvino' else 0,
  ```
- **Chi tiết:**
  Trong [`model_loader.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/model_loader.py#L154), khi mô hình tối ưu INT8 được nạp, telemetry trả về `'engine': 'openvino_int8'`.
  So sánh `== 'openvino'` trả về `False` (tương đương `0`). Do đó, bảng `ai_quality_telemetry` trong cơ sở dữ liệu sẽ ghi nhận là mô hình KHÔNG được tăng tốc OpenVINO, làm sai lệch báo cáo thống kê hiệu năng.
- **Khắc phục:** Sửa thành `'openvino_acceleration_used': 1 if 'openvino' in str(yolo_telemetry.get('engine', '')) else 0`.

---

## 5. LỖI GIAO DIỆN WEB & HẠ TẦNG DEVOPS (UI & DEVOPS MISMATCHES)

### ⚠️ LỖI 10: Sai lệch tên trường dữ liệu trong Streamlit Web Studio (`app.py`)
- **Tệp tin:** [`app.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/app.py#L195)
- **Đoạn mã hiện tại:**
  ```python
  st.metric("✅ Quality Pass Rate", f"{overall_stats.get('pass_rate_percent', 100.0):.1f}%")
  ```
- **Chi tiết:**
  Trong [`video_db.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/video_db.py#L471), hàm `get_overall_summary_stats()` trả về trường `'pass_rate_pct'`. `app.py` lại tìm kiếm `'pass_rate_percent'`. Do không tìm thấy, `get()` luôn trả về giá trị mặc định `100.0%`. Giao diện Web hiển thị sai lệch chỉ số chất lượng thực tế.

---

### ⚠️ LỖI 11: Nút "Process Video" trong `app.py` chỉ là mô phỏng giả (Mock Simulation)
- **Tệp tin:** [`app.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/app.py#L270-L281)
- **Chi tiết:**
  Nút bấm "Process Video" chỉ gọi `time.sleep()` để tăng thanh phần trăm ảo mà không hề kích hoạt luồng xử lý `process_video()`. Phần hiển thị video bên phải trỏ cố định vào file kiểm thử `test_results/test_phase7_multimodal_output.mp4`. Nếu file này chưa tồn tại, giao diện không thể sinh ra video mới cho người dùng.

---

### ⚠️ LỖI 12: Bất đồng bộ cấu hình thư mục đầu ra trong Docker & Docker-Compose
- **Tệp tin:** [`Dockerfile`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/Dockerfile#L38), [`docker-compose.yml`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/docker-compose.yml#L14) và [`tracker.py`](file:///c:/Users/Nhat/Downloads/tiktok/tiktok/tracker.py#L28)
- **Chi tiết:**
  - `tracker.py` quy định thư mục xuất thành phẩm là: `OUTPUT_DIR = 'TikTok_Output'`.
  - Trong `Dockerfile` dòng 38 lại tạo thư mục: `2_Output_Finished`.
  - Trong `docker-compose.yml` dòng 14 và 30 lại mount volume: `- ./2_Output_Finished:/app/2_Output_Finished`.
  - Khi chạy qua Docker container, video xuất ra nằm trong `TikTok_Output` của container và KHÔNG được đồng bộ ra thư mục `2_Output_Finished` của máy chủ host. Người dùng không thấy video đầu ra trên máy chủ thật.

---

## 6. KẾT QUẢ KIỂM THỬ THỰC TẾ 23 TEST SUITES (TEST EXECUTION AUDIT)

Đã khởi chạy thực nghiệm toàn bộ **23 bộ kiểm thử** trong dự án với kết quả như sau:

| STT | Tên Bộ Kiểm Thử | Mục Đích Kiểm Thử | Trạng Thái | Thời Gian | Ghi Chú |
|:---:|:---|:---|:---:|:---:|:---|
| 1 | `test_phase1.py` | 3D Face Pose Estimation & Euler Angles | ✅ PASS | 6.92s | 100% Passed |
| 2 | `test_phase2.py` | 4D Kalman Filter & Cinematic Director | ✅ PASS | 1.45s | 100% Passed |
| 3 | `test_phase3.py` | Smart Lock Multi-person & BestFrame | ✅ PASS | 7.20s | 100% Passed |
| 4 | `test_phase4.py` | OpenVINO INT8 Model Loader & Inference | ✅ PASS | 35.33s | 100% Passed |
| 5 | `test_phase5.py` | Video Quality Gate (7 synthetic tests) | ⚠️ TIMEOUT* | 90s / 60.12s | Đạt 100% (8/8 tests) khi chạy độc lập |
| 6 | `test_phase6.py` | Pose Visual Effects (Flash, Glow, Zoom) | ✅ PASS | 7.09s | 100% Passed |
| 7 | `test_phase7.py` | Multimodal Beat-Sync & Speed Ramping | ✅ PASS | 4.46s | 100% Passed |
| 8 | `test_phase8_ui.py` | Streamlit & Plotly UI Module Sanity | ✅ PASS | 31.04s | 100% Passed |
| 9 | `test_phase9_showcase.py` | GitHub Portfolio & README Audit | ✅ PASS | 0.26s | 100% Passed |
| 10 | `test_phase10_mlops.py` | MLOps Dockerfile & YAML Config Audit | ✅ PASS | 0.57s | 100% Passed |
| 11 | `test_audit_phase2.py` | Stress Test & Edge Cases Pha 2 | ✅ PASS | 5.00s | 100% Passed |
| 12 | `test_audit_phase3.py` | Stress Test & Poison Data Pha 3 | ✅ PASS | 8.46s | 100% Passed |
| 13 | `test_audit_phase4.py` | Stress Test & RAM Leak OpenVINO Pha 4 | ✅ PASS | 55.86s | 100% Passed |
| 14 | `test_audit_phase5.py` | Edge Cases & Boundary Limits Pha 5 | ✅ PASS | 69.22s | 100% Passed |
| 15 | `test_audit_phase6.py` | Stress Test & Color Overflow Pha 6 | ✅ PASS | 19.69s | 100% Passed |
| 16 | `test_audit_phase7.py` | Stress Test SQLite WAL & Beat Sync Pha 7| ✅ PASS | 22.84s | 100% Passed |
| 17 | `test_phase1_video.py` | Chạy thực tế Pha 1 trên video thật | ✅ PASS | 48.88s | 100% Passed |
| 18 | `test_phase2_video.py` | Chạy thực tế Pha 2 trên video thật | ✅ PASS | 37.65s | 100% Passed |
| 19 | `test_phase3_video.py` | Chạy thực tế Pha 3 trên video thật | ✅ PASS | 87.91s | 100% Passed |
| 20 | `test_phase4_video.py` | Chạy thực tế Pha 4 trên video thật | ✅ PASS | 31.74s | 100% Passed |
| 21 | `test_phase5_video.py` | Chạy thực tế Pha 5 trên video thật | ✅ PASS | 20.64s | 100% Passed |
| 22 | `test_phase6_video.py` | Chạy thực tế Pha 6 trên video thật | ✅ PASS | 33.25s | 100% Passed |
| 23 | `test_phase7_video.py` | Chạy thực tế Pha 7 trên video thật | ✅ PASS | 45.02s | 100% Passed |

*\* Lưu ý về `test_phase5.py`: Bộ test này tự tạo 7 video MP4 giả lập dài (tổng cộng hàng trăm khung hình) và phân tích từng khung hình qua mô hình AI. Khi chạy trong chuỗi batch runner có giới hạn ngắt 90 giây thì bị quá thời gian. Khi chạy riêng rẽ với thời gian đo được là 60.12s, toàn bộ 8/8 bài kiểm tra đều đạt chuẩn PASS 100%.*

---

## 7. KIỂM ĐỊNH TÀI NGUYÊN, MÔ HÌNH AI & CƠ SỞ DỮ LIỆU

### 1. Tài nguyên đồ họa (Assets):
- `mask.png`: Tồn tại, kích thước 518x481, chuẩn RGBA 4 kênh (Alpha trong suốt đạt chuẩn).
- `logo.gif`: Tồn tại, kích thước 1080x1080, đọc được đầy đủ frames.
- `logo_channel.png`: Tồn tại, kích thước 714x548, 4 kênh RGBA đạt chuẩn.

### 2. Mô hình AI (Deep Learning Models):
- `yolov8n-pose.pt`: Tồn tại (6.83 MB), PyTorch nạp bình thường.
- `yolov8n-pose.onnx`: Tồn tại (13.31 MB), ONNX Runtime nạp thành công.
- `yolov8n-pose_openvino_model/`: Tồn tại cặp XML/BIN FP32 (13.47 MB), suy luận tốt.
- `yolov8n-pose_int8_openvino_model/`: Tồn tại cặp XML/BIN INT8 (3.91 MB), đã được lượng hóa chuẩn xác, tốc độ suy luận ~42ms/frame trên CPU.

### 3. Cơ sở dữ liệu (SQLite Databases):
- `douyin_users.db`: Đạt kiểm tra `PRAGMA integrity_check = ok`. Gồm 2 bảng `_metadata`, `user_info_web`.
- `pipeline_intelligence.db`: Đạt kiểm tra `PRAGMA integrity_check = ok`. Gồm 4 bảng chuẩn `video_fingerprints`, `ai_quality_telemetry`, `multimodal_features`, `creator_profiles`.

### 4. Công cụ bên ngoài (External CLI Dependencies):
- `ffmpeg.exe`: Đã có trong PATH hệ thống (`ffmpeg-8.1-essentials_build`).
- `ffprobe.exe`: Đã có trong PATH hệ thống.
- `f2` CLI: **CHƯA CÓ TRONG PATH HỆ THỐNG** (Cần khắc phục để cào Douyin).

---

## 8. LỘ TRÌNH VÀ GIẢI PHÁP KHẮC PHỤC TRIỆT ĐỂ (REMEDIATION PLAN)

Dưới đây là bảng phân loại và các bước hành động cụ thể để khắc phục toàn diện dự án:

| Ưu Tiên | Hạng Mục Cần Sửa | Tệp Tin Liên Quan | Giải Pháp Kỹ Thuật |
|:---:|:---|:---|:---|
| **P0 (Khẩn cấp)** | Sửa lỗi unpack dict khiến `tracker.py` crash | `tracker.py` (L161) | Đọc trực tiếp dictionary `q_res['pass']`, `q_res['score']`, `q_res['details']`. |
| **P0 (Khẩn cấp)** | Sửa lỗi âm thanh bị mất (`-an`) | `tracker.py` (L499) | Bỏ cờ `-an`, trích xuất và remux lại audio stream gốc của video vào output. |
| **P0 (Khẩn cấp)** | Sửa lỗi crash console Unicode Windows | `master_run.py`, `douyin_scraper.py`, `config_manager.py` | Thêm `sys.stdout.reconfigure(encoding='utf-8')` vào đầu tệp. |
| **P1 (Quan trọng)** | Tương thích bộ cào Douyin trên Windows | `douyin_scraper.py` | Thay thế việc gọi nhị phân macOS bằng `python -m f2` hoặc subprocess có fallback an toàn. |
| **P1 (Quan trọng)** | Đồng bộ tên thư mục Output trong Docker | `Dockerfile`, `docker-compose.yml` | Chuẩn hóa thống nhất tên thư mục thành `TikTok_Output`. |
| **P2 (Hoàn thiện)** | Sửa key thống kê trong Web Studio | `app.py` (L195) | Đổi `pass_rate_percent` thành `pass_rate_pct`. |
| **P2 (Hoàn thiện)** | Ghi nhận đúng OpenVINO INT8 telemetry | `tracker.py` (L537) | Kiểm tra chuỗi `'openvino' in str(yolo_telemetry.get('engine'))`. |
| **P2 (Dọn dẹp)** | Dọn dẹp rác môi trường ảo macOS | `ai_env/`, `f2_env/` | Xóa hoặc đưa vào `.gitignore`, tạo tài liệu hướng dẫn tạo virtualenv đa nền tảng. |
