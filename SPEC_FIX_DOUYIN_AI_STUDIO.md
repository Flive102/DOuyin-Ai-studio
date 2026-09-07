# 🛠️ ĐẶC TẢ KỸ THUẬT: KHẮC PHỤC LỖI HỆ THỐNG — DOUYIN AI STUDIO

**Đối tượng đọc:** Coding Agent (Claude Code / Copilot Agent / bất kỳ agent thực thi code nào)
**Nguồn dữ liệu gốc:** `DANH_SACH_TONG_HOP_LOI_DU_AN.md` (báo cáo quét 41 file Python, 23 test suites, Windows 11 / Python 3.11)
**Mục tiêu:** Đưa dây chuyền thực thi chính (`master_run.py` → `douyin_scraper.py` → `tracker.py` → `app.py`) từ trạng thái **KHÔNG CHẠY ĐƯỢC** trên Windows sang **CHẠY ỔN ĐỊNH END-TO-END**, đồng thời chủ động rà soát các lỗi cùng loại (lỗi tiềm ẩn) chưa được liệt kê tường minh trong báo cáo.

---

## 0. NGUYÊN TẮC BẤT BIẾN (ĐỌC TRƯỚC KHI SỬA)

1. **Không được sửa logic thuật toán** trong các file lõi đã đạt 100% assertion qua 23 test suite: `face_pose_3d.py`, `smart_camera.py`, `smart_lock.py`, `fast_inference.py`, `pose_fx.py`, `beat_sync.py`, `video_quality_gate.py`, `model_loader.py`, `video_db.py`. Các file này **chỉ được sửa khi chính xác là nơi phát sinh lỗi tiềm ẩn ở Phần 2** (ví dụ: format telemetry key) — không refactor lại thuật toán.
2. **Lỗi nằm ở lớp tích hợp (integration layer)**, không nằm ở lõi AI — ưu tiên sửa `tracker.py`, `master_run.py`, `douyin_scraper.py`, `app.py`, `Dockerfile`, `docker-compose.yml`, `config_manager.py`.
3. **Mọi thay đổi phải giữ nguyên 23/23 test suite PASS.** Chạy lại toàn bộ test trước và sau khi sửa, so sánh kết quả.
4. **Ưu tiên sửa theo đúng thứ tự P0 → P1 → P2.** Không nhảy cóc sang P1 khi P0 chưa xanh.
5. Với mỗi lỗi, sau khi sửa phải viết **1 dòng log/commit message** mô tả: file, dòng, nguyên nhân, cách sửa — để phục vụ audit trail.

---

## 1. NHÓM P0 — LỖI KHẨN CẤP (CHẶN TOÀN BỘ PIPELINE)

### 🔴 P0-1: `tracker.py` crash vì unpack sai kiểu dữ liệu trả về
- **File / dòng:** `tracker.py:161`
- **Vấn đề:** `q_decision, q_score, q_details = quality_gate.evaluate(video_file)` cố unpack 1 `dict` 6 khóa thành 3 biến → `ValueError: too many values to unpack`.
- **Yêu cầu sửa:**
  ```python
  q_res = quality_gate.evaluate(video_file)
  if not q_res['pass']:
      print(f"   ⛔ [Pha 5] Video không đạt chuẩn AI Quality Gate ({q_res['score']:.1f}/100): {q_res.get('reasons', [])}. Bỏ qua!")
      return
  q_score = q_res['score']
  q_details = q_res['details']
  print(f"   ✅ [Pha 5] AI Quality Gate: PASS (Điểm: {q_score:.1f}/100)")
  ```
- **Tiêu chí chấp nhận:** Chạy `tracker.py` trên 1 video hợp lệ và 1 video không đạt chuẩn — không crash ở cả hai trường hợp.

### 🔴 P0-2: Video thành phẩm bị câm tiếng do cờ FFmpeg `-an`
- **File / dòng:** `tracker.py:499`
- **Vấn đề:** Lệnh FFmpeg dùng `-an` (loại bỏ hoàn toàn track âm thanh), trong khi Pha 7 được xây riêng để phân tích và đồng bộ âm thanh — mâu thuẫn trực tiếp với mục tiêu sản phẩm.
- **Yêu cầu sửa:** Bỏ `-an`, remux lại audio stream gốc (hoặc audio đã qua xử lý tốc độ nếu áp dụng speed-ramping) vào video output. Dùng `-map 0:a` (hoặc audio đã xử lý) song song với `-map [outv]`, đảm bảo audio codec tương thích (`aac`).
- **Tiêu chí chấp nhận:** File video xuất ra tại `TikTok_Output/` (hoặc thư mục output đã chuẩn hóa ở P1-2) có audio track, tổng thời lượng audio khớp video sau speed-ramping.

### 🔴 P0-3: `UnicodeEncodeError` khiến `master_run.py` crash ngay khi khởi động trên Windows
- **File / dòng:** `master_run.py` (hàm `log()`, dòng ~17, kích hoạt tại dòng 40)
- **Vấn đề:** stdout mặc định Windows là `cp1252`/`cp437`, không encode được ký tự tiếng Việt có dấu.
- **Yêu cầu sửa:** Thêm vào đầu file (trước mọi lệnh `print` có ký tự Unicode):
  ```python
  import sys
  if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
      try:
          sys.stdout.reconfigure(encoding='utf-8', errors='replace')
          sys.stderr.reconfigure(encoding='utf-8', errors='replace')
      except Exception:
          pass
  ```
- **Tiêu chí chấp nhận:** Chạy `python master_run.py` trên `cmd.exe` mặc định của Windows 11 không phát sinh `UnicodeEncodeError`.

---

## 2. NHÓM P1 — LỖI QUAN TRỌNG (CHẶN TÍNH NĂNG CHÍNH TRÊN WINDOWS)

### ⚠️ P1-1: `douyin_scraper.py` không thể cào video trên Windows
- **File / dòng:** `douyin_scraper.py:21, 169`
- **3 vấn đề gộp:**
  1. `F2_PATH` trỏ tới binary shell Unix đóng gói từ macOS (`f2_env/bin/f2`), không chạy được trên `cmd.exe`.
  2. Thư viện `f2` chưa được cài trong môi trường Python hiện tại.
  3. `os.system(cmd)` dùng dấu nháy đơn `'...'` quanh URL — trên Windows, nháy đơn không được hiểu là ký tự quote, khiến URL bị truyền sai.
- **Yêu cầu sửa:**
  - Không phụ thuộc vào binary đóng gói sẵn theo OS. Gọi qua module Python: `[sys.executable, '-m', 'f2.cli.cli_commands', 'dy', '-u', url, '-M', 'post', '-p', INPUT_DIR, '-o', str(current_depth)] + cookie_args`.
  - Thay `os.system(cmd)` bằng `subprocess.run([...])` truyền **list tham số**, không nối chuỗi — tránh toàn bộ vấn đề quoting shell khác nhau giữa OS.
  - Thêm kiểm tra `shutil.which` / `importlib.util.find_spec('f2')` trước khi gọi, báo lỗi rõ ràng nếu thiếu dependency thay vì để `cmd.exe` báo "not recognized".
- **Tiêu chí chấp nhận:** Cào thành công 1 video Douyin thật trên máy Windows sau khi `pip install f2`.

### ⚠️ P1-2: Đồng bộ tên thư mục output giữa code, Dockerfile và docker-compose
- **File liên quan:** `tracker.py:28` (`OUTPUT_DIR = 'TikTok_Output'`), `Dockerfile:38` (tạo `2_Output_Finished`), `docker-compose.yml:14,30` (mount `2_Output_Finished`)
- **Yêu cầu sửa:** Chọn **một** tên chuẩn duy nhất (khuyến nghị giữ `TikTok_Output` vì đã có trong code chính) và cập nhật đồng bộ ở cả 3 nơi. Tốt hơn: đưa tên thư mục vào `pipeline_config.yaml` và cho cả `tracker.py`, `Dockerfile`, `docker-compose.yml` đọc từ 1 nguồn duy nhất (build-arg hoặc env var) để tránh lệch nhau lần nữa trong tương lai.
- **Tiêu chí chấp nhận:** Chạy `docker-compose up`, xử lý 1 video, video thành phẩm xuất hiện đúng trong thư mục mount trên host.

---

## 3. NHÓM P2 — HOÀN THIỆN (KHÔNG CHẶN CHẠY NHƯNG SAI DỮ LIỆU/THÔNG TIN)

### 🟡 P2-1: Telemetry OpenVINO INT8 ghi sai vào SQLite (false negative)
- **File / dòng:** `tracker.py:537`
- **Vấn đề:** So sánh chính xác `== 'openvino'` trong khi `model_loader.py` trả về `'openvino_int8'` → luôn ghi nhận `0` (không tăng tốc), sai lệch báo cáo thống kê.
- **Yêu cầu sửa:** `'openvino_acceleration_used': 1 if 'openvino' in str(yolo_telemetry.get('engine', '')) else 0`.
- **Tiêu chí chấp nhận:** Chạy pipeline với model INT8 đã load, kiểm tra bảng `ai_quality_telemetry` ghi giá trị `1`.

### 🟡 P2-2: Sai tên trường dữ liệu khiến Web Studio luôn hiển thị 100%
- **File / dòng:** `app.py:195` (đọc `pass_rate_percent`) vs `video_db.py:471` (`get_overall_summary_stats()` trả về `pass_rate_pct`)
- **Yêu cầu sửa:** Sửa `app.py` đọc đúng key `pass_rate_pct`. **Không đổi tên trong `video_db.py`** (tránh phá vỡ test suite `test_audit_phase7.py` đang PASS dựa trên schema hiện tại).
- **Tiêu chí chấp nhận:** Giao diện Streamlit hiển thị đúng % thực tế, không còn mặc định 100%.

### 🟡 P2-3: Nút "Process Video" trong `app.py` là mô phỏng giả
- **File / dòng:** `app.py:270-281`
- **Vấn đề:** Chỉ gọi `time.sleep()` tăng progress bar ảo, không gọi `process_video()` thật; video hiển thị luôn trỏ cố định vào 1 file test cứng.
- **Yêu cầu sửa:** Nối nút bấm với hàm xử lý thật (`tracker.process_video()` hoặc tương đương), cập nhật progress bar dựa trên tiến trình thực (callback/polling), hiển thị video output vừa được tạo ra thay vì đường dẫn cứng.
- **Tiêu chí chấp nhận:** Bấm nút, upload 1 video mới → nhận được video output tương ứng, không phải file test cũ.

### 🟡 P2-4: Xóa vĩnh viễn video gốc trước khi xác nhận toàn bộ pipeline thành công
- **File / dòng:** `tracker.py:514` (và logic Pha 7 tại dòng 525-567)
- **Vấn đề:** Video gốc bị xóa ngay sau khi render xong phần hình ảnh, nhưng nếu bước phân tích Pha 7 (DB, thumbnail) phía sau lỗi thì không thể phục hồi để render lại.
- **Yêu cầu sửa:** Chuyển việc dọn dẹp (`os.remove(video_file)`) xuống **sau khi toàn bộ pipeline (kể cả Pha 7) xác nhận thành công**, hoặc di chuyển video gốc vào thư mục `_processed_backup/` thay vì xóa hẳn, dọn định kỳ sau (ví dụ giữ 7 ngày).
- **Tiêu chí chấp nhận:** Giả lập lỗi ở Pha 7 (ví dụ ngắt kết nối DB) → video gốc vẫn còn tồn tại để chạy lại.

### 🟡 P2-5: Rác môi trường ảo macOS trong repo
- **Vị trí:** `ai_env/`, `f2_env/`
- **Yêu cầu sửa:** Xóa khỏi git history nếu đã commit, thêm vào `.gitignore`, viết hướng dẫn tạo venv riêng theo từng OS trong README (`python -m venv .venv` + activate script tương ứng Windows/macOS/Linux).
- **Tiêu chí chấp nhận:** `pytest`/indexer không còn quét qua các thư mục này (giảm thời gian khởi động test).

### 🟡 P2-6: Thiếu script khởi chạy cho Windows
- **File:** `master_run.sh` chỉ chạy Unix (`source .../activate`)
- **Yêu cầu sửa:** Thêm `master_run.bat` hoặc `master_run.ps1` tương đương, kích hoạt venv kiểu Windows (`.venv\Scripts\activate.bat`).

---

## 4. RÀ SOÁT LỖI TIỀM ẨN (AGENT PHẢI TỰ ĐI TÌM, KHÔNG CHỈ SỬA DANH SÁCH TRÊN)

Các lỗi ở Phần 1-3 đều là **triệu chứng của các pattern lặp lại**. Agent cần chủ động grep toàn bộ codebase (41 file) để tìm các vị trí khác mắc cùng pattern, không chỉ sửa đúng dòng đã được chỉ ra:

| # | Pattern cần rà soát | Cách tìm | Vì sao nguy hiểm |
|---|---|---|---|
| 1 | Lời gọi `os.system(...)` khác trong repo | `grep -rn "os.system(" --include=*.py` | Cùng lỗi quoting/cross-platform như `douyin_scraper.py`. Thay hết bằng `subprocess.run([...])` dạng list. |
| 2 | Unpack tuple từ hàm trả `dict` | Tìm mọi chỗ gọi `.evaluate(`, `.process(`, `.analyze(` rồi gán vào nhiều biến bằng dấu phẩy | Cùng lỗi như P0-1 — kiểm tra chữ ký hàm khớp với cách gọi. |
| 3 | Entry-point thiếu UTF-8 stdout guard | Tìm mọi file có `if __name__ == "__main__":` và `print(` chứa tiếng Việt/emoji | `config_manager.py`, `douyin_scraper.py` đã bị nêu tên (LỖI 6) — kiểm tra toàn bộ entry point còn lại, không chỉ 3 file đã liệt kê. |
| 4 | Lệnh FFmpeg khác có khả năng mất audio | `grep -rn "ffmpeg" --include=*.py` rồi kiểm tra từng lệnh có `-an`, thiếu `-map audio`, hoặc không remux audio sau khi đổi tốc độ video | Speed-ramping (đổi tốc độ 0.55x-1.75x) làm lệch đồng bộ audio-video nếu không dùng filter `atempo` tương ứng cho track audio. |
| 5 | `os.remove(...)` không có backup/rollback | Tìm mọi `os.remove(` — đặc biệt trên input gốc/dữ liệu không thể tái tạo | Cùng rủi ro mất dữ liệu như P2-4. |
| 6 | So sánh chuỗi chính xác (`==`) với giá trị có thể có biến thể | Tìm `.get('engine')`, `.get('status')`, `.get('mode')` so sánh bằng `==` | Cùng lỗi như P2-1 — nên dùng `in` hoặc `.startswith()` khi giá trị có thể có hậu tố (`_int8`, `_v2`...). |
| 7 | Tên thư mục/đường dẫn hardcode lặp lại ở nhiều file | `grep -rn "Output" --include=*.py --include=*.yml --include=Dockerfile` | Nguồn gốc lỗi P1-2 — nên có 1 nguồn cấu hình duy nhất (`pipeline_config.yaml`) thay vì hardcode rải rác. |
| 8 | Đường dẫn venv/binary giả định cấu trúc Unix (`bin/`, không có `.exe`) | Tìm `os.path.join(..., 'bin', ...)` | Trên Windows, venv dùng `Scripts/` và cần đuôi `.exe`. Không chỉ `F2_PATH`, kiểm tra mọi chỗ tương tự. |
| 9 | `open(...)` đọc/ghi text không chỉ định `encoding='utf-8'` | `grep -rn "open(" --include=*.py \| grep -v encoding` | Trên Windows, `open()` mặc định dùng encoding hệ thống (không phải UTF-8) → có thể vỡ khi đọc file config/log có tiếng Việt. |
| 10 | Kết nối SQLite dùng chéo giữa các thread | Kiểm tra `video_db.py` — tài liệu dự án tuyên bố "Thread-Local Connection Pooling"; xác minh implementation thực tế có đúng theo mỗi thread một connection riêng hay đang share connection (rủi ro `sqlite3.ProgrammingError` hoặc lock WAL). | Ảnh hưởng trực tiếp độ ổn định khi xử lý nhiều video song song. |
| 11 | Timeout CI quá chặt so với thời gian test thực tế | `test_phase5.py` mất 60.12s khi chạy riêng nhưng bị cắt ở ngưỡng 90s khi chạy trong batch runner | Cân nhắc tăng timeout batch runner hoặc tách `test_phase5.py` thành job CI riêng để tránh false-negative trong CI. |

---

## 5. QUY TRÌNH XÁC NHẬN SAU KHI SỬA (VERIFICATION CHECKLIST)

Agent **không được báo cáo hoàn thành** nếu chưa xác nhận đủ các mục sau:

1. ☐ Chạy lại toàn bộ **23 test suite** hiện có — phải giữ nguyên 23/23 PASS (baseline không được thụt lùi).
2. ☐ Chạy **end-to-end** `master_run.py` trên Windows 11 thật (không chỉ WSL/Linux giả lập) với ít nhất 1 video đầu vào thật, xác nhận:
   - Không có `UnicodeEncodeError` ở bất kỳ bước nào.
   - Video output có **âm thanh**, đồng bộ đúng với speed-ramping.
   - Bảng `ai_quality_telemetry` ghi đúng `openvino_acceleration_used = 1` khi dùng model INT8.
3. ☐ Chạy `docker-compose up` từ đầu, xác nhận video thành phẩm xuất hiện đúng thư mục mount trên host machine.
4. ☐ Mở `app.py` (Streamlit), xác nhận: (a) % pass rate hiển thị đúng số liệu thật từ DB, (b) nút "Process Video" chạy pipeline thật, không phải mock.
5. ☐ Cào thử 1 video Douyin thật trên Windows qua `douyin_scraper.py` sau khi cài `f2` — xác nhận tải được video, không lỗi quoting URL.
6. ☐ Báo cáo lại **danh sách các lỗi tiềm ẩn mới phát hiện** (nếu có) từ quá trình rà soát ở Mục 4, kèm file/dòng cụ thể — kể cả khi chưa kịp sửa, để đưa vào vòng fix tiếp theo.

---

## 6. PHẠM VI KHÔNG ĐƯỢC ĐỘNG TỚI (OUT OF SCOPE)

- Không thay đổi công thức/tham số thuật toán trong Kalman Filter, STFT/Spectral Flux, PnP, pHash — các phần này đã được xác nhận đúng về mặt toán học và đã pass test.
- Không đổi schema bảng SQLite hiện có (`video_fingerprints`, `ai_quality_telemetry`, `multimodal_features`, `creator_profiles`) — chỉ sửa cách các module khác *đọc* dữ liệu từ đó.
- Không tối ưu lại tốc độ inference (FPS, INT8 quantization) trong đợt fix này — đây là đợt vá lỗi ổn định (stability patch), không phải performance tuning.
