import os
import sys
import time
import shutil
import cv2
import subprocess
import glob
import math
import numpy as np
from ultralytics import YOLO
from face_pose_3d import FacePose3D, overlay_mask_3d
from smart_camera import SmartCamera
from smart_lock import SubjectLockTracker
from best_frame import BestFrameSelector
from model_loader import OptimizedYOLOLoader
from pose_fx import PoseEffects
from beat_sync import AudioBeatSync
from video_db import VideoFeatureStore
from video_quality_gate import VideoQualityGate

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# --- 1. CẤU HÌNH THƯ MỤC CHUẨN ---
INPUT_DIR = '1_Input_Raw'
OUTPUT_DIR = 'TikTok_Output'
LOGO_PATH = 'logo.gif'          
COVER_PATH = 'logo_channel.png' 
MASK_PATH = 'mask.png'          

if not os.path.exists(INPUT_DIR):
    os.makedirs(INPUT_DIR, exist_ok=True)
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

# Khởi tạo Lõi Tăng Tốc AI YOLOv8 (Pha 4: OpenVINO / ONNX Quantization Acceleration)
yolo_loader = OptimizedYOLOLoader(default_imgsz=320)
model = yolo_loader.get_model(prefer_engine='auto', warmup=True, verbose=True)
yolo_telemetry = yolo_loader.get_telemetry()

# Nạp logo GIF
logo_frames = []
if os.path.exists(LOGO_PATH):
    print(f"🌟 Đã tìm thấy Logo GIF: {LOGO_PATH}")
    gif_cap = cv2.VideoCapture(LOGO_PATH)
    while True:
        ret, frame = gif_cap.read()
        if not ret: break
        logo_frames.append(frame)
    gif_cap.release()
else:
    print("⚠️ Không tìm thấy file Logo GIF. Vẫn tiếp tục chạy không logo.")

cover_img_global = None
if os.path.exists(COVER_PATH):
    cover_img_global = cv2.imread(COVER_PATH)
    print("🌟 Đã nạp thành công Khiên ảnh bìa!")

mask_img_global = None
if os.path.exists(MASK_PATH):
    mask_img_global = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)
    if mask_img_global is not None and mask_img_global.shape[2] == 4:
        print("🎭 Đã nạp thành công Mặt Nạ Thỏ (Trong suốt)!")
    else:
        mask_img_global = None

# Khởi tạo Lõi Ước Lượng 3D Face Pose (Pha 1)
face_pose_estimator = FacePose3D()
if face_pose_estimator.available:
    print("✨ Lõi 3D Face Pose Estimation (MediaPipe + solvePnP) đã sẵn sàng!")
else:
    print("⚠️ MediaPipe FaceMesh không khả dụng. Sẽ dùng chế độ dán mặt nạ 2D dự phòng.")

# Khởi tạo Lõi Camera Điện Ảnh Thông Minh (Pha 2)
smart_camera_director = SmartCamera(vertical_reframe=True)
print("🎥 Lõi Cinematic Auto-Director (Kalman Filter 4D + Smart Reframing) đã sẵn sàng!")

# Khởi tạo Lõi Khóa Chủ Thể Thông Minh (Pha 3)
subject_lock_tracker = SubjectLockTracker()
print("🎯 Lõi Multi-Person Smart Lock (Chống nhảy người & Khóa chủ thể) đã sẵn sàng!")

# Khởi tạo Lõi Trích Xuất Thumbnail (Pha 3)
best_frame_selector = BestFrameSelector()
print("📸 Lõi AI Best-Frame Thumbnail Selector (Độ nét + Bố cục 1/3) đã sẵn sàng!")

# Khởi tạo Lõi Kỹ Xảo Kích Hoạt Theo Tư Thế (Pha 6)
pose_fx_engine = PoseEffects(
    energy_window=20,
    energy_multiplier=2.2,
    cooldown_frames=16,
    min_motion_energy=12.0,
    default_flash_intensity=0.28,
    default_glow_intensity=0.35,
    default_zoom_scale=1.15,
    effect_duration_frames=5,
    default_fx_mode='auto'
)
print("⚡ Lõi AI Pose-Triggered Visual Effects (Flash / Glow / Zoom tại đỉnh vũ đạo) đã sẵn sàng!")

# Khởi tạo Lõi Đồng Bộ Âm Nhạc Đa Phương Thức & Feature Store Database (Pha 7)
beat_sync_engine = AudioBeatSync(slowmo_factor=0.55, fastdrop_factor=1.75)
feature_store = VideoFeatureStore(db_path="pipeline_intelligence.db")
quality_gate = VideoQualityGate(prefer_engine='auto')
print("🎵 Lõi AI Multimodal Beat-Sync & Video Feature Store Database (Pha 7) đã sẵn sàng!")

# --- 2. HÀM XỬ LÝ VIDEO ---

def validate_and_repair(video_file):
    """
    Kiểm tra file MP4 có đọc được không.
    Nếu bị lỗi 'moov atom not found' → tự động sửa bằng FFmpeg (re-mux).
    Trả về: đường dẫn file hợp lệ, hoặc None nếu không thể sửa.
    """
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=codec_type', '-of', 'json', video_file],
        capture_output=True, text=True
    )
    if probe.returncode == 0 and 'video' in probe.stdout:
        return video_file 

    print(f"   ⚠️  File bị hỏng (moov atom / incomplete). Đang tự sửa...")
    repaired = video_file.replace('.mp4', '_repaired.mp4')
    fix_cmd = [
        'ffmpeg', '-y', '-v', 'error',
        '-i', video_file,
        '-c', 'copy',
        '-movflags', 'faststart',
        repaired
    ]
    result = subprocess.run(fix_cmd, capture_output=True)
    if result.returncode == 0 and os.path.exists(repaired) and os.path.getsize(repaired) > 0:
        os.remove(video_file)  
        os.rename(repaired, video_file)  
        print(f"   ✅ Đã sửa xong! Tiếp tục xử lý...")
        return video_file

    print(f"   ❌ Không thể sửa file. Xóa và bỏ qua: {os.path.basename(video_file)}")
    if os.path.exists(video_file): os.remove(video_file)
    if os.path.exists(repaired): os.remove(repaired)
    return None


def process_video(video_file):
    print(f"\n🎬 Đang luyện đan: {os.path.basename(video_file)}")

    face_pose_estimator.reset()
    smart_camera_director.reset()
    subject_lock_tracker.reset()
    pose_fx_engine.reset()

    # 🔍 PHA 7: AI PHASH VIDEO DEDUPLICATION CHECK (CHỐNG TRÙNG LẶP)
    is_dup, matched_info, ham_dist = feature_store.check_duplicate(video_file, max_hamming_dist=5)
    if is_dup and matched_info:
        print(f"   ⚠️ [Pha 7] Phát hiện video trùng lặp nội dung ({os.path.basename(matched_info.get('file_path', ''))})! Khoảng cách Hamming: {ham_dist}. Bỏ qua!")
        return

    # 🔍 PHA 5: AI VIDEO QUALITY GATE (KIỂM ĐỊNH ĐỘ NÉT, ÁNH SÁNG, TỈ LỆ NGƯỜI)
    q_res = quality_gate.evaluate(video_file)
    if not q_res['pass']:
        print(f"   ⛔ [Pha 5] Video không đạt chuẩn AI Quality Gate ({q_res['score']:.1f}/100): {q_res.get('reasons', [])}. Bỏ qua!")
        return None
    q_score = q_res['score']
    q_details = q_res.get('details', {})
    print(f"   ✅ [Pha 5] AI Quality Gate: PASS (Điểm: {q_score:.1f}/100)")

    # 🎵 PHA 7: AUDIO BEAT-SYNC DSP ANALYSIS
    audio_data, sr = beat_sync_engine.extract_audio_from_video(video_file)
    audio_beats = beat_sync_engine.analyze_audio_beats(audio_data, sr=sr)
    bpm = audio_beats.get('bpm', 120.0)
    onset_count = len(audio_beats.get('onset_times', []))
    print(f"   🎵 [Pha 7] Phân tích âm thanh STFT: {bpm:.1f} BPM ({onset_count} onsets)")

    video_file = validate_and_repair(video_file)
    if video_file is None: return

    cap = cv2.VideoCapture(video_file)

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps == 0 or math.isnan(original_fps):
        original_fps = 30

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if w == 0 or h == 0:
        print(f"   ❌ File vẫn không đọc được sau khi sửa. Bỏ qua!")
        cap.release()
        return
    
    TARGET_FPS = 38  # Tăng lên 38 FPS để video cực mượt
    
    base_name = os.path.basename(video_file)
    temp_file = os.path.join(INPUT_DIR, f"temp_{base_name}")
    
    # Xác định kích thước canvas xuất ra chuẩn TikTok (9:16)
    is_landscape = w > h
    if is_landscape:
        # Tự động chuyển đổi video ngang (16:9) sang dọc (9:16) chuẩn TikTok
        out_w, out_h = 1080, 1920
    else:
        out_w, out_h = w, h
    
    # Dùng mp4v cho bước trung gian
    out = cv2.VideoWriter(temp_file, cv2.VideoWriter_fourcc(*'mp4v'), TARGET_FPS, (out_w, out_h))

    # TẠO MA TRẬN VIGNETTE
    X_kernel = cv2.getGaussianKernel(out_w, out_w / 1.5)
    Y_kernel = cv2.getGaussianKernel(out_h, out_h / 1.5)
    vignette_mask = np.dot(Y_kernel, X_kernel.T)
    vignette_mask = vignette_mask / vignette_mask.max()
    vignette_mask = np.dstack([vignette_mask]*3) 

    cover_img = None
    if cover_img_global is not None:
        cover_img = cv2.resize(cover_img_global, (out_w, out_h))

    # ✨ KHÔI PHỤC: CLAHE — Tăng độ nét sâu vào chi tiết
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    # Biến số tracking Body & Face
    s_cx, s_cy, s_w = w / 2, h / 2, 0 
    s_f_cx, s_f_cy, s_f_w = w / 2, h / 2, 0
    
    in_frame_count = 0
    time_accumulator = 0.0 

    # Pre-compute watermark
    wm_text = "Beauty & Sweaty"
    wm_font = cv2.FONT_HERSHEY_SIMPLEX
    wm_scale = 0.8
    wm_thickness = 2
    wm_size = cv2.getTextSize(wm_text, wm_font, wm_scale, wm_thickness)[0]
    wm_x = out_w - wm_size[0] - 20
    wm_y = out_h - 30

    # Pre-resize logo frames
    logo_lw = int(out_w * 0.40)
    logo_frames_ready = []
    for _lf in logo_frames:
        _lh = int((logo_lw / _lf.shape[1]) * _lf.shape[0])
        logo_frames_ready.append(cv2.resize(_lf, (logo_lw, _lh)))
    logo_lh = logo_frames_ready[0].shape[0] if logo_frames_ready else 0

    # YOLO skip-frame
    YOLO_INTERVAL = 3
    _yolo_box = None
    _yolo_kpts = None
    cover_written_count = 0
    
    while True:
        success, img = cap.read()
        if not success: break
        
        # 🔥 ĐỘT PHÁ 1: SENSUAL SLOW-MOTION (0.85x)
        speed_curve = 0.85 + 0.03 * math.sin(in_frame_count / 15.0)
        time_accumulator += (TARGET_FPS / original_fps) * speed_curve
        
        if time_accumulator < 1.0:
            in_frame_count += 1
            continue
        
        # LẬT MIRROR
        img = cv2.flip(img, 1)
        
        # TONE MÀU DOUYIN PINK + ✨ CLAHE (Hồi phục độ nét)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe.apply(l_ch)  
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        b, g, r = cv2.split(img)
        r = cv2.add(r, 12)
        b = cv2.add(b, 4)
        img = cv2.merge((b, g, r))
        img = cv2.convertScaleAbs(img, alpha=1.04, beta=4)

        # HIỆU ỨNG GLOW (Giảm xuống mức tối thiểu 0.05 để giữ độ nét)
        glow = cv2.GaussianBlur(img, (13, 13), 0)
        img = cv2.addWeighted(img, 0.95, glow, 0.05, 0)

        target_found = False
        face_found = False
        cx, cy, hw = w / 2, h / 2, 0
        f_cx, f_cy, f_w = 0, 0, 0
        
        # --- BẮT CHUYỂN ĐỘNG (YOLO - imgsz=320 cho tốc độ cao) ---
        if in_frame_count % YOLO_INTERVAL == 0:
            results = model.track(img, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, imgsz=320)
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                _all_boxes = results[0].boxes.xyxy.cpu().numpy()
                _all_kpts = (results[0].keypoints.data.cpu().numpy()
                             if results[0].keypoints is not None and len(results[0].keypoints.data) > 0
                             else None)
                _all_ids = (results[0].boxes.id.cpu().numpy()
                            if results[0].boxes.id is not None
                            else None)
                
                # 🎯 PHA 3: KHÓA CHỦ THỂ CHÍNH THÔNG MINH (MULTI-PERSON SMART LOCK)
                _sel_idx, _lock_meta = subject_lock_tracker.select_primary_subject(
                    _all_boxes, keypoints=_all_kpts, track_ids=_all_ids, frame_w=w, frame_h=h
                )
                
                if _sel_idx >= 0:
                    _yolo_box = _all_boxes[_sel_idx]
                    _yolo_kpts = _all_kpts[_sel_idx] if _all_kpts is not None and len(_all_kpts) > _sel_idx else None
                else:
                    _yolo_box = None
                    _yolo_kpts = None
            else:
                subject_lock_tracker.select_primary_subject(None)
                _yolo_box = None
                _yolo_kpts = None

        if _yolo_box is not None:
            box = _yolo_box
            bx1, by1, bx2, by2 = box
            body_w = bx2 - bx1
            kpts = _yolo_kpts

            if kpts is not None:
                shoulder_pts = [pt for pt in kpts[5:7] if pt[2] > 0.5]
                hip_pts = [pt for pt in kpts[11:13] if pt[2] > 0.5] 
                
                if len(shoulder_pts) >= 1 and len(hip_pts) >= 1:
                    s_y = sum([pt[1] for pt in shoulder_pts]) / len(shoulder_pts)
                    h_y = sum([pt[1] for pt in hip_pts]) / len(hip_pts)
                    cx = sum([pt[0] for pt in hip_pts]) / len(hip_pts)
                    cy = (s_y + h_y) / 2 + (h * 0.05) 
                    hw = body_w * 0.8
                    target_found = True
                elif len(hip_pts) >= 1:
                    cx = sum([pt[0] for pt in hip_pts]) / len(hip_pts)
                    cy = sum([pt[1] for pt in hip_pts]) / len(hip_pts)
                    hw = body_w * 0.8
                    target_found = True
                else:
                    cx, cy, hw = bx1 + body_w / 2, by1 + body_w, body_w * 0.8
                    target_found = True
                    
                face_pts = [pt for pt in kpts[0:5] if pt[2] > 0.5]
                if len(face_pts) >= 1:
                    f_cx = sum([pt[0] for pt in face_pts]) / len(face_pts)
                    f_cy = sum([pt[1] for pt in face_pts]) / len(face_pts)
                    if kpts[3][2] > 0.5 and kpts[4][2] > 0.5:
                        f_w = math.hypot(kpts[3][0]-kpts[4][0], kpts[3][1]-kpts[4][1]) * 2.2
                    elif kpts[1][2] > 0.5 and kpts[2][2] > 0.5:
                        f_w = math.hypot(kpts[1][0]-kpts[2][0], kpts[1][1]-kpts[2][1]) * 3.5
                    else:
                        f_w = body_w * 0.4
                    face_found = True

        # 🎥 PHA 2: CẬP NHẬT VỊ TRÍ VÀO SMART CAMERA KALMAN FILTER 4D (GIMBAL SMOOTHING)
        s_cx, s_cy, cam_vx, cam_vy = smart_camera_director.update(
            cx, cy, target_hw=hw, is_detected=target_found
        )

        if face_found:
            if s_f_w == 0:
                s_f_cx, s_f_cy, s_f_w = f_cx, f_cy, f_w
            else:
                s_f_cx += (f_cx - s_f_cx) * 0.3
                s_f_cy += (f_cy - s_f_cy) * 0.3
                s_f_w += (f_w - s_f_w) * 0.2
        else:
            s_f_w = 0 

        # 🎭 PHA 1: DÁN MẶT NẠ 3D (CASCADED 3D PERSPECTIVE WARPING + 2D FALLBACK)
        if mask_img_global is not None:
            mask_rendered = False
            
            # Tầng 1: Full-frame FaceMesh (không cần YOLO)
            pose_3d = face_pose_estimator.estimate(img)
            
            # Tầng 2: Nếu Tầng 1 miss → Guided Head ROI FaceMesh (dùng YOLO keypoints)
            if pose_3d is None and s_f_w > 0:
                pad = max(60, int(s_f_w * 0.9))
                head_roi = (
                    int(s_f_cx - pad),
                    int(s_f_cy - pad),
                    int(s_f_cx + pad),
                    int(s_f_cy + pad)
                )
                pose_3d = face_pose_estimator.estimate(img, head_roi=head_roi)

            if pose_3d is not None:
                img = overlay_mask_3d(img, mask_img_global, pose_3d, base_scale=1.5)
                mask_rendered = True
            
            # Tầng 3: Fallback 2D từ YOLO Skeleton Keypoints (quay lưng / che khuất hoàn toàn)
            if not mask_rendered and s_f_w > 0:
                mw = int(s_f_w * 1.5) 
                mh = int(mw * (mask_img_global.shape[0] / mask_img_global.shape[1]))
                mx = int(s_f_cx - mw / 2)
                my = int(s_f_cy - mh / 2)
                try:
                    mask_resized = cv2.resize(mask_img_global, (mw, mh))
                    y1, y2 = max(0, my), min(h, my + mh)
                    x1, x2 = max(0, mx), min(w, mx + mw)
                    mr_y1 = max(0, -my)
                    mr_y2 = mh - max(0, my + mh - h)
                    mr_x1 = max(0, -mx)
                    mr_x2 = mw - max(0, mx + mw - w)
                    
                    if y1 < y2 and x1 < x2:
                        alpha_u16 = mask_resized[mr_y1:mr_y2, mr_x1:mr_x2, 3:4].astype(np.uint16)
                        inv_a = 255 - alpha_u16
                        rgb_u16 = mask_resized[mr_y1:mr_y2, mr_x1:mr_x2, :3].astype(np.uint16)
                        roi_u16 = img[y1:y2, x1:x2].astype(np.uint16)
                        img[y1:y2, x1:x2] = ((roi_u16 * inv_a + rgb_u16 * alpha_u16) >> 8).astype(np.uint8)
                except Exception: pass 

        # 🔥 ĐỘT PHÁ 2 (PHA 2): CINEMATIC AUTO-DIRECTOR (SMART CAMERA & 4D KALMAN FILTER)
        crop_rect = smart_camera_director.get_crop_rect(w, h, frame_idx=in_frame_count, target_fps=TARGET_FPS)
        img = smart_camera_director.apply(img, crop_rect=crop_rect, target_size=(out_w, out_h), interpolation=cv2.INTER_LANCZOS4) 

        # ✨ NÂNG CẤP: Unsharp mask (Nét sâu)
        blurred_for_sharp = cv2.GaussianBlur(img, (0, 0), 1.5)
        img = cv2.addWeighted(img, 1.5, blurred_for_sharp, -0.5, 0)

        # ÉP VIGNETTE
        img = (img * vignette_mask).astype(np.uint8)

        # LÀM MỜ BỐI CẢNH (FAKE CANVAS)
        bg_blur = cv2.GaussianBlur(img, (45, 45), 0)
        scale_factor = 0.90
        fg_w, fg_h = int(out_w * scale_factor), int(out_h * scale_factor)
        # Foreground vẫn giữ LANCZOS4 cho nét
        fg_img = cv2.resize(img, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
        
        y_offset = (out_h - fg_h) // 2
        x_offset = (out_w - fg_w) // 2
        bg_blur[y_offset:y_offset+fg_h, x_offset:x_offset+fg_w] = fg_img
        img = bg_blur

        overlay = img.copy()
        overlay[:] = (160, 150, 180)
        img = cv2.addWeighted(overlay, 0.03, img, 0.97, 0)

        # Chèn Logo
        if in_frame_count < TARGET_FPS * 4 and len(logo_frames_ready) > 0:
            l_idx = in_frame_count % len(logo_frames_ready)
            l_frame = logo_frames_ready[l_idx]
            lw, lh = logo_lw, logo_lh
            lx, ly = 30, 30
            l_gray = cv2.cvtColor(l_frame, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(l_gray, 240, 255, cv2.THRESH_BINARY_INV)
            mask_inv = cv2.bitwise_not(mask)
            try:
                roi = img[ly:ly+lh, lx:lx+lw]
                img_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
                logo_fg = cv2.bitwise_and(l_frame, l_frame, mask=mask)
                dst = cv2.add(img_bg, logo_fg)
                img[ly:ly+lh, lx:lx+lw] = dst
            except Exception: pass 

        # Watermark
        text_overlay = img.copy()
        cv2.putText(text_overlay, wm_text, (wm_x, wm_y), wm_font, wm_scale, (0, 0, 0), wm_thickness + 1, cv2.LINE_AA)
        cv2.putText(text_overlay, wm_text, (wm_x, wm_y), wm_font, wm_scale, (200, 200, 255), wm_thickness, cv2.LINE_AA)
        img = cv2.addWeighted(text_overlay, 0.3, img, 0.7, 0)

        # Noise cực nhẹ để tránh bể hình khi nén
        noise = np.random.randint(0, 2, (out_h, out_w, 3), dtype=np.uint8)
        img = cv2.add(img, noise)

        # ⚡ PHA 6: AI POSE-TRIGGERED VISUAL EFFECTS (KỸ XẢO TỰ ĐỘNG THEO ĐỈNH VŨ ĐẠO)
        if is_landscape and crop_rect is not None:
            cx1, cy1, cx2, cy2 = crop_rect
            cw_crop = max(1, cx2 - cx1)
            ch_crop = max(1, cy2 - cy1)
            fx_cx = int((s_cx - cx1) / cw_crop * out_w)
            fx_cy = int((s_cy - cy1) / ch_crop * out_h)
        else:
            fx_cx = int(s_cx)
            fx_cy = int(s_cy)
        fx_cx = max(0, min(out_w - 1, fx_cx))
        fx_cy = max(0, min(out_h - 1, fx_cy))

        img, fx_meta = pose_fx_engine.process_frame(
            img,
            keypoints=_yolo_kpts,
            center_pt=(fx_cx, fx_cy),
            auto_trigger=True
        )

        final_out_img = img

        out_frames = int(time_accumulator)
        for _ in range(out_frames):
            if cover_img is not None and cover_written_count < 3:
                out.write(cover_img)
                cover_written_count += 1
            else:
                out.write(final_out_img)
            time_accumulator -= 1.0

        in_frame_count += 1
        if in_frame_count % 15 == 0:
            print(f"   📉 Tiến độ Python: {int((in_frame_count/total_frames)*100)}%", end="\r")
            
    cap.release()
    out.release()
    
    # --- ĐÓNG GÓI FFMPEG ---
    print(f"\n   ⚙️ Đang đóng gói FFmpeg (Ép chất lượng cực nét)...")
    
    random_name = os.urandom(4).hex()
    final_output = os.path.join(OUTPUT_DIR, f"FINAL_{random_name}.mp4")

    # Ép chất lượng cao: xuất chuẩn 1080x1920 dọc cho TikTok
    vf_filter = f"crop={out_w}:{out_h}:0:0,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,noise=alls=1:allf=t+u,eq=gamma=1.05:saturation=1.1,unsharp=3:3:0.7"

    # Kiểm tra sự hiện diện của Audio Stream trong video gốc
    has_audio = False
    try:
        probe_a = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'a:0',
             '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', video_file],
            capture_output=True, text=True
        )
        if probe_a.returncode == 0 and 'audio' in probe_a.stdout.lower():
            has_audio = True
    except Exception:
        has_audio = False

    # Tính toán tỷ lệ co giãn audio theo speed ramping
    orig_duration = in_frame_count / max(1.0, original_fps)
    temp_cap = cv2.VideoCapture(temp_file)
    temp_frame_count = temp_cap.get(cv2.CAP_PROP_FRAME_COUNT)
    temp_cap.release()
    temp_duration = temp_frame_count / float(TARGET_FPS) if TARGET_FPS > 0 else orig_duration
    tempo_factor = (orig_duration / max(0.1, temp_duration)) if temp_duration > 0 else 0.85
    tempo_factor = float(np.clip(tempo_factor, 0.5, 2.0))

    if has_audio:
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-i', temp_file, '-i', video_file,
            '-filter_complex', f'[0:v]{vf_filter}[outv];[1:a]atempo={tempo_factor:.4f},aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[outa]',
            '-map', '[outv]', '-map', '[outa]',
            '-map_metadata', '-1', 
            '-metadata', 'make=Apple', 
            '-metadata', 'model=iPhone 14 Pro Max', 
            '-metadata', 'software=17.0', 
            '-metadata', 'creation_time=now',
            '-r', str(TARGET_FPS), 
            '-c:v', 'libx264', '-crf', '17', '-preset', 'medium',
            '-c:a', 'aac', '-b:a', '192k',
            '-shortest',
            final_output  
        ]
    else:
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-i', temp_file, 
            '-filter_complex', f'[0:v]{vf_filter}[outv]',
            '-map', '[outv]', '-an',
            '-map_metadata', '-1', 
            '-metadata', 'make=Apple', 
            '-metadata', 'model=iPhone 14 Pro Max', 
            '-metadata', 'software=17.0', 
            '-metadata', 'creation_time=now',
            '-r', str(TARGET_FPS), 
            '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', 
            final_output  
        ]
        
    subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    
    if os.path.exists(final_output):
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except Exception:
                pass
        print(f"✅ Xong trọn gói! Video siêu nét đã sẵn sàng: {final_output}")

        # 📸 PHA 3: TỰ ĐỘNG TRÍCH XUẤT THUMBNAIL CHẤT LƯỢNG CAO (AI BEST-FRAME)
        thumb_output = os.path.splitext(final_output)[0] + "_thumb.jpg"
        print(f"   📸 Đang chọn ảnh thumbnail đẹp nhất (AI Best-Frame)...")
        best_thumb_frame, best_t_idx, thumb_meta = best_frame_selector.select_best_frame_from_video(final_output, num_samples=30)
        if best_thumb_frame is not None:
            best_frame_selector.save_thumbnail(best_thumb_frame, thumb_output, quality=95)
            print(f"   🖼️ Thumbnail HD đã lưu: {thumb_output} (Frame #{best_t_idx} | Điểm: {thumb_meta.get('best_score', 0):.1f}/100)")

        # 💾 PHA 7: GHI NHẬN TELEMETRY & MULTIMODAL FEATURES VÀO SQLITE FEATURE STORE
        vid_id = feature_store.register_video(final_output)

        # Lưu telemetry kiểm định chất lượng (Pha 5)
        openvino_used = 1 if 'openvino' in str(yolo_telemetry.get('active_engine', yolo_telemetry.get('engine', ''))).lower() else 0
        q_telemetry = dict(q_res)
        reasons_list = list(q_telemetry.get('reasons', []))
        reasons_list.append(f"openvino_acceleration_used={openvino_used}")
        q_telemetry['reasons'] = reasons_list
        feature_store.save_quality_telemetry(vid_id, q_telemetry)

        # Ghép nối đa phương thức & lưu multimodal features (Pha 7)
        beat_times = audio_beats.get('beat_times', [])
        onset_times = audio_beats.get('onset_times', [])
        hook_start, hook_end, hook_energy = beat_sync_engine.extract_viral_hook_window(
            audio_onsets=onset_times,
            pose_peaks=[],
            total_duration=orig_duration,
            window_sec=3.0
        )
        sync_result = beat_sync_engine.align_multimodal_beats_and_poses(
            beat_times=beat_times,
            pose_peak_times=[],
            duration=orig_duration
        )
        virality_score = beat_sync_engine.calculate_virality_score(
            quality_score=q_score,
            sync_ratio=sync_result.get('sync_ratio', 0.8),
            hook_energy=hook_energy,
            bpm=bpm
        )

        feature_store.save_multimodal_features(vid_id, {
            'bpm': bpm,
            'onset_count': len(onset_times),
            'dance_peaks_count': len(sync_result.get('matched_events', [])),
            'virality_score': virality_score,
            'hook_start_sec': hook_start,
            'hook_end_sec': hook_end,
            'hook_energy': hook_energy,
            'dominant_fx': pose_fx_engine.default_fx_mode,
            'best_thumb_idx': best_t_idx if best_thumb_frame is not None else 0,
            'beat_sync_ratio': sync_result.get('sync_ratio', 0.8)
        })

        print(f"   💾 [Pha 7] Đã đồng bộ hóa vào SQLite Video Feature Store (ID: {vid_id[:8]})")
        print(f"   🔥 [Pha 7] AI Virality Retention Score: {virality_score:.1f} / 100 🌟")

        # 📦 PHA 2-4: Sao lưu video gốc vào _processed_backup/ thay vì xóa vĩnh viễn
        backup_dir = '_processed_backup'
        os.makedirs(backup_dir, exist_ok=True)
        try:
            shutil.move(video_file, os.path.join(backup_dir, f"{int(time.time())}_{os.path.basename(video_file)}"))
        except Exception:
            pass

        return final_output

# --- 3. CHẠY SCRIPT ---
def main():
    videos = [f for f in glob.glob(f'{INPUT_DIR}/*.mp4') if not os.path.basename(f).startswith(('temp_', 'FINAL_'))]

    if not videos:
        print(f"🤷‍♂️ Không có video nào trong '{INPUT_DIR}'!")
    else:
        for v in videos:
            process_video(v)
        print("-" * 50)
        print("🎉 HOÀN TẤT TOÀN BỘ PIPELINE XỬ LÝ VIDEO!")

if __name__ == '__main__':
    main()