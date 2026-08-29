"""
test_phase6_video.py — Trực Quan Hóa & Đánh Giá Thực Nghiệm Trên Video Thật (Pha 6)
AI Pose-Triggered Visual Effects Engine on Real Douyin Choreography Video

Chức năng:
1. Đọc video vũ đạo thực tế từ 1_Input_Raw (hoặc tạo video giả lập chất lượng cao nếu không có).
2. Tích hợp Lõi FastPoseEngine INT8 (Pha 4) + Smart Lock (Pha 3) để bắt trúng keypoints nhân vật chính.
3. Kích hoạt PoseEffects (Pha 6) để nhận diện đỉnh động tác và render Flash / Glow / Zoom mượt mà.
4. Xuất video thành phẩm với giao diện Telemetry HUD chuyên nghiệp:
   - Thanh hiển thị năng lượng động lực học (Energy Bar & Waveform).
   - Huy hiệu trạng thái: TRACKING / PEAK TRIGGERED / COOLDOWN.
   - Huy hiệu hiệu ứng đang kích hoạt: ⚡ FLASH / 🌟 GLOW / 💥 ZOOM PUNCH.
   - Khung xương Skeleton Keypoints thời gian thực.
5. Lưu kết quả tại test_results/test_phase6_pose_fx_output.mp4.
"""

import os
import sys
import time
import math
from typing import Dict, List, Optional, Tuple, Any

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

from pose_fx import PoseEffects
from model_loader import OptimizedYOLOLoader, load_accelerated_yolo
from smart_lock import SubjectLockTracker

OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "test_phase6_pose_fx_output.mp4")


def find_sample_video() -> Optional[str]:
    """Tìm video mẫu trong thư mục 1_Input_Raw."""
    input_dir = "1_Input_Raw"
    if os.path.exists(input_dir):
        for f in os.listdir(input_dir):
            if f.endswith('.mp4') and not f.startswith(('temp_', 'FINAL_')):
                full_path = os.path.join(input_dir, f)
                if os.path.getsize(full_path) > 1000:
                    return full_path
    return None


def draw_hud(
    frame: np.ndarray,
    meta: Dict[str, Any],
    energy_history: List[float],
    frame_idx: int,
    total_frames: int,
    fps: float
) -> np.ndarray:
    """
    Vẽ bảng điều khiển Telemetry HUD sắc nét lên góc màn hình video.
    """
    hud_frame = frame.copy()
    h, w = frame.shape[:2]

    # 1. Khung mờ nền HUD trên cùng (Top Banner)
    banner_h = 85
    overlay = hud_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.75, hud_frame, 0.25, 0, hud_frame)

    # Tiêu đề HUD
    cv2.putText(
        hud_frame,
        "AI POSE-TRIGGERED VISUAL EFFECTS | PHA 6",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Tiến độ & FPS
    progress_str = f"Frame: {frame_idx}/{total_frames} | Speed: {fps:.1f} FPS"
    cv2.putText(
        hud_frame,
        progress_str,
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA
    )

    # 2. Trạng thái & Huy hiệu Hiệu Ứng (Right Top)
    status = "PEAK DETECTED" if meta.get('is_peak') else ("COOLDOWN" if meta.get('cooldown', 0) > 0 else "TRACKING")
    status_color = (0, 0, 255) if meta.get('is_peak') else ((0, 165, 255) if meta.get('cooldown', 0) > 0 else (0, 255, 0))

    cv2.rectangle(hud_frame, (w - 260, 12), (w - 20, 42), (40, 40, 40), -1)
    cv2.rectangle(hud_frame, (w - 260, 12), (w - 20, 42), status_color, 2)
    cv2.putText(
        hud_frame,
        f"STATUS: {status}",
        (w - 250, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA
    )

    active_fx = meta.get('active_fx')
    if active_fx:
        fx_text = f"FX: {active_fx.upper()} (Decay: {meta.get('decay_ratio', 0)*100:.0f}%)"
        cv2.rectangle(hud_frame, (w - 260, 50), (w - 20, 78), (180, 50, 100), -1)
        cv2.putText(
            hud_frame,
            fx_text,
            (w - 250, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # 3. Đồ thị thanh năng lượng (Energy Bar & Waveform)
    bar_w = 260
    bar_h = 16
    bar_x = 20
    bar_y = h - 50

    cur_energy = meta.get('energy', 0.0)
    avg_energy = meta.get('avg_energy', 1.0)
    ratio = cur_energy / avg_energy if avg_energy > 0 else 1.0

    # Nền thanh năng lượng
    overlay_bottom = hud_frame.copy()
    cv2.rectangle(overlay_bottom, (10, h - 80), (320, h - 15), (20, 20, 25), -1)
    cv2.addWeighted(overlay_bottom, 0.75, hud_frame, 0.25, 0, hud_frame)

    cv2.rectangle(hud_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    fill_ratio = min(1.0, cur_energy / 200.0)
    fill_w = int(bar_w * fill_ratio)
    fill_color = (0, 0, 255) if meta.get('is_peak') else (0, 220, 255)
    if fill_w > 0:
        cv2.rectangle(hud_frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)

    cv2.rectangle(hud_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

    label_energy = f"Energy: {cur_energy:.1f} (Ratio: {ratio:.2f}x)"
    cv2.putText(
        hud_frame,
        label_energy,
        (bar_x, bar_y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return hud_frame


def draw_skeleton(frame: np.ndarray, keypoints: Optional[np.ndarray]) -> np.ndarray:
    """Vẽ skeleton keypoints mờ nhẹ để kiểm chứng vị trí khớp."""
    if keypoints is None or len(keypoints) < 17:
        return frame

    out = frame.copy()
    kpts = np.asarray(keypoints)

    # Các đoạn nối xương chuẩn COCO
    limbs = [
        (5, 7), (7, 9),      # Tay trái
        (6, 8), (8, 10),     # Tay phải
        (5, 6),              # Vai
        (5, 11), (6, 12),    # Thân
        (11, 12),            # Hông
        (11, 13), (13, 15),  # Chân trái
        (12, 14), (14, 16)   # Chân phải
    ]

    for p1, p2 in limbs:
        if kpts[p1, 2] > 0.4 and kpts[p2, 2] > 0.4:
            pt1 = (int(kpts[p1, 0]), int(kpts[p1, 1]))
            pt2 = (int(kpts[p2, 0]), int(kpts[p2, 1]))
            cv2.line(out, pt1, pt2, (0, 255, 200), 2, cv2.LINE_AA)

    for j in [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]:
        if kpts[j, 2] > 0.4:
            pt = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.circle(out, pt, 4, (255, 200, 0), -1, cv2.LINE_AA)

    return out


def run_video_pipeline():
    print("=" * 70)
    print("🎬 CHẠY THỬ NGHIỆM PHA 6: AI POSE-TRIGGERED VISUAL EFFECTS")
    print("=" * 70)

    video_file = find_sample_video()
    if video_file:
        print(f"📁 Đã tìm thấy video mẫu thực tế: {video_file}")
    else:
        print("⚠️ Không có video trong 1_Input_Raw. Tạo video nhảy giả lập để test...")
        video_file = os.path.join(OUTPUT_DIR, "synthetic_dance_sample.mp4")
        _create_synthetic_dance_video(video_file, duration_sec=5.0)

    cap = cv2.VideoCapture(video_file)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps_in <= 0 or math.isnan(fps_in): fps_in = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"🎥 Thông số video: {w}x{h} @ {fps_in:.1f} FPS (Tổng số frame: {total_frames})")

    # Khởi tạo mô hình AI
    print("🧠 Nạp Lõi FastPoseEngine INT8 & SmartLock...")
    yolo_model, telemetry = load_accelerated_yolo(prefer_engine='auto', mode='fast', imgsz=320, verbose=False)
    lock_tracker = SubjectLockTracker()
    pose_fx = PoseEffects(
        energy_window=20,
        energy_multiplier=2.2,
        cooldown_frames=16,
        min_motion_energy=12.0,
        default_flash_intensity=0.30,
        default_glow_intensity=0.40,
        default_zoom_scale=1.16,
        effect_duration_frames=5,
        default_fx_mode='auto'
    )

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps_in, (w, h))

    frame_idx = 0
    energy_history = []
    peaks_info_list = []
    t_start = time.perf_counter()

    _yolo_kpts = None
    _center_pt = (w // 2, h // 2)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1

        # Chạy YOLO mỗi 2 frame để tối ưu tốc độ
        if frame_idx % 2 == 1 or _yolo_kpts is None:
            results = yolo_model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, imgsz=320
            )
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                _all_boxes = results[0].boxes.xyxy.cpu().numpy()
                _all_kpts = (
                    results[0].keypoints.data.cpu().numpy()
                    if results[0].keypoints is not None and len(results[0].keypoints.data) > 0
                    else None
                )
                _all_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else None

                sel_idx, _ = lock_tracker.select_primary_subject(
                    _all_boxes, keypoints=_all_kpts, track_ids=_all_ids, frame_w=w, frame_h=h
                )
                if sel_idx >= 0 and _all_kpts is not None and len(_all_kpts) > sel_idx:
                    _yolo_kpts = _all_kpts[sel_idx]
                    box = _all_boxes[sel_idx]
                    _center_pt = (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))
                else:
                    _yolo_kpts = None
            else:
                _yolo_kpts = None

        # Áp dụng Kỹ Xảo PoseEffects (Pha 6)
        fx_frame, meta = pose_fx.process_frame(
            frame,
            keypoints=_yolo_kpts,
            center_pt=_center_pt,
            auto_trigger=True
        )

        if meta.get('is_peak'):
            peaks_info_list.append((frame_idx, meta.get('triggered_fx'), meta.get('energy', 0)))
            print(f"   ⚡ [Frame #{frame_idx:03d}] PEAK DETECTED! -> Kích hoạt '{meta.get('triggered_fx')}' (Energy: {meta.get('energy'):.1f})")

        energy_history.append(meta.get('energy', 0.0))

        # Vẽ Skeleton Keypoints mờ nhẹ
        annotated_frame = draw_skeleton(fx_frame, _yolo_kpts)

        # Vẽ Telemetry HUD
        elapsed_now = max(0.001, time.perf_counter() - t_start)
        cur_fps = frame_idx / elapsed_now
        final_hud_frame = draw_hud(annotated_frame, meta, energy_history, frame_idx, total_frames, cur_fps)

        writer.write(final_hud_frame)

        if frame_idx % 30 == 0:
            print(f"   📊 Đang render: {frame_idx}/{total_frames} frames ({frame_idx/total_frames*100:.1f}%) | {cur_fps:.1f} FPS", end="\r")

    cap.release()
    writer.release()
    total_elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    print(f"✅ RENDER VIDEO THÀNH PHẨM PHA 6 THÀNH CÔNG!")
    print(f"   💾 Tệp xuất: {OUTPUT_VIDEO}")
    print(f"   ⏱️ Tổng thời gian: {total_elapsed:.2f}s (Tốc độ render: {total_frames/total_elapsed:.1f} FPS)")
    print(f"   🎯 Tổng số đỉnh vũ đạo bắt được: {len(peaks_info_list)} đỉnh")
    print(f"   📊 Thống kê hiệu ứng: {pose_fx.telemetry['effects_triggered']}")
    print("=" * 70)


def _create_synthetic_dance_video(out_path: str, duration_sec: float = 5.0, fps: float = 30.0):
    """Tạo video vũ đạo giả lập nếu máy không có sẵn video trong 1_Input_Raw."""
    h, w = 1280, 720
    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    for i in range(total_frames):
        frame = np.full((h, w, 3), 45, dtype=np.uint8)

        # Vẽ nền phòng tập
        cv2.rectangle(frame, (0, int(h * 0.7)), (w, h), (30, 30, 35), -1)

        # Nhân vật di chuyển
        offset_y = -100 if (40 <= i <= 48 or 90 <= i <= 98) else int(15 * math.sin(i / 4.0))
        cx = w // 2 + int(40 * math.sin(i / 10.0))
        cy = h // 2 + offset_y

        # Đầu
        cv2.circle(frame, (cx, cy - 180), 55, (220, 190, 170), -1)
        # Thân
        cv2.rectangle(frame, (cx - 70, cy - 120), (cx + 70, cy + 120), (180, 80, 100), -1)
        # Chân
        cv2.rectangle(frame, (cx - 60, cy + 120), (cx - 20, cy + 320), (50, 50, 70), -1)
        cv2.rectangle(frame, (cx + 20, cy + 120), (cx + 60, cy + 320), (50, 50, 70), -1)

        # Tay vung mạnh lúc nhảy
        if 40 <= i <= 48 or 90 <= i <= 98:
            cv2.line(frame, (cx - 70, cy - 100), (cx - 150, cy - 250), (220, 190, 170), 22)
            cv2.line(frame, (cx + 70, cy - 100), (cx + 150, cy - 250), (220, 190, 170), 22)
        else:
            cv2.line(frame, (cx - 70, cy - 100), (cx - 120, cy), (220, 190, 170), 22)
            cv2.line(frame, (cx + 70, cy - 100), (cx + 120, cy), (220, 190, 170), 22)

        writer.write(frame)

    writer.release()


if __name__ == '__main__':
    run_video_pipeline()
