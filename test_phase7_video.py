"""
test_phase7_video.py — Trực Quan Hóa & Thực Nghiệm Video Thực Tế Đa Phương Thức (Pha 7)
AI Multimodal Beat-Sync, Speed Ramping HUD & Feature Store Integration Benchmark

Chức năng:
1. Nạp video thực tế từ 1_Input_Raw kèm luồng âm thanh gốc.
2. Trích xuất âm thanh, phân tích phổ âm Spectral Flux, tính BPM và mốc Beat Drops.
3. Chạy Accelerated YOLOv8 + PoseEffects nhận diện vũ đạo và ghép nối đa phương thức.
4. Sinh đường cong tốc độ điện ảnh và tính toán chỉ số Virality Retention Score.
5. Tự động lưu toàn bộ dữ liệu telemetry vào SQLite Feature Store (pipeline_intelligence.db).
6. Render video thành phẩm có giao diện Multimodal HUD:
   - Sóng âm thanh thời gian thực (Audio Waveform Oscilloscope).
   - Vạch chỉ báo Beat Drop & Trạng thái Speed Ramping (0.55x Slow-mo -> 1.75x Snap).
   - Đồng hồ đo điểm Virality Retention Score.
   - Vùng nhận diện 3s Viral Hook Teaser.
   - Chỉ báo trạng thái Feature Store WAL.
"""

import os
import sys
import time
import math
import glob
from typing import Dict, List, Optional, Tuple, Any

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

from model_loader import load_accelerated_yolo
from smart_lock import SubjectLockTracker
from pose_fx import PoseEffects
from beat_sync import AudioBeatSync
from video_db import VideoFeatureStore
from video_quality_gate import VideoQualityGate

OUTPUT_DIR = "test_results"
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_DIR, "test_phase7_multimodal_output.mp4")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def draw_multimodal_hud(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    fps: float,
    current_speed: float,
    bpm: float,
    virality_score: float,
    hook_start: float,
    hook_end: float,
    is_beat: bool,
    is_pose_peak: bool,
    audio_slice: Optional[np.ndarray] = None
) -> np.ndarray:
    """Vẽ giao diện Telemetry HUD Đa Phương Thức chuẩn điện ảnh."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cur_time = frame_idx / fps

    # 1. Bảng Dashboard Trên Cùng (Top Panel)
    panel_h = 100
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (12, 16, 25), -1)

    # 2. Bảng Dashboard Dưới Cùng (Bottom Panel - Sóng âm thanh)
    bottom_h = 110
    cv2.rectangle(overlay, (0, h - bottom_h), (w, h), (12, 16, 25), -1)

    # Hòa trộn alpha làm mượt panel
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # ------------------ THÔNG SỐ TOP PANEL ------------------
    cv2.putText(frame, "AI MULTIMODAL BEAT-SYNC & VIRAL RETENTION ENGINE", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2, cv2.LINE_AA)

    speed_text = f"SPEED: {current_speed:.2f}x"
    if current_speed > 1.3:
        speed_color = (0, 70, 255)  # Cam/Đỏ (Fast Drop)
        speed_tag = " [FAST DROP SNAP!]"
    elif current_speed < 0.85:
        speed_color = (255, 180, 0)  # Xanh dương (Slow-mo)
        speed_tag = " [SLOW-MO EASING]"
    else:
        speed_color = (100, 255, 100) # Xanh lá (Normal)
        speed_tag = " [NORMAL]"

    cv2.putText(frame, speed_text + speed_tag, (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, speed_color, 2, cv2.LINE_AA)

    cv2.putText(frame, f"TEMPO: {bpm:.1f} BPM", (15, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    # Điểm Virality Score
    v_badge = "S-TIER VIRAL" if virality_score >= 85 else "A-TIER HIGH"
    cv2.putText(frame, f"VIRALITY: {virality_score:.1f}/100", (w - 240, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"RANK: {v_badge}", (w - 240, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 150), 1, cv2.LINE_AA)
    cv2.putText(frame, "SQLITE WAL: SYNCED", (w - 240, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 255), 1, cv2.LINE_AA)

    # ------------------ THÔNG SỐ BOTTOM PANEL ------------------
    is_in_hook = (hook_start <= cur_time <= hook_end)
    if is_in_hook:
        hook_color = (0, 255, 255)
        hook_str = f"🎣 3S VIRAL HOOK ACTIVE [{hook_start:.1f}s - {hook_end:.1f}s]"
    else:
        hook_color = (150, 150, 150)
        hook_str = f"🎣 3S VIRAL HOOK AT [{hook_start:.1f}s - {hook_end:.1f}s]"

    cv2.putText(frame, hook_str, (15, h - bottom_h + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, hook_color, 1, cv2.LINE_AA)

    if is_beat:
        cv2.circle(frame, (w - 120, h - bottom_h + 20), 8, (0, 0, 255), -1)
        cv2.putText(frame, "BEAT!", (w - 105, h - bottom_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 2, cv2.LINE_AA)
    if is_pose_peak:
        cv2.circle(frame, (w - 50, h - bottom_h + 20), 8, (0, 255, 0), -1)
        cv2.putText(frame, "POSE", (w - 38, h - bottom_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 2, cv2.LINE_AA)

    # Sóng âm thanh
    wave_y = h - 45
    wave_w = w - 40
    wave_h = 35

    cv2.line(frame, (20, wave_y), (20 + wave_w, wave_y), (60, 60, 80), 1)

    if audio_slice is not None and len(audio_slice) > 10:
        num_points = min(120, len(audio_slice))
        step = max(1, len(audio_slice) // num_points)
        pts = []
        for i in range(num_points):
            val = float(audio_slice[i * step]) if i * step < len(audio_slice) else 0.0
            px = int(20 + (i / num_points) * wave_w)
            py = int(wave_y - val * wave_h * 1.5)
            py = int(np.clip(py, h - bottom_h + 35, h - 10))
            pts.append((px, py))

        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], (0, 230, 255), 2, cv2.LINE_AA)

    # Thanh tiến trình video
    progress_ratio = frame_idx / total_frames if total_frames > 0 else 0.0
    bar_x = int(20 + progress_ratio * wave_w)
    cv2.circle(frame, (bar_x, wave_y), 5, (0, 70, 255), -1)

    return frame


def run_phase7_video_benchmark():
    print("=" * 75)
    print("🎬 BẮT ĐẦU BENCHMARK VIDEO THỰC TẾ PHA 7: AI MULTIMODAL BEAT-SYNC")
    print("   FastPoseEngine INT8 + PoseEffects + AudioBeatSync + Feature Store DB")
    print("=" * 75)

    # 1. Tìm video mẫu trong 1_Input_Raw
    raw_videos = glob.glob("1_Input_Raw/*.mp4")
    if not raw_videos:
        print("❌ Không tìm thấy video nào trong thư mục 1_Input_Raw!")
        return

    video_path = raw_videos[0]
    print(f"▶️ Video mục tiêu: {os.path.basename(video_path)}")

    # 2. Khởi tạo toàn bộ các hệ thống AI
    print("\n🧠 Đang khởi tạo các lõi AI...")
    yolo_model, telemetry = load_accelerated_yolo(prefer_engine='auto', mode='fast', imgsz=320, verbose=False)
    lock_tracker = SubjectLockTracker()
    pose_fx = PoseEffects(energy_multiplier=2.2, cooldown_frames=16)
    beat_sync = AudioBeatSync(slowmo_factor=0.55, fastdrop_factor=1.75)
    feature_store = VideoFeatureStore(db_path="pipeline_intelligence.db")
    quality_gate = VideoQualityGate(prefer_engine='auto')

    # 3. Phân tích AI Quality Gate (Pha 5)
    print("\n🔍 [Pha 5] Đang kiểm định chất lượng video...")
    quality_result = quality_gate.evaluate(video_path)
    print(f"  ✓ Quyết định: {'✅ PASS' if quality_result['pass'] else '❌ REJECT'} (Điểm: {quality_result['score']}/100)")

    # 4. Trích xuất âm thanh & Phân tích Beats (Pha 7 Audio DSP)
    print("\n🎵 [Pha 7] Đang trích xuất & phân tích phổ âm thanh STFT...")
    t_a0 = time.perf_counter()
    audio_data, sr = beat_sync.extract_audio_from_video(video_path)
    audio_analysis = beat_sync.analyze_audio_beats(audio_data, sr=sr)
    t_audio_ms = (time.perf_counter() - t_a0) * 1000.0

    bpm = audio_analysis['bpm']
    beat_times = audio_analysis['beat_times']
    onset_times = audio_analysis['onset_times']
    duration = audio_analysis['duration']
    print(f"  ✓ Thời gian phân tích âm thanh: {t_audio_ms:.2f} ms")
    print(f"  ✓ Nhịp độ âm nhạc (BPM):         {bpm:.1f} BPM (Phát hiện: {len(onset_times)} onsets)")

    # 5. Quét qua video trích xuất Pose Peaks
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n💃 [Pha 6] Đang phân tích động lực học vũ đạo ({total_frames} frames)...")
    pose_peak_times = []
    frame_idx = 0
    _yolo_kpts = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        if frame_idx % 2 == 1 or _yolo_kpts is None:
            results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, imgsz=320)
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                _all_boxes = results[0].boxes.xyxy.cpu().numpy()
                _all_kpts = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None and len(results[0].keypoints.data) > 0 else None
                _all_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else None

                sel_idx, _ = lock_tracker.select_primary_subject(_all_boxes, keypoints=_all_kpts, track_ids=_all_ids, frame_w=w, frame_h=h)
                if sel_idx >= 0 and _all_kpts is not None and len(_all_kpts) > sel_idx:
                    _yolo_kpts = _all_kpts[sel_idx]

        is_peak, energy, avg_e = pose_fx.detect_peak(_yolo_kpts)
        if is_peak:
            pose_peak_times.append(round(frame_idx / fps, 3))

    cap.release()
    print(f"  ✓ Bắt được {len(pose_peak_times)} đỉnh năng lượng vũ đạo!")

    # 6. Ghép Nối Đa Phương Thức & Sinh Đường Cong Tốc Độ (Multimodal Fusion)
    print("\n⚡ [Pha 7] Đang ghép nối đa phương thức (Audio Beats + Pose Peaks)...")
    alignment = beat_sync.align_multimodal_beats_and_poses(
        beat_times=beat_times,
        pose_peak_times=pose_peak_times,
        duration=duration
    )
    sync_ratio = alignment['sync_ratio']
    speed_curve = beat_sync.generate_speed_curve(
        alignment['matched_events'], total_frames, fps
    )

    # 7. Trích xuất đoạn 3s Viral Hook & Tính Virality Score
    hook_start, hook_end, hook_energy = beat_sync.extract_viral_hook_window(
        onset_times, pose_peak_times, total_duration=duration, window_sec=3.0
    )
    virality_score = beat_sync.calculate_virality_score(
        quality_score=quality_result['score'],
        sync_ratio=sync_ratio,
        hook_energy=hook_energy,
        bpm=bpm
    )

    print(f"  ✓ Tỉ lệ ăn khớp nhịp (Beat-Sync Ratio): {sync_ratio * 100:.1f}%")
    print(f"  ✓ Đoạn 3s Viral Hook triệu view:       {hook_start:.1f}s -> {hook_end:.1f}s (Hook Energy: {hook_energy})")
    print(f"  🔥 Điểm Virality Retention Score:       {virality_score:.1f} / 100 (Hạng: {'S-TIER' if virality_score>=85 else 'A-TIER'})")

    # 8. Lưu Telemetry vào SQLite Feature Store
    print("\n💾 [Pha 7] Đang đồng bộ hóa vào SQLite Video Feature Store...")
    video_id = feature_store.register_video(video_path)
    feature_store.save_quality_telemetry(video_id, quality_result)
    feature_store.save_multimodal_features(video_id, {
        'bpm': bpm,
        'onset_count': len(onset_times),
        'dance_peaks_count': len(pose_peak_times),
        'virality_score': virality_score,
        'hook_start_sec': hook_start,
        'hook_end_sec': hook_end,
        'hook_energy': hook_energy,
        'dominant_fx': 'flash',
        'best_thumb_idx': int(hook_start * fps),
        'beat_sync_ratio': sync_ratio
    })
    feature_store.get_or_create_creator_profile("douyin_dancer_01", channel_name="Douyin Pro Dancer")
    feature_store.update_creator_stats("douyin_dancer_01", quality_result['score'], virality_score)
    print(f"  ✓ Đã ghi nhận Video ID: {video_id} vào pipeline_intelligence.db (Zero-Leak WAL Mode)")

    # 9. Render Video Thành Phẩm Có Multimodal HUD
    print(f"\n🎬 Đang render video thành phẩm có Multimodal HUD -> {OUTPUT_VIDEO_PATH}...")
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (w, h))

    pose_fx.reset()
    lock_tracker.reset()

    samples_per_frame = int(len(audio_data) / total_frames) if (total_frames > 0 and len(audio_data) > 0) else 0

    frame_idx = 0
    t_render_start = time.perf_counter()
    _yolo_kpts = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        cur_t = frame_idx / fps
        cur_speed = float(speed_curve[frame_idx - 1]) if frame_idx - 1 < len(speed_curve) else 1.0

        is_cur_beat = any(abs(cur_t - bt) < (0.6 / fps) for bt in beat_times)
        is_cur_pose = any(abs(cur_t - pt) < (0.6 / fps) for pt in pose_peak_times)

        a_slice = None
        if samples_per_frame > 0:
            a_start = (frame_idx - 1) * samples_per_frame
            a_slice = audio_data[a_start:a_start + samples_per_frame]

        # Tracking keypoints
        if frame_idx % 2 == 1 or _yolo_kpts is None:
            results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, imgsz=320)
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                _all_boxes = results[0].boxes.xyxy.cpu().numpy()
                _all_kpts = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None and len(results[0].keypoints.data) > 0 else None
                _all_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else None

                sel_idx, _ = lock_tracker.select_primary_subject(_all_boxes, keypoints=_all_kpts, track_ids=_all_ids, frame_w=w, frame_h=h)
                if sel_idx >= 0 and _all_kpts is not None and len(_all_kpts) > sel_idx:
                    _yolo_kpts = _all_kpts[sel_idx]

        # Áp dụng VFX
        frame_fx, fx_meta = pose_fx.process_frame(frame, _yolo_kpts)

        # Vẽ Multimodal Telemetry HUD
        hud_frame = draw_multimodal_hud(
            frame=frame_fx,
            frame_idx=frame_idx,
            total_frames=total_frames,
            fps=fps,
            current_speed=cur_speed,
            bpm=bpm,
            virality_score=virality_score,
            hook_start=hook_start,
            hook_end=hook_end,
            is_beat=is_cur_beat,
            is_pose_peak=is_cur_pose,
            audio_slice=a_slice
        )

        out.write(hud_frame)

    cap.release()
    out.release()

    render_time = time.perf_counter() - t_render_start
    render_fps = total_frames / render_time

    print(f"\n✅ HOÀN TẤT RENDER VIDEO PHA 7:")
    print(f"  ✓ Tổng số khung hình:        {total_frames} frames")
    print(f"  ✓ Tốc độ render trung bình:   {render_fps:.1f} FPS trên CPU")
    print(f"  ✓ Tệp video đầu ra:           {OUTPUT_VIDEO_PATH}")
    print("=" * 75)


if __name__ == '__main__':
    run_phase7_video_benchmark()
