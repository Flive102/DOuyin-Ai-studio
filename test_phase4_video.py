"""
test_phase4_video.py — Benchmark & Trực Quan Hóa Pha 4 Trên Video Thực Tế
Pha 4: OpenVINO / ONNX Quantization Acceleration
Chạy kiểm định toàn diện trên video thật, so sánh tốc độ xử lý và xuất video kèm HUD Telemetry.
"""

import os
import sys
import time
import math
import glob

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

from model_loader import OptimizedYOLOLoader, load_accelerated_yolo
from face_pose_3d import FacePose3D, overlay_mask_3d
from smart_camera import SmartCamera
from smart_lock import SubjectLockTracker
from best_frame import BestFrameSelector

INPUT_DIR = "1_Input_Raw"
OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def find_sample_video():
    videos = glob.glob(os.path.join(INPUT_DIR, "*.mp4"))
    videos = [v for v in videos if not os.path.basename(v).startswith(('temp_', 'FINAL_'))]
    if videos:
        return videos[0]
    return None


def run_video_benchmark(max_frames=150):
    print("=" * 70)
    print("🎬 KHỞI ĐỘNG BENCHMARK PHA 4 TRÊN VIDEO THỰC TẾ (REAL-WORLD VIDEO)")
    print("=" * 70)

    video_path = find_sample_video()
    if not video_path:
        print("⚠️ Không tìm thấy video trong 1_Input_Raw/. Đang tạo video mẫu 100 frames...")
        video_path = os.path.join(OUTPUT_DIR, "synthetic_sample_video.mp4")
        w, h = 1080, 1920
        writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
        for i in range(100):
            frame = np.full((h, w, 3), 30, dtype=np.uint8)
            cx = int(w / 2 + 150 * math.sin(i / 10.0))
            cy = int(h / 2 + 50 * math.cos(i / 10.0))
            cv2.rectangle(frame, (cx - 150, cy - 300), (cx + 150, cy + 400), (180, 150, 140), -1)
            cv2.circle(frame, (cx, cy - 380), 80, (200, 180, 160), -1)
            writer.write(frame)
        writer.release()

    print(f"▶️ Video đầu vào: {os.path.basename(video_path)}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_to_process = min(total_frames, max_frames)

    # Khởi tạo toàn bộ pipeline
    loader = OptimizedYOLOLoader(default_imgsz=320)
    model = loader.get_model(prefer_engine='auto', warmup=True, verbose=True)
    tele = loader.get_telemetry()

    face_pose = FacePose3D()
    camera = SmartCamera(vertical_reframe=True)
    smart_lock = SubjectLockTracker()
    best_frame = BestFrameSelector()

    mask_path = "mask.png"
    mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED) if os.path.exists(mask_path) else None

    out_video_path = os.path.join(OUTPUT_DIR, "test_phase4_video_output.mp4")
    out = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))

    yolo_latencies = []
    total_latencies = []
    frame_count = 0

    print(f"\n⚡ Đang xử lý {frames_to_process} frames trên backend [{tele['active_engine'].upper()}]...")

    t_bench_start = time.perf_counter()

    while frame_count < frames_to_process:
        ret, frame = cap.read()
        if not ret:
            break

        t_f0 = time.perf_counter()

        # 1. AI Inference (YOLO Pose)
        t_y0 = time.perf_counter()
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, imgsz=320)
        dt_yolo = (time.perf_counter() - t_y0) * 1000
        yolo_latencies.append(dt_yolo)

        all_boxes = results[0].boxes.xyxy.cpu().numpy() if results[0].boxes is not None else np.array([])
        all_kpts = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None and len(results[0].keypoints.data) > 0 else None
        all_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else None

        # 2. Smart Lock
        sel_idx, lock_meta = smart_lock.select_primary_subject(all_boxes, keypoints=all_kpts, track_ids=all_ids, frame_w=w, frame_h=h)

        # 3. Kalman Camera
        target_found = (sel_idx >= 0)
        if target_found:
            bx1, by1, bx2, by2 = all_boxes[sel_idx]
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            hw = (bx2 - bx1) * 0.8
        else:
            cx, cy, hw = w / 2, h / 2, 0

        s_cx, s_cy, _, _ = camera.update(cx, cy, target_hw=hw, is_detected=target_found)
        crop_rect = camera.get_crop_rect(w, h, frame_idx=frame_count, target_fps=30)
        out_img = camera.apply(frame, crop_rect=crop_rect, target_size=(w, h))

        # 4. 3D Mask
        if mask_img is not None:
            pose_3d = face_pose.estimate(out_img)
            if pose_3d is not None:
                out_img = overlay_mask_3d(out_img, mask_img, pose_3d)

        # 5. Vẽ HUD Telemetry Pha 4
        fps_live = 1000.0 / dt_yolo if dt_yolo > 0 else 0
        hud_text1 = f"PHA 4 ACCELERATION: [{tele['active_engine'].upper()}]"
        hud_text2 = f"YOLO Latency: {dt_yolo:.1f}ms ({fps_live:.1f} FPS) | Warmup: {tele['warmup_latency_ms']:.0f}ms"
        hud_text3 = f"Subject Lock: ID {smart_lock.locked_track_id} | Confidence: {lock_meta.get('best_score', 0):.2f}"

        cv2.putText(out_img, hud_text1, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out_img, hud_text1, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 255, 100), 2, cv2.LINE_AA)

        cv2.putText(out_img, hud_text2, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out_img, hud_text2, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 50), 2, cv2.LINE_AA)

        cv2.putText(out_img, hud_text3, (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out_img, hud_text3, (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 1, cv2.LINE_AA)

        out.write(out_img)

        dt_total = (time.perf_counter() - t_f0) * 1000
        total_latencies.append(dt_total)

        frame_count += 1
        if frame_count % 20 == 0 or frame_count == frames_to_process:
            print(f"   📉 Tiến độ: {int((frame_count / frames_to_process) * 100)}% ({frame_count}/{frames_to_process} frames) | YOLO: {dt_yolo:.1f}ms", end="\r")

    cap.release()
    out.release()

    total_bench_time = time.perf_counter() - t_bench_start
    avg_yolo_ms = np.mean(yolo_latencies)
    p95_yolo_ms = np.percentile(yolo_latencies, 95)
    yolo_fps = 1000.0 / avg_yolo_ms

    avg_total_ms = np.mean(total_latencies)
    total_fps = 1000.0 / avg_total_ms

    print("\n\n" + "=" * 70)
    print("📊 BÁO CÁO ĐO LƯỜNG PHA 4 TRÊN VIDEO THỰC TẾ (BENCHMARK SUMMARY)")
    print("=" * 70)
    print(f"▶️ Tổng frames đã xử lý:             {frame_count} frames")
    print(f"⚡ Backend AI đang chạy:             [{tele['active_engine'].upper()}] ({'Tăng tốc Intel AVX' if tele['active_engine'] == 'openvino' else 'ONNX Runtime'})")
    print(f"⏱️ Độ trễ riêng YOLO Inference:      {avg_yolo_ms:.2f} ms / frame (Tương đương: {yolo_fps:.1f} FPS ⭐)")
    print(f"🛡️ Độ trễ phân vị P95 Inference:     {p95_yolo_ms:.2f} ms")
    print(f"🚀 Tốc độ toàn bộ Pipeline:          {avg_total_ms:.2f} ms / frame ({total_fps:.1f} FPS tổng thể)")
    print(f"💾 Video thành phẩm có Telemetry:    {out_video_path}")
    print("=" * 70)


if __name__ == '__main__':
    run_video_benchmark(max_frames=100)
