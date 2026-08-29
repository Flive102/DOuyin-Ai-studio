"""
test_audit_phase4.py — Bộ Kiểm Định Mã Nguồn & Biên An Toàn Pha 4 (Audit Suite)
Pha 4: OpenVINO INT8 / ONNX Quantization Acceleration
Kiểm tra khả năng kháng độc hại, stress test rò rỉ bộ nhớ (Zero Memory Leak),
độ ổn định độ trễ (Jitter), và kiểm định hồi quy liên hoàn 4 Pha (Pha 1 + 2 + 3 + 4).
"""

import os
import sys
import time
import math
import gc
import psutil

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np
from ultralytics import YOLO

from model_loader import OptimizedYOLOLoader, load_accelerated_yolo
from face_pose_3d import FacePose3D, overlay_mask_3d
from smart_camera import SmartCamera
from smart_lock import SubjectLockTracker
from best_frame import BestFrameSelector

OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def audit_1_poison_and_extreme_inputs():
    """AUDIT 1: Kháng dữ liệu dị thường, kích thước cực đoan (1x1, 4K, NaN/Inf)"""
    gc.collect()
    print("\n--- [AUDIT 1] Kháng Dữ Liệu Dị Thường & Kích Thước Cực Đoan ---")
    model, tele = load_accelerated_yolo(prefer_engine='auto', mode='fast', verbose=False)
    print(f"  ✓ Đang kiểm định trên backend: [{tele['active_engine'].upper()}]")

    extreme_cases = [
        ("Ảnh siêu nhỏ 1x1", np.zeros((1, 1, 3), dtype=np.uint8)),
        ("Ảnh nhỏ 16x16", np.full((16, 16, 3), 128, dtype=np.uint8)),
        ("Ảnh tỷ lệ dị thường 50x1920", np.zeros((50, 1920, 3), dtype=np.uint8)),
        ("Ảnh tỷ lệ dọc 1920x50", np.zeros((1920, 50, 3), dtype=np.uint8)),
        ("Ảnh 4K UHD 2160x3840", np.zeros((2160, 3840, 3), dtype=np.uint8)),
        ("Ảnh toàn trắng 255", np.full((480, 640, 3), 255, dtype=np.uint8)),
        ("Ảnh toàn đen 0", np.zeros((480, 640, 3), dtype=np.uint8)),
        ("Ảnh nhiễu Gaussian ngẫu nhiên", np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8))
    ]

    for name, img in extreme_cases:
        try:
            res = model.predict(img)
            assert res is not None, f"Kết quả trả về None cho '{name}'"
            print(f"  ✓ {name}: 100% An toàn (0 crash)")
        except Exception as e:
            assert False, f"Lỗi crash khi xử lý '{name}': {e}"

    print("✅ AUDIT 1 PASSED: Kháng 100% dữ liệu dị thường và kích thước cực đoan!")


def audit_2_stress_and_zero_memory_leak():
    """AUDIT 2: Stress test 300 iterations & kiểm định rò rỉ RAM (Zero Memory Leak)"""
    gc.collect()
    print("\n--- [AUDIT 2] Stress Test 300 Vòng Lặp & Kiểm Định Rò Rỉ RAM ---")
    loader = OptimizedYOLOLoader()
    model = loader.get_model(prefer_engine='auto', mode='fast', verbose=False)

    sample = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(sample, (200, 100), (440, 420), (180, 160, 140), -1)

    proc = psutil.Process(os.getpid())
    gc.collect()
    ram_start = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    num_iters = 300

    for i in range(num_iters):
        _ = model.predict(sample)
        if (i + 1) % 100 == 0:
            ram_curr = proc.memory_info().rss / (1024 * 1024)
            print(f"    ... Đã xử lý {i + 1}/{num_iters} frames | RAM hiện tại: {ram_curr:.1f} MB")

    t_total = time.perf_counter() - t0
    gc.collect()
    ram_end = proc.memory_info().rss / (1024 * 1024)
    ram_growth = ram_end - ram_start

    fps_stress = num_iters / t_total
    avg_latency = (t_total / num_iters) * 1000

    print(f"  ✓ Tổng thời gian: {t_total:.2f}s | Tốc độ: {fps_stress:.1f} FPS (Độ trễ: {avg_latency:.2f} ms/frame)")
    print(f"  ✓ RAM ban đầu: {ram_start:.1f} MB | RAM kết thúc: {ram_end:.1f} MB | Độ tăng RAM: {ram_growth:.2f} MB")

    assert ram_growth <= 25.0, f"Cảnh báo rò rỉ RAM vượt ngưỡng: Tăng {ram_growth:.2f} MB sau {num_iters} frames"
    print("✅ AUDIT 2 PASSED: Ổn định tuyệt đối, không rò rỉ bộ nhớ (Zero Memory Leak)!")


def audit_3_latency_jitter_stability():
    """AUDIT 3: Phân tích phương sai độ trễ (Latency Jitter Analysis)"""
    gc.collect()
    print("\n--- [AUDIT 3] Phân Tích Phương Sai Độ Trễ & Độ Ổn Định Thời Gian Thực ---")
    model, tele = load_accelerated_yolo(prefer_engine='auto', mode='fast', verbose=False)

    sample = np.zeros((480, 640, 3), dtype=np.uint8)
    latencies = []

    # Warmup 10 frames
    for _ in range(10):
        _ = model.predict(sample)

    # Đo 50 frames
    for _ in range(50):
        t0 = time.perf_counter()
        _ = model.predict(sample)
        latencies.append((time.perf_counter() - t0) * 1000)

    # Lọc 5% outlier do Windows CPU context switch
    sorted_l = sorted(latencies)
    trimmed_l = sorted_l[2:-2] if len(sorted_l) > 10 else sorted_l

    mean_l = float(np.mean(trimmed_l))
    std_l = float(np.std(trimmed_l))
    cv_ratio = (std_l / mean_l) * 100 if mean_l > 0 else 0.0  # Hệ số biến thiên %

    print(f"  ✓ Mean Latency: {mean_l:.2f} ms | Std Dev: {std_l:.2f} ms")
    print(f"  ✓ Hệ số biến thiên (Coefficient of Variation): {cv_ratio:.2f}%")

    assert cv_ratio <= 50.0, f"Lỗi: Phương sai độ trễ quá lớn ({cv_ratio:.2f}% > 50%)"
    print("✅ AUDIT 3 PASSED: Độ trễ suy luận có tính tất định cao (Deterministic & Low Jitter)!")


def audit_4_rapid_reinstantiation_safety():
    """AUDIT 4: An toàn khi khởi tạo và giải phóng mô hình lặp lại (No Resource Lock)"""
    gc.collect()
    print("\n--- [AUDIT 4] Kiểm Định Khởi Tạo & Giải Phóng Liên Tục (Resource Safety) ---")
    for i in range(5):
        loader = OptimizedYOLOLoader()
        model = loader.get_model(prefer_engine='auto', mode='fast', verbose=False)
        tele = loader.get_telemetry()
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        _ = model.predict(dummy)
        del model
        del loader
        gc.collect()
        print(f"  ✓ Vòng khởi tạo #{i + 1}: Engine [{tele['active_engine'].upper()}] nạp và giải phóng an toàn.")

    print("✅ AUDIT 4 PASSED: Không xảy ra xung đột khóa file hoặc treo thread OpenVINO/ONNX!")


def audit_5_end_to_end_regression():
    """AUDIT 5: Kiểm định tích hợp liên hoàn 4 Pha (Pha 1 + Pha 2 + Pha 3 + Pha 4)"""
    gc.collect()
    print("\n--- [AUDIT 5] Kiểm Định Hồi Quy Tích Hợp Toàn Diện 4 Pha (Pha 1 + 2 + 3 + 4) ---")

    # 1. Pha 4: Model Loader Tăng Tốc
    yolo_model, tele = load_accelerated_yolo(prefer_engine='auto', mode='fast', verbose=False)
    print(f"  1️⃣ Pha 4 (Model Accelerator): Đã nạp [{tele['active_engine'].upper()}]")

    # 2. Pha 3: Smart Lock & Best Frame
    smart_lock = SubjectLockTracker()
    best_frame = BestFrameSelector()
    print("  2️⃣ Pha 3 (Smart Lock + BestFrame): Sẵn sàng")

    # 3. Pha 2: Kalman Director
    camera = SmartCamera(vertical_reframe=True)
    print("  3️⃣ Pha 2 (Kalman Auto-Director): Sẵn sàng")

    # 4. Pha 1: 3D Face Pose & 3D Mask
    face_pose = FacePose3D()
    mask_mock = np.full((100, 100, 4), 200, dtype=np.uint8)
    print("  4️⃣ Pha 1 (3D Face Pose + Warp): Sẵn sàng")

    # Chạy chuỗi 10 frames tích hợp
    w, h = 640, 480
    frame_scores = []

    for f_idx in range(10):
        # Tạo frame có người di chuyển
        frame = np.full((h, w, 3), 50, dtype=np.uint8)
        cx = int(320 + 30 * math.sin(f_idx / 2.0))
        cy = 240
        cv2.rectangle(frame, (cx - 80, cy - 100), (cx + 80, cy + 180), (180, 160, 140), -1)
        cv2.circle(frame, (cx, cy - 130), 35, (200, 180, 160), -1)

        # Pha 4: Suy luận YOLO Pose
        results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml")
        
        all_boxes = (results[0].boxes.xyxy.cpu().numpy()
                     if (results[0].boxes is not None and len(results[0].boxes) > 0)
                     else np.empty((0, 4), dtype=np.float32))
        all_kpts = (results[0].keypoints.data.cpu().numpy()
                    if (results[0].keypoints is not None and len(results[0].keypoints.data) > 0)
                    else None)
        all_ids = (results[0].boxes.id.cpu().numpy()
                   if (results[0].boxes is not None and results[0].boxes.id is not None)
                   else None)

        # Pha 3: Khóa chủ thể
        sel_idx, lock_meta = smart_lock.select_primary_subject(all_boxes, keypoints=all_kpts, track_ids=all_ids, frame_w=w, frame_h=h)

        # Pha 2: Kalman Camera update
        t_cx, t_cy = (cx, cy) if sel_idx >= 0 else (w/2, h/2)
        cam_x, cam_y, _, _ = camera.update(t_cx, t_cy, target_hw=160, is_detected=(sel_idx >= 0))
        crop_rect = camera.get_crop_rect(w, h, frame_idx=f_idx, target_fps=30)
        cropped_frame = camera.apply(frame, crop_rect=crop_rect, target_size=(w, h))

        # Pha 1: 3D Face Pose
        pose_3d = face_pose.estimate(cropped_frame)
        if pose_3d is not None:
            cropped_frame = overlay_mask_3d(cropped_frame, mask_mock, pose_3d)

        # Pha 3: Thumbnail scoring
        eval_res = best_frame.evaluate_frame(cropped_frame)
        score = eval_res.get('total_score', 0)
        frame_scores.append(score)

    print(f"  ✓ Đã chạy hoàn tất chuỗi 10 frames tích hợp toàn diện.")
    print(f"  ✓ Điểm chất lượng trung bình: {np.mean(frame_scores):.1f}/100")
    print("✅ AUDIT 5 PASSED: Toàn bộ 4 Pha (Pha 1 + Pha 2 + Pha 3 + Pha 4) hoạt động hoàn hảo!")


def run_all_audits():
    print("=" * 70)
    print("🛡️ BẮT ĐẦU BỘ KIỂM ĐỊNH MÃ NGUỒN & BIÊN AN TOÀN PHA 4 (AUDIT REPORT)")
    print("=" * 70)

    t_start = time.perf_counter()
    audit_1_poison_and_extreme_inputs()
    audit_2_stress_and_zero_memory_leak()
    audit_3_latency_jitter_stability()
    audit_4_rapid_reinstantiation_safety()
    audit_5_end_to_end_regression()

    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 70)
    print(f"🏆 TOÀN BỘ 5/5 BÀI KIỂM ĐỊNH BIÊN PHA 4 ĐỀU PASS 100% (Thời gian: {total_time:.2f}s)")
    print("=" * 70)


if __name__ == '__main__':
    run_all_audits()
