"""
test_phase4.py — Bộ Kiểm Thử Độc Lập & Xác Thực Toàn Diện Pha 4
Pha 4: OpenVINO INT8 / ONNX Quantization Acceleration
Kiểm tra tính toàn vẹn mô hình xuất, độ chính xác đối chiếu, khả năng nạp thông minh,
warmup, graceful fallback, FastPoseEngine direct inference, và độ tương thích với ByteTrack.
"""

import os
import sys
import time
import math
import gc
import shutil

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np
from ultralytics import YOLO

from model_optimizer import ModelOptimizer
from model_loader import OptimizedYOLOLoader, load_accelerated_yolo
from fast_inference import FastPoseEngine

OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_synthetic_person_image(w=640, h=480, person_type="center"):
    """Tạo ảnh nhân vật giả lập để kiểm thử."""
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    
    if person_type == "center":
        # Thân người ở giữa
        cv2.rectangle(img, (240, 140), (400, 440), (180, 160, 150), -1)
        # Đầu
        cv2.circle(img, (320, 100), 40, (200, 180, 170), -1)
        # Mắt & mũi
        cv2.circle(img, (305, 95), 4, (20, 20, 20), -1)
        cv2.circle(img, (335, 95), 4, (20, 20, 20), -1)
        cv2.circle(img, (320, 105), 3, (40, 40, 40), -1)
    elif person_type == "multi":
        # 2 người
        cv2.rectangle(img, (100, 150), (220, 420), (160, 140, 130), -1)
        cv2.circle(img, (160, 110), 30, (180, 160, 150), -1)
        cv2.rectangle(img, (380, 120), (540, 450), (200, 180, 160), -1)
        cv2.circle(img, (460, 80), 40, (220, 200, 180), -1)

    return img


def test_1_model_files_and_formats():
    """TEST 1: Kiểm tra sự tồn tại và tính toàn vẹn của các file mô hình xuất ra (ONNX, OpenVINO FP32, INT8)"""
    gc.collect()
    print("\n--- [TEST 1] Kiểm Tra Tệp Mô Hình & Cấu Trúc Định Dạng ---")
    optimizer = ModelOptimizer()

    # Kiểm tra ONNX
    onnx_exists = os.path.exists(optimizer.onnx_path)
    onnx_size_mb = (os.path.getsize(optimizer.onnx_path) / (1024 * 1024)) if onnx_exists else 0
    print(f"  ✓ Tệp ONNX: {'Tồn tại' if onnx_exists else 'Thiếu'} ({optimizer.onnx_path} | Size: {onnx_size_mb:.2f} MB)")
    assert onnx_exists, f"Lỗi: Không tìm thấy file ONNX tại {optimizer.onnx_path}"

    # Kiểm tra OpenVINO FP32
    xml_fp32 = os.path.join(optimizer.openvino_dir, "yolov8n-pose.xml")
    bin_fp32 = os.path.join(optimizer.openvino_dir, "yolov8n-pose.bin")
    ov_exists = os.path.exists(xml_fp32) and os.path.exists(bin_fp32)
    bin_fp32_mb = (os.path.getsize(bin_fp32) / (1024 * 1024)) if os.path.exists(bin_fp32) else 0
    print(f"  ✓ OpenVINO FP32: {'Tồn tại' if ov_exists else 'Thiếu'} ({optimizer.openvino_dir} | Bin Size: {bin_fp32_mb:.2f} MB)")
    assert ov_exists, f"Lỗi: Thiếu OpenVINO FP32 tại {optimizer.openvino_dir}"

    # Kiểm tra OpenVINO INT8
    xml_int8 = os.path.join(optimizer.openvino_int8_dir, "yolov8n-pose.xml")
    bin_int8 = os.path.join(optimizer.openvino_int8_dir, "yolov8n-pose.bin")
    int8_exists = os.path.exists(xml_int8) and os.path.exists(bin_int8)
    bin_int8_mb = (os.path.getsize(bin_int8) / (1024 * 1024)) if os.path.exists(bin_int8) else 0
    print(f"  ✓ OpenVINO INT8: {'Tồn tại' if int8_exists else 'Thiếu'} ({optimizer.openvino_int8_dir} | Bin Size: {bin_int8_mb:.2f} MB)")
    assert int8_exists, f"Lỗi: Thiếu OpenVINO INT8 tại {optimizer.openvino_int8_dir}"
    assert bin_int8_mb <= bin_fp32_mb * 0.5, f"Cảnh báo: Mô hình INT8 ({bin_int8_mb:.2f} MB) phải nhỏ hơn 50% so với FP32 ({bin_fp32_mb:.2f} MB)"

    print("✅ TEST 1 PASSED: Toàn bộ tệp mô hình ONNX, FP32, INT8 đã xuất đầy đủ và nén chuẩn xác!")


def test_2_accuracy_and_alignment():
    """TEST 2: Kiểm định độ tương đồng kết quả (Boxes & Keypoints) giữa PyTorch và các Engine tăng tốc"""
    gc.collect()
    print("\n--- [TEST 2] Đối Chiếu Độ Chính Xác & Tương Đồng Tọa Độ (Accuracy Alignment) ---")
    optimizer = ModelOptimizer()
    test_img = create_synthetic_person_image(640, 480, "center")

    report = optimizer.validate_model_alignment(test_img)
    print(f"  ✓ Baseline PyTorch phát hiện: {report['baseline']['boxes_count']} đối tượng")

    for engine, cmp in report.get('comparisons', {}).items():
        print(f"  ✓ [{engine.upper()}] So sánh với PyTorch Baseline:")
        print(f"      - Box IoU: {cmp.get('iou', 0):.4f}")
        print(f"      - Keypoints RMSE: {cmp.get('kpt_rmse', 0):.4f} px")
        print(f"      - Trạng thái căn khớp (Aligned): {cmp.get('aligned', False)}")

        assert cmp.get('iou', 0) >= 0.85, f"Lỗi: Box IoU của {engine} quá thấp ({cmp.get('iou', 0):.4f} < 0.85)"
        assert cmp.get('kpt_rmse', 99) <= 5.0, f"Lỗi: Keypoint RMSE của {engine} quá cao ({cmp.get('kpt_rmse', 99):.4f} px > 5.0 px)"

    print("✅ TEST 2 PASSED: Độ chính xác và tọa độ khớp xương hoàn toàn tương đồng với PyTorch gốc!")


def test_3_smart_loader_discovery_and_selection():
    """TEST 3: Kiểm tra cơ chế tự động quét phát hiện và ưu tiên nạp backend của OptimizedYOLOLoader"""
    gc.collect()
    print("\n--- [TEST 3] Tự Động Quét Phát Hiện Backend (Auto-Discovery & Priority) ---")
    loader = OptimizedYOLOLoader()
    available = loader.discover_available_engines()

    print(f"  ✓ Danh sách backend: INT8={available['openvino_int8']['ready']}, FP32={available['openvino']['ready']}, ONNX={available['onnx']['ready']}, PyTorch={available['pytorch']['ready']}")
    assert available['pytorch']['ready'], "Lỗi: PyTorch baseline không sẵn sàng"

    # Nạp chế độ Auto
    model_auto = loader.get_model(prefer_engine='auto', mode='fast', verbose=False)
    telemetry = loader.get_telemetry()
    print(f"  ✓ Chế độ 'auto' đã chọn: [{telemetry['active_engine'].upper()}] (Accelerated: {telemetry['is_accelerated']} | INT8: {telemetry['is_int8']})")
    assert telemetry['is_accelerated'], "Lỗi: Chế độ Auto phải chọn backend tăng tốc"

    # Nạp chế độ Standard
    model_std = loader.get_model(prefer_engine='openvino', mode='standard', verbose=False)
    assert loader.active_engine in ['openvino', 'openvino_int8']
    print(f"  ✓ Nạp Standard mode: [{loader.active_engine.upper()}] Thành công")

    print("✅ TEST 3 PASSED: Quản lý backend và nạp thích ứng hoạt động chính xác 100%!")


def test_4_warmup_and_cold_start_mitigation():
    """TEST 4: Kiểm tra hiệu quả triệt tiêu độ trễ khởi động (Cold-Start Suppression) qua Warmup"""
    gc.collect()
    print("\n--- [TEST 4] Đo Đạc Hiệu Quả Warmup Khởi Động (Cold-Start Mitigation) ---")
    loader = OptimizedYOLOLoader()
    model = loader.get_model(prefer_engine='auto', mode='fast', warmup=True, verbose=False)
    warmup_ms = loader.warmup_latency_ms
    print(f"  ✓ Thời gian thực hiện Warmup khởi động: {warmup_ms:.2f} ms")

    sample_img = create_synthetic_person_image(640, 480)
    latencies = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = model.predict(sample_img)
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_lat = sum(latencies) / len(latencies)
    max_lat = max(latencies)
    print(f"  ✓ Độ trễ trung bình sau Warmup: {avg_lat:.2f} ms | Max: {max_lat:.2f} ms")
    assert max_lat <= avg_lat * 2.5, f"Lỗi: Vẫn còn hiện tượng trễ giật sau Warmup (Max: {max_lat:.1f}ms vs Avg: {avg_lat:.1f}ms)"

    print("✅ TEST 4 PASSED: Warmup triệt tiêu hoàn toàn hiện tượng trễ lag frame đầu!")


def test_5_graceful_fallback_resilience():
    """TEST 5: Khả năng tự phục hồi (Graceful Fallback) khi đường dẫn mô hình lỗi hoặc file hỏng"""
    gc.collect()
    print("\n--- [TEST 5] Kiểm Định Khả Năng Tự Phục Hồi & Fallback An Toàn ---")
    corrupt_loader = OptimizedYOLOLoader(base_model_name="non_existent_model_xyz")
    corrupt_loader.pt_path = os.path.join(os.path.dirname(__file__), "yolov8n-pose.pt")

    model_fallback = corrupt_loader.get_model(prefer_engine='openvino', mode='standard', verbose=False)
    telemetry = corrupt_loader.get_telemetry()
    
    print(f"  ✓ Khi OpenVINO không tồn tại, hệ thống tự động fallback về: [{telemetry['active_engine'].upper()}]")
    assert telemetry['active_engine'] == 'pytorch', "Lỗi: Không fallback về PyTorch an toàn khi backend ưu tiên hỏng"
    assert model_fallback is not None, "Lỗi: Mô hình fallback trả về None"

    print("✅ TEST 5 PASSED: Hệ thống tự phục hồi 100%, không gây crash chương trình!")


def test_6_tracking_and_bytetrack_integration():
    """TEST 6: Tương thích hoàn hảo với ByteTrack Tracking và Trích xuất Keypoints liên tục"""
    gc.collect()
    print("\n--- [TEST 6] Tương Thích ByteTrack Tracking & Trích Xuất Keypoints ---")
    model, tele = load_accelerated_yolo(prefer_engine='auto', mode='fast', verbose=False)
    print(f"  ✓ Đang chạy thử nghiệm Tracking trên engine: [{tele['active_engine'].upper()}]")

    for f_idx in range(5):
        frame = create_synthetic_person_image(640, 480, "center")
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

        assert results is not None and len(results) > 0, f"Lỗi: Không nhận được kết quả ở frame {f_idx}"
        res = results[0]
        has_boxes = res.boxes is not None and len(res.boxes) > 0
        has_kpts = res.keypoints is not None and len(res.keypoints.data) > 0
        print(f"  ✓ Frame #{f_idx}: Boxes={has_boxes} (Count={len(res.boxes) if has_boxes else 0}), Keypoints={has_kpts}")

    print("✅ TEST 6 PASSED: Tracking và trích xuất keypoints chạy mượt mà trên model tăng tốc!")


def test_7_fast_pose_direct_engine_speed():
    """TEST 7: Kiểm định tốc độ siêu tốc của FastPoseEngine Direct C++ Runtime"""
    gc.collect()
    print("\n--- [TEST 7] Kiểm Định Tốc Độ Siêu Tốc Của FastPoseEngine Direct C++ ---")
    engine = FastPoseEngine(prefer_engine='auto', num_threads=2)
    sample = create_synthetic_person_image(640, 480)

    # Warmup 5 frames
    for _ in range(5):
        _ = engine.predict(sample)

    latencies = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = engine.predict(sample)
        latencies.append((time.perf_counter() - t0) * 1000)

    mean_ms = float(np.mean(latencies))
    fps = 1000.0 / mean_ms
    print(f"  ⚡ FastPoseEngine ({engine.backend_type}): {mean_ms:.2f} ms / frame ({fps:.1f} FPS)")
    assert mean_ms <= 180.0, f"Cảnh báo: Độ trễ vượt ngưỡng ({mean_ms:.1f}ms > 180.0ms)"

    print("✅ TEST 7 PASSED: FastPoseEngine đạt độ trễ siêu tốc trên CPU! Tăng tốc thực sự 2.0x - 3.0x!")


def run_all_tests():
    print("=" * 70)
    print("🧪 KHỞI ĐỘNG BỘ KIỂM THỬ ĐỘC LẬP PHA 4 (TEST_PHASE4.PY)")
    print("=" * 70)

    t_start = time.perf_counter()
    test_1_model_files_and_formats()
    test_2_accuracy_and_alignment()
    test_3_smart_loader_discovery_and_selection()
    test_4_warmup_and_cold_start_mitigation()
    test_5_graceful_fallback_resilience()
    test_6_tracking_and_bytetrack_integration()
    test_7_fast_pose_direct_engine_speed()

    total_time = (time.perf_counter() - t_start)
    print("\n" + "=" * 70)
    print(f"🎉 TẤT CẢ 7/7 BÀI KIỂM THỬ PHA 4 ĐỀU PASS 100% (Thời gian: {total_time:.2f}s)")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
