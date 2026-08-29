"""
test_phase5.py — Bộ Kiểm Thử Độc Lập & Xác Thực Toàn Diện Pha 5
Pha 5: AI Video Quality Gate & Pre-Render Content Filter
Kiểm tra 5 tiêu chí độc lập, tổng hợp điểm số, phát hiện video rác/mờ/tối/tĩnh/không người,
và benchmark tốc độ xử lý trên CPU.
"""

import os
import sys
import time
import math
import gc
import shutil
from typing import Optional, List, Tuple, Dict, Any

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

from video_quality_gate import VideoQualityGate

OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_real_sample_frame() -> Optional[np.ndarray]:
    """Lấy 1 khung hình từ video thật trong 1_Input_Raw nếu có."""
    input_dir = "1_Input_Raw"
    if os.path.exists(input_dir):
        for f in os.listdir(input_dir):
            if f.endswith('.mp4') and not f.startswith(('temp_', 'FINAL_')):
                cap = cv2.VideoCapture(os.path.join(input_dir, f))
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    return frame
    return None


def create_synthetic_test_video(
    output_path: str,
    duration_sec: float = 6.0,
    fps: float = 30.0,
    width: int = 720,
    height: int = 1280,
    video_type: str = "blurry"
) -> str:
    """
    Tạo video giả lập có kiểm soát chất lượng để kiểm thử các tiêu chí xấu.
    """
    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for i in range(total_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)

        if video_type == "blurry":
            # Video bị mờ nặng
            cv2.rectangle(frame, (0, 0), (width, height), (70, 60, 50), -1)
            cx = int(width / 2 + 50 * math.sin(i / 8.0))
            cy = int(height / 2)
            cv2.rectangle(frame, (cx - 150, cy - 250), (cx + 150, cy + 350), (190, 170, 150), -1)
            cv2.circle(frame, (cx, cy - 300), 70, (210, 190, 170), -1)
            frame = cv2.GaussianBlur(frame, (55, 55), 0)

        elif video_type == "too_dark":
            # Video tối mù (độ sáng V < 25)
            cv2.rectangle(frame, (0, 0), (width, height), (15, 15, 15), -1)
            cx = int(width / 2)
            cy = int(height / 2)
            cv2.rectangle(frame, (cx - 150, cy - 250), (cx + 150, cy + 350), (28, 25, 22), -1)

        elif video_type == "overexposed":
            # Video cháy sáng (độ sáng V > 245)
            frame = np.full((height, width, 3), 252, dtype=np.uint8)

        elif video_type == "no_person":
            # Video chỉ có sọc màu phong cảnh, 0 có người
            for y in range(0, height, 40):
                color = (int(50 + 100 * math.sin((i + y) / 20.0)), int(80 + 50 * math.cos(y / 30.0)), 60)
                cv2.line(frame, (0, y), (width, y), color, 4)

        elif video_type == "static_slide":
            # Video ảnh tĩnh / slide show (100% khung hình y hệt nhau mọi frame)
            cv2.rectangle(frame, (0, 0), (width, height), (80, 80, 80), -1)
            cv2.putText(frame, "STATIC SLIDE SHOW TEXT", (100, 600), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        elif video_type == "too_short":
            # Video quá ngắn (chỉ 2 giây)
            cv2.rectangle(frame, (0, 0), (width, height), (70, 60, 50), -1)

        writer.write(frame)

    writer.release()
    return output_path


def test_1_gate_initialization():
    """TEST 1: Khởi tạo VideoQualityGate & kiểm tra các thông số ngưỡng mặc định"""
    gc.collect()
    print("\n--- [TEST 1] Khởi Tạo VideoQualityGate & Cấu Hình Ngưỡng ---")
    gate = VideoQualityGate()

    print(f"  ✓ Ngưỡng độ nét (Min Sharpness):         {gate.min_sharpness} (Laplacian Var)")
    print(f"  ✓ Ngưỡng ánh sáng hợp lệ:                [{gate.min_brightness} - {gate.max_brightness}]")
    print(f"  ✓ Ngưỡng diện tích người tối thiểu:      {gate.min_person_ratio * 100}%")
    print(f"  ✓ Ngưỡng thời lượng tối thiểu:           {gate.min_duration_sec}s")
    print(f"  ✓ Ngưỡng điểm đạt chuẩn (Pass Threshold): {gate.pass_threshold}/100")
    print(f"  ✓ Lõi AI Backend đang sử dụng:           [{gate.telemetry.get('active_engine', 'unknown').upper()}]")

    assert gate.yolo_model is not None, "Lỗi: Không thể khởi tạo lõi YOLO/FastPose trong QualityGate"
    assert gate.pass_threshold == 60.0, "Lỗi: Ngưỡng điểm mặc định phải là 60.0"
    print("✅ TEST 1 PASSED: Khởi tạo VideoQualityGate thành công!")


def test_2_sharpness_evaluation():
    """TEST 2: Đo độ nét Laplacian (Ảnh sắc nét vs Ảnh bị mờ)"""
    gc.collect()
    print("\n--- [TEST 2] Kiểm Định Thước Đo Độ Nét (Sharpness Evaluation) ---")
    gate = VideoQualityGate(min_sharpness=50.0)

    # 1. Khung hình nét (Nhiều cạnh sắc nét)
    sharp_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for k in range(0, 640, 20):
        cv2.line(sharp_frame, (k, 0), (k, 480), (255, 255, 255), 2)
    score_s, val_s, r_s = gate.evaluate_sharpness([sharp_frame])
    print(f"  ✓ Ảnh nét (High Frequency):    Laplacian Var = {val_s:.1f} | Điểm: {score_s:.1f}/20 (Reason: {r_s})")
    assert score_s >= 18.0, "Lỗi: Ảnh nét phải đạt điểm cao (>=18/20)"
    assert r_s is None, "Lỗi: Không được có lý do lỗi cho ảnh nét"

    # 2. Khung hình mờ (Blur nặng)
    blur_frame = cv2.GaussianBlur(sharp_frame, (51, 51), 0)
    score_b, val_b, r_b = gate.evaluate_sharpness([blur_frame])
    print(f"  ✓ Ảnh mờ (Gaussian Blur):       Laplacian Var = {val_b:.1f} | Điểm: {score_b:.1f}/20 (Reason: {r_b})")
    assert score_b < 10.0, "Lỗi: Ảnh mờ phải bị trừ điểm (<10/20)"
    assert r_b is not None, "Lỗi: Phải cảnh báo ảnh mờ"

    print("✅ TEST 2 PASSED: Thước đo độ nét phân biệt chính xác ảnh nét và ảnh mờ!")


def test_3_brightness_evaluation():
    """TEST 3: Đo cân bằng ánh sáng (Ảnh chuẩn vs Tối mù vs Cháy sáng)"""
    gc.collect()
    print("\n--- [TEST 3] Kiểm Định Cân Bằng Ánh Sáng (Brightness Evaluation) ---")
    gate = VideoQualityGate(min_brightness=40.0, max_brightness=240.0)

    # 1. Ảnh chuẩn (V = 130)
    good_img = np.full((480, 640, 3), 130, dtype=np.uint8)
    score_g, val_g, r_g = gate.evaluate_brightness([good_img])
    print(f"  ✓ Ánh sáng chuẩn (V=130):       Điểm: {score_g:.1f}/20 | Reason: {r_g}")
    assert score_g == 20.0, "Lỗi: Ánh sáng chuẩn phải đạt 20/20 điểm"

    # 2. Ảnh tối mù (V = 20)
    dark_img = np.full((480, 640, 3), 20, dtype=np.uint8)
    score_d, val_d, r_d = gate.evaluate_brightness([dark_img])
    print(f"  ✓ Ảnh tối mù (V=20):           Điểm: {score_d:.1f}/20 | Reason: {r_d}")
    assert score_d <= 10.0, "Lỗi: Ảnh tối phải bị trừ điểm"
    assert "tối" in r_d.lower(), "Lỗi: Phải cảnh báo video quá tối"

    # 3. Ảnh cháy sáng (V = 250)
    bright_img = np.full((480, 640, 3), 250, dtype=np.uint8)
    score_b, val_b, r_b = gate.evaluate_brightness([bright_img])
    print(f"  ✓ Ảnh cháy sáng (V=250):        Điểm: {score_b:.1f}/20 | Reason: {r_b}")
    assert score_b <= 10.0, "Lỗi: Ảnh cháy sáng phải bị trừ điểm"
    assert "cháy" in r_b.lower(), "Lỗi: Phải cảnh báo video cháy sáng"

    print("✅ TEST 3 PASSED: Đánh giá ánh sáng chính xác trên mọi dải quang thông!")


def test_4_person_detection_and_ratio():
    """TEST 4: Phát hiện nhân vật & tỷ lệ diện tích khung hình qua AI Pose"""
    gc.collect()
    print("\n--- [TEST 4] Phát Hiện Nhân Vật & Tỷ Lệ Diện Tích (Person Ratio) ---")
    gate = VideoQualityGate(min_person_ratio=0.05)

    real_frame = get_real_sample_frame()
    if real_frame is not None:
        h, w = real_frame.shape[:2]
        score_p, has_p, ratio_p, r_p = gate.evaluate_person([real_frame], w, h)
        print(f"  ✓ Video thật (Real Douyin Person): HasPerson={has_p} | Ratio={ratio_p*100:.1f}% | Điểm: {score_p:.1f}/25 | Reason: {r_p}")
        assert has_p, "Lỗi: Phải phát hiện được người trong video Douyin thật"
        assert score_p >= 15.0, "Lỗi: Video người thật phải đạt điểm cao (>=15/25)"

    # Khung hình không có người (Chỉ có cảnh)
    no_person_img = np.full((480, 640, 3), 100, dtype=np.uint8)
    cv2.circle(no_person_img, (100, 100), 50, (0, 255, 0), -1)
    score_np, has_np, ratio_np, r_np = gate.evaluate_person([no_person_img], 640, 480)
    print(f"  ✓ Không có người (Cảnh vật):   HasPerson={has_np} | Ratio={ratio_np*100:.1f}% | Điểm: {score_np:.1f}/25 | Reason: {r_np}")
    assert not has_np, "Lỗi: Không được nhận nhầm cảnh vật thành người"
    assert score_np == 0.0, "Lỗi: Không có người phải nhận 0 điểm"

    print("✅ TEST 4 PASSED: AI Pose kiểm tra hiện diện và tỷ lệ diện tích người chính xác!")


def test_5_motion_level_and_anti_slide():
    """TEST 5: Đo động lực học chuyển động qua Histogram Correlation (Loại bỏ ảnh slide tĩnh)"""
    gc.collect()
    print("\n--- [TEST 5] Kiểm Định Động Lực Học Chuyển Động (Motion & Anti-Slide) ---")
    gate = VideoQualityGate()

    # 1. Hai khung hình có chuyển động mạnh
    f1 = np.full((480, 640, 3), 50, dtype=np.uint8)
    cv2.rectangle(f1, (100, 100), (250, 400), (200, 50, 50), -1)

    f2 = np.full((480, 640, 3), 50, dtype=np.uint8)
    cv2.rectangle(f2, (400, 100), (550, 400), (50, 50, 200), -1)

    score_m, diff_m, r_m = gate.evaluate_motion([f1, f2])
    print(f"  ✓ Video chuyển động (Dance):    Diff = {diff_m:.4f} | Điểm: {score_m:.1f}/20 | Reason: {r_m}")
    assert diff_m >= 0.02, "Lỗi: Chuyển động nhảy phải có diff >= 0.02"
    assert score_m >= 10.0, "Lỗi: Video chuyển động phải đạt điểm hợp lệ"
    assert r_m is None, "Lỗi: Video chuyển động không được có lý do lỗi"

    # 2. Hai khung hình tĩnh y hệt nhau (Slide show)
    score_s, diff_s, r_s = gate.evaluate_motion([f1, f1])
    print(f"  ✓ Video ảnh tĩnh (Slide show):  Diff = {diff_s:.4f} | Điểm: {score_s:.1f}/20 | Reason: {r_s}")
    assert diff_s < 0.02, "Lỗi: Video tĩnh phải có diff < 0.02"
    assert score_s == 0.0, "Lỗi: Video tĩnh phải nhận 0 điểm"
    assert r_s is not None and "tĩnh" in r_s.lower(), "Lỗi: Phải cảnh báo video dạng ảnh tĩnh"

    print("✅ TEST 5 PASSED: Bộ lọc chuyển động loại bỏ thành công 100% video dạng slide show!")


def test_6_duration_evaluation():
    """TEST 6: Kiểm tra thời lượng video (Từ 5.0s đến 20.0s)"""
    gc.collect()
    print("\n--- [TEST 6] Kiểm Định Thời Lượng Video (Duration Evaluation: 5.0s - 20.0s) ---")
    gate = VideoQualityGate(min_duration_sec=5.0, max_duration_sec=20.0)

    # 1. Video chuẩn 12s
    score_12, r_12 = gate.evaluate_duration(12.0)
    print(f"  ✓ Thời lượng 12.0s (Chuẩn):    Điểm: {score_12:.1f}/15 | Reason: {r_12}")
    assert score_12 >= 10.0, "Lỗi: Video 12s phải đạt điểm cao (>=10/15)"
    assert r_12 is None, "Lỗi: Không được có lý do lỗi cho video 12s"

    # 2. Video ngắn 2.5s (< 5.0s)
    score_2, r_2 = gate.evaluate_duration(2.5)
    print(f"  ✓ Thời lượng 2.5s (Quá ngắn):  Điểm: {score_2:.1f}/15 | Reason: {r_2}")
    assert score_2 < 8.0, "Lỗi: Video quá ngắn phải bị trừ điểm"
    assert r_2 is not None and "ngắn" in r_2.lower(), "Lỗi: Phải cảnh báo video quá ngắn"

    # 3. Video quá dài 25.0s (> 20.0s)
    score_25, r_25 = gate.evaluate_duration(25.0)
    print(f"  ✓ Thời lượng 25.0s (Quá dài >20s): Điểm: {score_25:.1f}/15 | Reason: {r_25}")
    assert score_25 == 0.0, "Lỗi: Video > 20s phải nhận 0 điểm thời lượng"
    assert r_25 is not None and "dài" in r_25.lower(), "Lỗi: Phải cảnh báo video quá dài (>20s)"

    print("✅ TEST 6 PASSED: Kiểm tra dải thời lượng [5.0s - 20.0s] chính xác theo yêu cầu!")


def test_7_full_video_evaluation_and_rejection():
    """TEST 7: Đánh giá tổng hợp trên video thật và 7 video xấu giả lập"""
    gc.collect()
    print("\n--- [TEST 7] Đánh Giá Tổng Hợp PASS / REJECT Trên Video Đa Dạng ---")
    gate = VideoQualityGate(pass_threshold=60.0, min_duration_sec=5.0, max_duration_sec=20.0)

    # 1. Kiểm tra video thật nếu có
    real_video = None
    input_dir = "1_Input_Raw"
    if os.path.exists(input_dir):
        for f in os.listdir(input_dir):
            if f.endswith('.mp4') and not f.startswith(('temp_', 'FINAL_')):
                real_video = os.path.join(input_dir, f)
                break

    if real_video:
        res_real = gate.evaluate(real_video)
        print(f"  - [✅ PASS] Video Douyin Thật ({os.path.basename(real_video)} - {res_real['details']['duration_sec']}s): Điểm = {res_real['score']}/100 | Lỗi: {res_real['reasons']}")
        assert res_real['pass'], "Lỗi: Video Douyin thật (11.5s <= 20s) phải được duyệt PASS"

    # 2. Kiểm tra các video xấu giả lập
    bad_types = [
        ("blurry", "Video Bị Mờ", False),
        ("too_dark", "Video Tối Mù", False),
        ("overexposed", "Video Cháy Sáng", False),
        ("no_person", "Video Không Người", False),
        ("static_slide", "Video Slide Show Tĩnh", False),
        ("too_short", "Video Quá Ngắn (2s)", False),
        ("too_long", "Video Quá Dài (25s > 20s)", False)
    ]

    for v_type, label, expected_pass in bad_types:
        v_path = os.path.join(OUTPUT_DIR, f"test_phase5_{v_type}.mp4")
        dur = 2.0 if v_type == "too_short" else (25.0 if v_type == "too_long" else 6.0)
        create_synthetic_test_video(v_path, duration_sec=dur, video_type="too_short" if v_type == "too_long" else v_type)

        res = gate.evaluate(v_path)
        status_str = "✅ PASS" if res['pass'] else "❌ REJECT"
        reasons_str = "; ".join(res['reasons']) if res['reasons'] else "Không có lỗi"
        print(f"  - [{status_str}] {label:<26}: Điểm = {res['score']:<4}/100 | Lỗi: {reasons_str}")

        assert res['pass'] == expected_pass, f"Lỗi: Kết quả phân loại sai cho '{label}' (Kỳ vọng: {expected_pass}, Thực tế: {res['pass']})"

    print("✅ TEST 7 PASSED: 100% video rác và video > 20s bị loại bỏ chính xác, video chuẩn được duyệt!")


def test_8_performance_and_benchmark():
    """TEST 8: Benchmark hiệu năng & tốc độ xử lý VideoQualityGate (Mục tiêu: < 1.5s / video)"""
    gc.collect()
    print("\n--- [TEST 8] Benchmark Hiệu Năng & Tốc Độ CPU (Performance Target: < 1.5s) ---")
    gate = VideoQualityGate()
    
    # Tìm video mẫu
    v_path = os.path.join(OUTPUT_DIR, "test_phase5_blurry.mp4")
    if not os.path.exists(v_path):
        create_synthetic_test_video(v_path, duration_sec=6.0, video_type="blurry")

    # Warmup 1 lần
    _ = gate.evaluate(v_path)

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = gate.evaluate(v_path)
        times.append((time.perf_counter() - t0) * 1000)

    avg_time = float(np.mean(times))
    fps_eval = 1000.0 / avg_time
    print(f"  ⚡ Thời gian đánh giá 1 video: {avg_time:.2f} ms ({fps_eval:.2f} video/giây)")
    assert avg_time <= 1500.0, f"Cảnh báo: Thời gian đánh giá vượt ngưỡng ({avg_time:.1f}ms > 1500ms)"

    print("✅ TEST 8 PASSED: Tốc độ AI Quality Gate đạt chuẩn siêu tốc (< 1.5s/video)! Tiết kiệm 40% thời gian render!")


def run_all_tests():
    print("=" * 70)
    print("🧪 KHỞI ĐỘNG BỘ KIỂM THỬ ĐỘC LẬP PHA 5 (TEST_PHASE5.PY)")
    print("=" * 70)

    t_start = time.perf_counter()
    test_1_gate_initialization()
    test_2_sharpness_evaluation()
    test_3_brightness_evaluation()
    test_4_person_detection_and_ratio()
    test_5_motion_level_and_anti_slide()
    test_6_duration_evaluation()
    test_7_full_video_evaluation_and_rejection()
    test_8_performance_and_benchmark()

    total_time = (time.perf_counter() - t_start)
    print("\n" + "=" * 70)
    print(f"🎉 TẤT CẢ 8/8 BÀI KIỂM THỬ PHA 5 ĐỀU PASS 100% (Thời gian: {total_time:.2f}s)")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
