"""
test_phase3.py — Bộ Kiểm Thử Độc Lập & Benchmark Toàn Diện Pha 3
Pha 3: Multi-Person Smart Lock + AI Best-Frame Thumbnail Selector
Kiểm tra độ chính xác, khả năng duy trì bám chủ thể, độ sắc nét Laplacian, và tốc độ CPU.
"""

import os
import sys
import time
import math

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np

from smart_lock import SubjectLockTracker
from best_frame import BestFrameSelector

OUTPUT_DIR = "test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def test_1_multi_person_selection():
    """TEST 1: Thuật toán chấm điểm đa tiêu chí chọn đúng người chính"""
    print("\n--- [TEST 1] Phân tích Đa Tiêu Chí Chọn Chủ Thể Chính ---")
    tracker = SubjectLockTracker()

    # Tạo 3 bounding boxes:
    # Người 0: Nhỏ, ở góc xa (100, 100, 200, 300) -> Area = 20,000
    # Người 1: Lớn, ở giữa trung tâm (400, 200, 800, 1000) -> Area = 320,000 (Chủ thể chính)
    # Người 2: Vừa, ở rìa phải (850, 400, 1050, 900) -> Area = 100,000
    boxes = np.array([
        [100, 100, 200, 300],
        [400, 200, 800, 1000],
        [850, 400, 1050, 900]
    ], dtype=np.float32)

    best_idx, meta = tracker.select_primary_subject(boxes, frame_w=1080, frame_h=1920)
    
    print(f"  ✓ Số lượng người trong khung hình: {meta['person_count']}")
    print(f"  ✓ Index được chọn: {best_idx} (Người 1 - Bbox lớn nhất & ở trung tâm)")
    print(f"  ✓ Chi tiết điểm số: {meta['details']}")
    
    assert best_idx == 1, f"Lỗi: Kỳ vọng chọn người 1, nhưng lại chọn {best_idx}"
    print("✅ TEST 1 PASSED: Khóa chính xác nhân vật chính trong đám đông!")


def test_2_continuity_persistence():
    """TEST 2: Khóa chặt nhân vật chính khi có người khác đi ngang qua (Anti-Jumping Lock)"""
    print("\n--- [TEST 2] Duy Trì Khóa Đối Tượng (Continuity & Track ID Lock) ---")
    tracker = SubjectLockTracker()

    # Frame 1: Nhân vật chính xuất hiện ở giữa
    boxes_f1 = np.array([[400, 300, 700, 900]], dtype=np.float32)
    ids_f1 = np.array([1])
    idx1, _ = tracker.select_primary_subject(boxes_f1, track_ids=ids_f1, frame_w=1080, frame_h=1920)
    assert idx1 == 0 and tracker.locked_track_id == 1

    # Frame 2: Có 1 vũ công phụ nhảy vào gần camera hơn (diện tích to hơn một chút) nhưng nhân vật chính vẫn ở vị trí cũ
    boxes_f2 = np.array([
        [100, 200, 450, 950],   # Người phụ (to hơn một chút) - ID 2
        [420, 310, 710, 910]    # Nhân vật chính (ID 1)
    ], dtype=np.float32)
    ids_f2 = np.array([2, 1])

    idx2, meta2 = tracker.select_primary_subject(boxes_f2, track_ids=ids_f2, frame_w=1080, frame_h=1920)
    
    print(f"  ✓ Frame 2 có người phụ cắt mặt với diện tích lớn.")
    print(f"  ✓ Hệ thống duy trì khóa vào Track ID {tracker.locked_track_id} (Index {idx2})")
    print(f"  ✓ Continuity Score đạt: {meta2['details']['cont_score']}")
    
    assert idx2 == 1, f"Lỗi: Bị nhảy sang người phụ (Index {idx2})"
    assert tracker.locked_track_id == 1, "Lỗi: Mất track ID đang khóa"
    print("✅ TEST 2 PASSED: Chống nhảy khung hình (Anti-jumping) thành công 100%!")


def test_3_primary_subject_exit_and_reacquisition():
    """TEST 3: Xử lý mượt mà khi chủ thể chính rời khỏi khung hình và người mới xuất hiện"""
    print("\n--- [TEST 3] Chuyển Đổi Khi Chủ Thể Chính Rời Khung Hình ---")
    tracker = SubjectLockTracker(memory_frames=3)

    # Frame 1: Người 1 đang nhảy
    tracker.select_primary_subject(np.array([[400, 300, 700, 900]]), track_ids=np.array([1]))
    
    # 4 frames tiếp theo: Mất dấu hoàn toàn
    for _ in range(4):
        tracker.select_primary_subject(None)
    
    # Frame 6: Người 2 xuất hiện
    boxes_new = np.array([[300, 250, 750, 950]], dtype=np.float32)
    ids_new = np.array([5])
    idx_new, meta_new = tracker.select_primary_subject(boxes_new, track_ids=ids_new)

    print(f"  ✓ Sau khi mất dấu quá memory_frames, hệ thống tự giải phóng khóa cũ.")
    print(f"  ✓ Khóa thành công sang chủ thể mới (Track ID {tracker.locked_track_id})")
    
    assert idx_new == 0 and tracker.locked_track_id == 5
    print("✅ TEST 3 PASSED: Chuyển đổi chủ thể mượt mà khi mất dấu hoàn toàn!")


def test_4_laplacian_sharpness_scoring():
    """TEST 4: Độ chính xác của thước đo độ nét Laplacian (Sharp vs Motion Blurred)"""
    print("\n--- [TEST 4] Kiểm Tra Thước Đo Độ Nét Laplacian ---")
    selector = BestFrameSelector()

    # 1. Tạo ảnh nét (có kết cấu và cạnh sắc nét)
    sharp_img = np.zeros((720, 1280), dtype=np.uint8)
    for y in range(50, 670, 30):
        cv2.line(sharp_img, (100, y), (1180, y), 255, 3)
    for x in range(100, 1180, 40):
        cv2.line(sharp_img, (x, 50), (x, 670), 200, 2)
    cv2.putText(sharp_img, "DOUYIN VIRAL DANCE HD", (300, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)

    # 2. Tạo ảnh bị Motion Blur (mờ nhòe do lia chéo)
    kernel_motion = np.eye(25, dtype=np.float32) / 25.0
    blurred_img = cv2.filter2D(sharp_img, -1, kernel_motion)

    # 3. Tạo ảnh mờ do mất nét (Gaussian blur nặng)
    defocused_img = cv2.GaussianBlur(sharp_img, (35, 35), 0)

    score_sharp = selector.compute_sharpness(sharp_img)
    score_blurred = selector.compute_sharpness(blurred_img)
    score_defocused = selector.compute_sharpness(defocused_img)

    print(f"  ✓ Độ nét ảnh chuẩn HD:          Laplacian Var = {score_sharp:.1f}")
    print(f"  ✓ Độ nét ảnh bị Motion Blur:    Laplacian Var = {score_blurred:.1f}")
    print(f"  ✓ Độ nét ảnh bị Out-of-Focus:   Laplacian Var = {score_defocused:.1f}")

    assert score_sharp > score_blurred * 2.0, "Lỗi: Thước đo không phân biệt được ảnh nét và Motion Blur"
    assert score_sharp > score_defocused * 5.0, "Lỗi: Thước đo không phân biệt được ảnh out-net"
    print("✅ TEST 4 PASSED: Thước đo Laplacian phân biệt chính xác ảnh nét và ảnh mờ!")


def test_5_brightness_and_composition():
    """TEST 5: Đánh giá chất lượng ánh sáng và Bố cục 1/3 (Rule of Thirds)"""
    print("\n--- [TEST 5] Đánh Giá Cân Bằng Ánh Sáng & Bố Cục 1/3 ---")
    selector = BestFrameSelector()

    # 1. Ảnh chuẩn ánh sáng (trung bình ~130)
    good_bgr = np.ones((720, 1280, 3), dtype=np.uint8) * 130
    score_good_b, avg_v = selector.compute_brightness_score(good_bgr)

    # 2. Ảnh tối đen (~25)
    dark_bgr = np.ones((720, 1280, 3), dtype=np.uint8) * 25
    score_dark, _ = selector.compute_brightness_score(dark_bgr)

    # 3. Ảnh cháy sáng (~250)
    blown_bgr = np.ones((720, 1280, 3), dtype=np.uint8) * 250
    score_blown, _ = selector.compute_brightness_score(blown_bgr)

    print(f"  ✓ Điểm ánh sáng ảnh chuẩn:  {score_good_b:.2f} / 1.0 (V={avg_v:.1f})")
    print(f"  ✓ Điểm ánh sáng ảnh tối mù: {score_dark:.2f} / 1.0")
    print(f"  ✓ Điểm ánh sáng ảnh cháy:   {score_blown:.2f} / 1.0")

    assert score_good_b > score_dark * 1.5
    assert score_good_b > score_blown * 1.5

    # 4. Kiểm tra bố cục 1/3
    face_perfect = {'has_face': True, 'center': (640, 200), 'pitch': 2.0, 'yaw': -3.0}
    face_bad_comp = {'has_face': True, 'center': (100, 680), 'pitch': 35.0, 'yaw': 50.0}

    f_sc1, comp1, _ = selector.compute_face_and_composition(good_bgr, good_bgr[:, :, 0], face_info=face_perfect)
    f_sc2, comp2, _ = selector.compute_face_and_composition(good_bgr, good_bgr[:, :, 0], face_info=face_bad_comp)

    print(f"  ✓ Bố cục khuôn mặt chuẩn 1/3: Face Score = {f_sc1:.2f}, Composition = {comp1:.2f}")
    print(f"  ✓ Bố cục khuôn mặt lệch góc:  Face Score = {f_sc2:.2f}, Composition = {comp2:.2f}")

    assert comp1 > comp2
    assert f_sc1 > f_sc2
    print("✅ TEST 5 PASSED: Đánh giá ánh sáng và bố cục 1/3 đạt chuẩn điện ảnh!")


def test_6_real_video_thumbnail_extraction():
    """TEST 6: Trích xuất Thumbnail từ video thực tế"""
    print("\n--- [TEST 6] Trích Xuất Thumbnail Tự Động Từ Video Thật ---")
    video_path = r"1_Input_Raw\_b_B330b66b3ebb2fb6a615ca4a19be9b324.mp4"
    if not os.path.exists(video_path):
        print("  ⚠️ Không tìm thấy video thật, tạo video tổng hợp để kiểm tra...")
        video_path = os.path.join(OUTPUT_DIR, "synth_test_video.mp4")
        vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (720, 1280))
        for i in range(90):
            f = np.zeros((1280, 720, 3), dtype=np.uint8) + 120
            cv2.circle(f, (360, 400), 80, (0, 0, 255), -1)
            vw.write(f)
        vw.release()

    selector = BestFrameSelector()
    t0 = time.perf_counter()
    best_frame, best_idx, meta = selector.select_best_frame_from_video(video_path, num_samples=25)
    t_cost = (time.perf_counter() - t0) * 1000

    print(f"  ✓ Quét xong {meta.get('total_samples', 0)} frames lấy mẫu trong: {t_cost:.2f} ms")
    print(f"  ✓ Frame đẹp nhất tìm được: Frame #{best_idx} với Tổng điểm = {meta.get('best_score', 0):.2f}/100")
    print(f"  ✓ Chi tiết điểm số: {meta.get('metrics', {})}")

    assert best_frame is not None, "Lỗi: Không trích xuất được best frame"
    assert best_idx >= 0, "Lỗi: Index frame âm"

    out_thumb = os.path.join(OUTPUT_DIR, "test_phase3_thumb.jpg")
    success = selector.save_thumbnail(best_frame, out_thumb, quality=95)
    assert success and os.path.exists(out_thumb)
    print(f"  ✓ Đã lưu file thumbnail chất lượng cao: {out_thumb}")
    print("✅ TEST 6 PASSED: Trích xuất thumbnail video thành công 100%!")


def test_7_cpu_performance_benchmark():
    """TEST 7: Benchmark tốc độ xử lý CPU cho Smart Lock và Thumbnail Selector"""
    print("\n--- [TEST 7] Benchmark Hiệu Năng & Tốc Độ CPU ---")
    tracker = SubjectLockTracker()
    selector = BestFrameSelector()

    # 1. Benchmark SmartLock Tracker (1,000 iterations với 5 người)
    dummy_boxes = np.array([
        [100, 100, 250, 400],
        [300, 200, 700, 900],
        [750, 300, 950, 700],
        [50, 500, 200, 800],
        [600, 100, 800, 500]
    ], dtype=np.float32)
    dummy_kpts = np.random.uniform(0.3, 0.9, (5, 17, 3)).astype(np.float32)
    dummy_ids = np.array([10, 11, 12, 13, 14])

    t0 = time.perf_counter()
    for _ in range(2000):
        tracker.select_primary_subject(dummy_boxes, dummy_kpts, dummy_ids)
    t_tracker = (time.perf_counter() - t0) * 1000 / 2000

    print(f"  ⚡ Tốc độ SmartLock Tracker (5 người/frame):")
    print(f"     - Độ trễ trung bình: {t_tracker*1000:.2f} µs / frame ({t_tracker:.4f} ms)")
    print(f"     - Thông lượng:       {1000.0/max(0.0001, t_tracker):.1f} FPS (Siêu tốc!)")

    assert t_tracker < 0.50, f"Lỗi: SmartLock quá chậm ({t_tracker} ms > 0.50 ms)"

    # 2. Benchmark Single-frame Evaluation
    dummy_frame = np.ones((1280, 720, 3), dtype=np.uint8) * 128
    cv2.circle(dummy_frame, (360, 400), 100, (200, 180, 160), -1)
    t0 = time.perf_counter()
    for _ in range(50):
        selector.evaluate_frame(dummy_frame)
    t_eval = (time.perf_counter() - t0) * 1000 / 50

    print(f"  ⚡ Tốc độ chấm điểm 1 Frame (Full HD):")
    print(f"     - Độ trễ trung bình: {t_eval:.2f} ms / frame ({1000.0/t_eval:.1f} FPS)")

    assert t_eval < 100.0, f"Lỗi: Evaluate frame quá chậm ({t_eval} ms > 100 ms)"
    print("✅ TEST 7 PASSED: Hiệu năng CPU đạt chuẩn siêu tốc thời gian thực!")


def test_8_boundary_and_empty_guards():
    """TEST 8: Kiểm tra biên an toàn và dữ liệu rỗng (Crash-Proof)"""
    print("\n--- [TEST 8] Kiểm Tra Biên An Toàn Tuyệt Đối & Dữ Liệu Rỗng ---")
    tracker = SubjectLockTracker()
    selector = BestFrameSelector()

    # Smart Lock rỗng
    idx1, _ = tracker.select_primary_subject(None)
    idx2, _ = tracker.select_primary_subject(np.empty((0, 4)))
    assert idx1 == -1 and idx2 == -1

    # Best Frame rỗng
    res1 = selector.evaluate_frame(None)
    res2 = selector.evaluate_frame(np.empty((0, 0, 3), dtype=np.uint8))
    assert res1['total_score'] == 0.0 and res2['total_score'] == 0.0

    # Video không tồn tại
    _, b_idx, meta_err = selector.select_best_frame_from_video("non_existent_video.mp4")
    assert b_idx == -1 and 'error' in meta_err

    print("✅ TEST 8 PASSED: 100% Trường hợp biên rỗng và file lỗi an toàn tuyệt đối!")


def main():
    print("=" * 65)
    print("🚀 BẮT ĐẦU CHẠY BỘ KIỂM THỬ TOÀN DIỆN PHA 3: SMART LOCK & THUMBNAIL")
    print("=" * 65)

    test_1_multi_person_selection()
    test_2_continuity_persistence()
    test_3_primary_subject_exit_and_reacquisition()
    test_4_laplacian_sharpness_scoring()
    test_5_brightness_and_composition()
    test_6_real_video_thumbnail_extraction()
    test_7_cpu_performance_benchmark()
    test_8_boundary_and_empty_guards()

    print("\n" + "=" * 65)
    print("🎉 TẤT CẢ 8 BÀI KIỂM THỬ PHA 3 ĐÃ PASS 100%!")
    print("=" * 65)


if __name__ == '__main__':
    main()
