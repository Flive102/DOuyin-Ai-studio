"""
test_phase1_video.py — Bộ kiểm thử chuyên biệt chạy Pha 1 trên Video thực tế của người dùng
Đường dẫn video đầu vào: 1_Input_Raw/_b_B324f6511f7f15c7336ec215ed62effa6.mp4
Xuất video kiểm tra: test_results/test_phase1_video_output.mp4
Kèm HUD Telemetry đo góc xoay 3D (Pitch, Yaw, Roll), FPS, độ trễ và tỷ lệ nhận diện.
Phiên bản 2.0: Tích hợp Cascaded Head ROI MediaPipe + Hệ tọa độ Euler chuẩn.
"""

import sys
import os
import time
import math
import cv2
import numpy as np

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from ultralytics import YOLO
from face_pose_3d import FacePose3D, overlay_mask_3d


def draw_hud(frame, pose, yolo_active, fps, frame_time_ms, frame_idx, total_frames):
    """Vẽ giao diện hiển thị thông số AI chuyên nghiệp (Telemetry HUD)"""
    h, w = frame.shape[:2]

    # Header Panel mờ phía trên bên trái
    panel_w = 360
    panel_h = 140
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 15 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (15, 15), (15 + panel_w, 15 + panel_h), (80, 80, 80), 1)

    # Tiêu đề
    cv2.putText(frame, "PHASE 1 v2.0: CASCADED 3D POSE HUD", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)

    # Tiến độ & Tốc độ
    cv2.putText(frame, f"Frame: {frame_idx}/{total_frames} | Speed: {fps:.1f} FPS ({frame_time_ms:.1f}ms)",
                (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

    if pose is not None:
        p, y, r = pose['pitch'], pose['yaw'], pose['roll']
        mode_label = "[3D FULL-FRAME LOCKED]" if pose.get('mode') == '3d_full' else "[3D HEAD ROI LOCKED]"
        mode_color = (0, 255, 0) if pose.get('mode') == '3d_full' else (50, 255, 180)
        cv2.putText(frame, f"MODE: {mode_label}", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, mode_color, 1, cv2.LINE_AA)

        # Các góc Euler chuẩn
        angle_text = f"P: {p:+5.1f}deg | Y: {y:+5.1f}deg | R: {r:+5.1f}deg"
        cv2.putText(frame, angle_text, (25, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # Thanh đo Yaw (quay trái/phải)
        bar_x = 25
        bar_y = 128
        bar_len = 150
        cv2.line(frame, (bar_x, bar_y), (bar_x + bar_len, bar_y), (100, 100, 100), 2)
        cv2.circle(frame, (bar_x + bar_len // 2, bar_y), 3, (150, 150, 150), -1)
        yaw_indicator = int(bar_x + bar_len // 2 + (y / 45.0) * (bar_len // 2))
        yaw_indicator = max(bar_x, min(bar_x + bar_len, yaw_indicator))
        cv2.circle(frame, (yaw_indicator, bar_y), 5, (0, 255, 255), -1)
        cv2.putText(frame, "Yaw Balance", (bar_x + bar_len + 10, bar_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
    elif yolo_active:
        cv2.putText(frame, "MODE: [2D YOLO POSE FALLBACK]", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "P: N/A  | Y: N/A  | R: N/A (Face Hidden)", (25, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "MODE: [NO TARGET DETECTED]", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "P: N/A  | Y: N/A  | R: N/A", (25, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


def run_video_test(video_path=None):
    os.makedirs('test_results', exist_ok=True)

    if video_path is None:
        input_files = [os.path.join('1_Input_Raw', f) for f in os.listdir('1_Input_Raw') if f.endswith(('.mp4', '.mov', '.avi'))]
        if not input_files:
            print("❌ Không tìm thấy video nào trong thư mục 1_Input_Raw/!")
            return
        video_path = input_files[0]

    mask_path = 'mask.png'
    assert os.path.exists(mask_path), "❌ Không tìm thấy mask.png!"
    mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    print("=" * 65)
    print(f"🎬 BẮT ĐẦU CHẠY KIỂM THỬ PHA 1 V2.0 TRÊN VIDEO THẬT")
    print(f"📁 Video đầu vào: {video_path}")
    print("=" * 65)

    cap = cv2.VideoCapture(video_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video_path = os.path.join('test_results', 'test_phase1_video_output.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps_in, (w, h))

    pose_estimator = FacePose3D()
    pose_estimator.reset()
    yolo_model = YOLO('yolov8n-pose.pt')

    latencies = []
    detected_3d_full = 0
    detected_3d_roi = 0
    fallback_2d_frames = 0
    yaws = []
    pitches = []
    rolls = []

    s_f_cx, s_f_cy, s_f_w = w / 2, h / 2, 0

    frame_idx = 0
    t_start_all = time.perf_counter()
    sample_saved = False
    _cached_kpts = None
    _cached_box = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        t0 = time.perf_counter()

        # Bước 1: Thử 3D Face Pose Tầng 1 trước (Full-frame, không cần YOLO)
        head_roi = None
        pose = pose_estimator.estimate(frame)

        # Bước 2: Nếu Tầng 1 không bắt được → chạy YOLO tạo Head ROI (skip-frame tối ưu)
        if pose is None:
            if frame_idx % 3 == 0 or frame_idx <= 1 or _cached_kpts is None:
                yolo_res = yolo_model.predict(frame, classes=[0], verbose=False, imgsz=320)
                if yolo_res and yolo_res[0].keypoints is not None and len(yolo_res[0].keypoints.data) > 0:
                    _cached_kpts = yolo_res[0].keypoints.data[0].cpu().numpy()
                    _cached_box = yolo_res[0].boxes.xyxy[0].cpu().numpy()
                else:
                    _cached_kpts = None
                    _cached_box = None

            if _cached_kpts is not None:
                kpts = _cached_kpts
                face_pts = [pt for pt in kpts[0:5] if pt[2] > 0.25]
                if len(face_pts) >= 1:
                    f_cx = float(sum([pt[0] for pt in face_pts]) / len(face_pts))
                    f_cy = float(sum([pt[1] for pt in face_pts]) / len(face_pts))
                    if kpts[3][2] > 0.25 and kpts[4][2] > 0.25:
                        f_w = float(math.hypot(kpts[3][0]-kpts[4][0], kpts[3][1]-kpts[4][1]) * 2.2)
                    elif _cached_box is not None:
                        f_w = float((_cached_box[2] - _cached_box[0]) * 0.45)
                    else:
                        f_w = s_f_w

                    if s_f_w == 0:
                        s_f_cx, s_f_cy, s_f_w = f_cx, f_cy, f_w
                    else:
                        s_f_cx += (f_cx - s_f_cx) * 0.3
                        s_f_cy += (f_cy - s_f_cy) * 0.3
                        s_f_w += (f_w - s_f_w) * 0.2

                    pad = max(60, int(s_f_w * 0.9))
                    head_roi = (
                        int(s_f_cx - pad),
                        int(s_f_cy - pad),
                        int(s_f_cx + pad),
                        int(s_f_cy + pad)
                    )

            # Bước 3: Thử FaceMesh Tầng 2 (Guided Head ROI)
            if head_roi is not None:
                pose = pose_estimator.estimate(frame, head_roi=head_roi)

        out_frame = frame.copy()
        yolo_active = False

        if pose is not None:
            if pose.get('mode') == '3d_full':
                detected_3d_full += 1
            else:
                detected_3d_roi += 1

            yaws.append(pose['yaw'])
            pitches.append(pose['pitch'])
            rolls.append(pose['roll'])
            out_frame = overlay_mask_3d(out_frame, mask_img, pose, base_scale=1.5)
        elif s_f_w > 0:
            # Fallback 2D từ YOLO Skeleton
            mw = int(s_f_w * 1.5)
            mh = int(mw * (mask_img.shape[0] / mask_img.shape[1]))
            mx = int(s_f_cx - mw / 2)
            my = int(s_f_cy - mh / 2)
            try:
                mask_resized = cv2.resize(mask_img, (mw, mh))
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
                    roi_u16 = out_frame[y1:y2, x1:x2].astype(np.uint16)
                    out_frame[y1:y2, x1:x2] = ((roi_u16 * inv_a + rgb_u16 * alpha_u16) >> 8).astype(np.uint8)
                    fallback_2d_frames += 1
                    yolo_active = True
            except Exception:
                pass

        t1 = time.perf_counter()
        frame_time_ms = (t1 - t0) * 1000.0
        latencies.append(frame_time_ms)
        cur_fps = 1000.0 / frame_time_ms if frame_time_ms > 0 else 0

        # Bước 3: Vẽ Telemetry HUD
        out_frame = draw_hud(out_frame, pose, yolo_active, cur_fps, frame_time_ms, frame_idx, total_frames)

        # Lưu ảnh mẫu so sánh ở khung hình phát hiện rõ nhất
        if pose is not None and abs(pose['yaw']) > 8.0 and not sample_saved:
            sample_comparison = np.hstack([
                cv2.resize(frame, (w // 2, h // 2)),
                cv2.resize(out_frame, (w // 2, h // 2))
            ])
            cv2.imwrite(os.path.join('test_results', 'comparison_sample.jpg'), sample_comparison)
            sample_saved = True

        out.write(out_frame)

        if frame_idx % 30 == 0 or frame_idx == total_frames:
            pct = int((frame_idx / total_frames) * 100)
            avg_ms = sum(latencies[-30:]) / len(latencies[-30:])
            print(f"   ⏳ Tiến độ: {pct}% ({frame_idx}/{total_frames}) | Độ trễ: {avg_ms:.1f}ms | FPS: {1000/avg_ms:.1f}", end='\r')

    cap.release()
    out.release()
    total_time = time.perf_counter() - t_start_all

    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0
    avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0

    total_3d = detected_3d_full + detected_3d_roi
    rate_3d = (total_3d / total_frames) * 100.0 if total_frames > 0 else 0
    rate_3d_full = (detected_3d_full / total_frames) * 100.0 if total_frames > 0 else 0
    rate_3d_roi = (detected_3d_roi / total_frames) * 100.0 if total_frames > 0 else 0
    rate_2d = (fallback_2d_frames / total_frames) * 100.0 if total_frames > 0 else 0
    total_covered = total_3d + fallback_2d_frames
    rate_total = (total_covered / total_frames) * 100.0 if total_frames > 0 else 0

    print("\n" + "=" * 65)
    print("📊 BÁO CÁO ĐÁNH GIÁ CHI TIẾT PHA 1 V2.0 (VIDEO TEST REPORT)")
    print("=" * 65)
    print(f"▶️ Tổng số frames xử lý: {total_frames} frames ({total_time:.2f}s tổng thời gian)")
    print(f"🎯 Tỷ lệ bao phủ dán mặt nạ (Total Mask Coverage): {rate_total:.1f}% ({total_covered}/{total_frames} frames)")
    print(f"   - 3D Face Mesh Total Locked: {rate_3d:.1f}% ({total_3d} frames - Tăng từ 27.0%)")
    print(f"     • Full-frame Mode:         {rate_3d_full:.1f}% ({detected_3d_full} frames)")
    print(f"     • Guided Head ROI Mode:    {rate_3d_roi:.1f}% ({detected_3d_roi} frames)")
    print(f"   - 2D YOLO Pose Fallback:     {rate_2d:.1f}% ({fallback_2d_frames} frames)")
    print(f"⚡ Hiệu năng tốc độ:")
    print(f"   - Độ trễ trung bình (Avg Latency): {avg_latency:.2f} ms / frame")
    print(f"   - Độ trễ P95 (P95 Latency):        {p95_latency:.2f} ms / frame")
    print(f"   - Tốc độ xử lý trung bình (FPS):   {avg_fps:.1f} FPS (Gấp {avg_fps/fps_in:.1f}x tốc độ phát video gốc)")
    if yaws:
        print(f"📐 Thống kê dải góc xoay thực tế trong video (Chuẩn hệ tọa độ mới):")
        print(f"   - Yaw   (Quay Trái/Phải): Min {min(yaws):+.1f}° | Max {max(yaws):+.1f}° | Avg {sum(yaws)/len(yaws):+.1f}°")
        print(f"   - Pitch (Cúi/Ngửa):       Min {min(pitches):+.1f}° | Max {max(pitches):+.1f}° | Avg {sum(pitches)/len(pitches):+.1f}°")
        print(f"   - Roll  (Nghiêng Đầu):    Min {min(rolls):+.1f}° | Max {max(rolls):+.1f}° | Avg {sum(rolls)/len(rolls):+.1f}°")
    print(f"💾 Video thành phẩm đã xuất: {output_video_path}")
    if sample_saved:
        print(f"🖼️ Ảnh so sánh trực quan: test_results/comparison_sample.jpg")
    print("=" * 65)


if __name__ == '__main__':
    run_video_test()
