"""
test_phase5_video.py — Benchmark & Trực Quan Hóa AI Quality Gate Trên Video Thật (Pha 5)
Pha 5: AI Video Quality Gate & Pre-Render Content Filter
Chạy kiểm tra chất lượng trên video Douyin thật và xuất video minh họa có HUD Telemetry Overlay.
"""

import os
import sys
import time
import math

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


def run_video_quality_benchmark():
    print("=" * 70)
    print("🎬 KHỞI ĐỘNG BENCHMARK PHA 5: AI VIDEO QUALITY GATE TRÊN VIDEO THỰC TẾ")
    print("=" * 70)

    # 1. Tìm video đầu vào
    input_dir = "1_Input_Raw"
    target_video = None
    if os.path.exists(input_dir):
        for f in os.listdir(input_dir):
            if f.endswith('.mp4') and not f.startswith(('temp_', 'FINAL_')):
                target_video = os.path.join(input_dir, f)
                break

    if not target_video:
        print("❌ Không tìm thấy video .mp4 nào trong '1_Input_Raw'.")
        return

    print(f"▶️ Video mục tiêu: {os.path.basename(target_video)}")

    # 2. Khởi tạo Gate
    gate = VideoQualityGate(pass_threshold=60.0)

    # 3. Đánh giá chất lượng
    t0 = time.perf_counter()
    report = gate.evaluate(target_video)
    eval_ms = (time.perf_counter() - t0) * 1000

    print("\n" + "=" * 70)
    print("📊 BÁO CÁO PHÂN TÍCH CHẤT LƯỢNG ĐẦU VÀO (AI QUALITY GATE)")
    print("=" * 70)
    status_badge = "✅ PASS (ĐẠT CHUẨN DOUYIN)" if report['pass'] else "❌ REJECT (LOẠI BỎ)"
    print(f"🎯 Trạng thái quyết định:        {status_badge}")
    print(f"🏆 Tổng điểm chất lượng:         {report['score']} / 100")
    print(f"⚡ Thời gian phân tích AI:       {eval_ms:.2f} ms")
    print(f"⏱️ Thời lượng video:             {report['details']['duration_sec']}s (Khung hình: {report['meta'].get('width')}x{report['meta'].get('height')} @ {report['meta'].get('fps'):.1f}fps)")
    print(f"🔍 Độ nét Laplacian:             {report['details']['sharpness_val']} (Điểm: {report['details']['sharpness_score']}/20)")
    print(f"💡 Độ sáng HSV (V):              {report['details']['brightness_val']} (Điểm: {report['details']['brightness_score']}/20)")
    print(f"👤 Diện tích người:              {report['details']['person_ratio']*100:.1f}% (Điểm: {report['details']['person_score']}/25 | HasPerson={report['details']['has_person']})")
    print(f"💃 Chuyển động (Motion):         {report['details']['motion_diff']:.4f} (Điểm: {report['details']['motion_score']}/20)")
    print(f"⏳ Điểm thời lượng:              {report['details']['duration_score']}/15")
    if report['reasons']:
        print(f"⚠️ Lý do cảnh báo:               {'; '.join(report['reasons'])}")
    print("=" * 70)

    # 4. Xuất video clip mẫu có Overlay HUD Telemetry
    output_mp4 = os.path.join(OUTPUT_DIR, "test_phase5_quality_gate_output.mp4")
    cap = cv2.VideoCapture(target_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_mp4, fourcc, fps, (w, h))

    max_frames = min(90, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    print(f"🎥 Đang xuất {max_frames} frames minh họa HUD Quality Gate ra: {output_mp4}...")

    for f_i in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # Vẽ HUD Telemetry
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (w - 20, 260), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Viền neon
        border_color = (0, 255, 100) if report['pass'] else (0, 50, 255)
        cv2.rectangle(frame, (20, 20), (w - 20, 260), border_color, 2)

        # Tiêu đề
        cv2.putText(frame, "AI VIDEO QUALITY GATE - PHA 5 TELEMETRY", (40, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # Kết quả & Điểm
        status_text = f"DECISION: {'PASS' if report['pass'] else 'REJECT'} (SCORE: {report['score']}/100)"
        cv2.putText(frame, status_text, (40, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, border_color, 2)

        # Thông số chi tiết
        col1_text = [
            f"Sharpness:  {report['details']['sharpness_val']:.1f} ({report['details']['sharpness_score']}/20)",
            f"Brightness: {report['details']['brightness_val']:.1f} ({report['details']['brightness_score']}/20)",
            f"Eval Time:  {eval_ms:.1f}ms"
        ]
        col2_text = [
            f"Person Ratio: {report['details']['person_ratio']*100:.1f}% ({report['details']['person_score']}/25)",
            f"Motion Level: {report['details']['motion_diff']:.4f} ({report['details']['motion_score']}/20)",
            f"Duration:     {report['details']['duration_sec']}s ({report['details']['duration_score']}/15)"
        ]

        for idx, line in enumerate(col1_text):
            cv2.putText(frame, line, (40, 135 + idx * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)

        for idx, line in enumerate(col2_text):
            cv2.putText(frame, line, (w // 2, 135 + idx * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)

        out.write(frame)

    cap.release()
    out.release()
    print(f"✅ Đã xuất video hoàn tất: {output_mp4}")


if __name__ == '__main__':
    run_video_quality_benchmark()
