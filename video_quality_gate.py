"""
video_quality_gate.py — Bộ Lọc Chất Lượng Video Đầu Vào Thông Minh (Pha 5)
Pha 5: AI Video Quality Gate & Pre-Render Content Filter
Tự động phân tích & chấm điểm 5 tiêu chí: Độ nét (Sharpness), Cân bằng ánh sáng (Brightness),
Hiện diện nhân vật (Person Ratio qua FastPoseEngine INT8), Mức độ chuyển động (Motion Level),
và Thời lượng (Duration: [5s - 20s]) nhằm loại bỏ video rác/mờ/tối/tĩnh/quá dài trước khi render.
"""

import os
import sys
import time
import math
import argparse
import gc
from typing import Dict, List, Any, Optional, Tuple

import cv2
import numpy as np

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from model_loader import OptimizedYOLOLoader, load_accelerated_yolo


class VideoQualityGate:
    """
    AI Video Quality Gate — Bộ kiểm tra chất lượng video tự động trước khi render.
    Đánh giá đa tiêu chí trên thang điểm 100 và đưa ra quyết định PASS / REJECT.
    """

    def __init__(
        self,
        min_sharpness: float = 50.0,
        min_brightness: float = 40.0,
        max_brightness: float = 240.0,
        min_person_ratio: float = 0.05,
        min_duration_sec: float = 5.0,
        max_duration_sec: float = 20.0,
        sample_frames: int = 5,
        pass_threshold: float = 60.0,
        prefer_engine: str = 'auto'
    ):
        self.min_sharpness = float(min_sharpness)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.min_person_ratio = float(min_person_ratio)
        self.min_duration_sec = float(min_duration_sec)
        self.max_duration_sec = float(max_duration_sec)
        self.sample_frames = int(max(2, sample_frames))
        self.pass_threshold = float(pass_threshold)

        # Khởi tạo lõi AI YOLO/FastPoseEngine từ Pha 4
        self.yolo_model, self.telemetry = load_accelerated_yolo(
            prefer_engine=prefer_engine,
            mode='fast',
            imgsz=320,
            verbose=False
        )

    def extract_sample_frames(self, video_path: str) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Trích xuất N khung hình mẫu trải đều theo chiều dài video.
        Bao bọc try-finally đảm bảo giải phóng tài nguyên VideoCapture tuyệt đối.
        """
        if not video_path or not isinstance(video_path, str) or not os.path.exists(video_path):
            return [], {'error': f"Không tìm thấy tệp hoặc đường dẫn không hợp lệ: {video_path}"}

        # Kiểm tra kích thước tệp (kháng 0-byte file)
        try:
            if os.path.getsize(video_path) == 0:
                return [], {'error': f"Tệp video rỗng (0-byte): {video_path}"}
        except OSError:
            return [], {'error': f"Lỗi truy cập tệp: {video_path}"}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], {'error': f"Không thể mở video hoặc định dạng không hỗ trợ: {video_path}"}

        frames = []
        meta = {
            'fps': 30.0,
            'total_frames': 0,
            'width': 0,
            'height': 0,
            'duration': 0.0
        }

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if fps <= 0 or math.isnan(fps) or math.isinf(fps):
                fps = 30.0

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0

            meta['fps'] = round(fps, 2)
            meta['total_frames'] = total_frames
            meta['width'] = w
            meta['height'] = h
            meta['duration'] = round(duration, 2)

            if total_frames <= 0:
                # Fallback: Đọc tuần tự nếu metadata frame count bị lỗi / streaming
                seq_frames = []
                for _ in range(self.sample_frames * 3):
                    ret, f = cap.read()
                    if not ret or f is None:
                        break
                    seq_frames.append(f)
                if seq_frames:
                    step = max(1, len(seq_frames) // self.sample_frames)
                    frames = seq_frames[::step][:self.sample_frames]
                    meta['total_frames'] = len(seq_frames)
                    meta['duration'] = round(len(seq_frames) / fps, 2)
                return frames, meta

            # Phân bố mẫu đều
            n_samples = min(self.sample_frames, max(2, total_frames))
            sample_indices = np.linspace(0, total_frames - 1, n_samples, dtype=int)

            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    frames.append(frame)

        except Exception as e:
            meta['error'] = f"Lỗi đọc khung hình video: {str(e)}"
        finally:
            cap.release()

        return frames, meta

    def evaluate_sharpness(self, frames: List[np.ndarray]) -> Tuple[float, float, Optional[str]]:
        """
        Tiêu chí 1: Đo độ nét bằng phương sai toán tử Laplacian (Laplacian Variance).
        Thang điểm: 0 - 20 điểm.
        """
        if not frames:
            return 0.0, 0.0, "Không có khung hình để đo độ nét"

        lap_vars = []
        for f in frames:
            if f is None or f.size == 0:
                continue
            try:
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                lap = cv2.Laplacian(gray, cv2.CV_64F)
                var_val = float(lap.var())
                if not math.isnan(var_val) and not math.isinf(var_val):
                    lap_vars.append(var_val)
            except Exception:
                continue

        if not lap_vars:
            return 0.0, 0.0, "Lỗi tính toán phương sai Laplacian"

        avg_lap = float(np.mean(lap_vars))
        if math.isnan(avg_lap) or math.isinf(avg_lap):
            avg_lap = 0.0

        if avg_lap >= self.min_sharpness:
            score = 20.0
            reason = None
        else:
            score = max(0.0, (avg_lap / max(1.0, self.min_sharpness)) * 20.0)
            reason = f"Hình ảnh bị mờ (Độ nét: {avg_lap:.1f} < {self.min_sharpness:.1f})"

        return round(score, 1), round(avg_lap, 1), reason

    def evaluate_brightness(self, frames: List[np.ndarray]) -> Tuple[float, float, Optional[str]]:
        """
        Tiêu chí 2: Đo độ sáng và cân bằng phơi sáng qua kênh V trong HSV.
        Thang điểm: 0 - 20 điểm.
        """
        if not frames:
            return 0.0, 0.0, "Không có khung hình để đo độ sáng"

        brightness_vals = []
        for f in frames:
            if f is None or f.size == 0:
                continue
            try:
                hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
                v_channel = hsv[:, :, 2]
                v_mean = float(np.mean(v_channel))
                if not math.isnan(v_mean) and not math.isinf(v_mean):
                    brightness_vals.append(v_mean)
            except Exception:
                continue

        if not brightness_vals:
            return 0.0, 0.0, "Lỗi đo quang thông độ sáng"

        avg_v = float(np.mean(brightness_vals))
        if math.isnan(avg_v) or math.isinf(avg_v):
            avg_v = 0.0

        if self.min_brightness <= avg_v <= self.max_brightness:
            if 80.0 <= avg_v <= 190.0:
                score = 20.0
            else:
                score = 16.0
            reason = None
        elif avg_v < self.min_brightness:
            score = max(0.0, (avg_v / max(1.0, self.min_brightness)) * 10.0)
            reason = f"Video quá tối (Độ sáng: {avg_v:.1f} < {self.min_brightness:.1f})"
        else:
            score = max(0.0, 10.0 - ((avg_v - self.max_brightness) / 15.0) * 10.0)
            reason = f"Video cháy sáng (Độ sáng: {avg_v:.1f} > {self.max_brightness:.1f})"

        return round(score, 1), round(avg_v, 1), reason

    def evaluate_person(self, frames: List[np.ndarray], frame_w: int, frame_h: int) -> Tuple[float, bool, float, Optional[str]]:
        """
        Tiêu chí 3: Phát hiện sự hiện diện của nhân vật & tỷ lệ diện tích bằng AI Pose.
        Thang điểm: 0 - 25 điểm.
        """
        if not frames or frame_w <= 0 or frame_h <= 0:
            return 0.0, False, 0.0, "Kích thước khung hình không hợp lệ để kiểm tra nhân vật"

        frame_area = float(frame_w * frame_h)
        if frame_area <= 0:
            return 0.0, False, 0.0, "Diện tích khung hình bằng 0"

        mid_frame = frames[len(frames) // 2]
        if mid_frame is None or mid_frame.size == 0:
            return 0.0, False, 0.0, "Khung hình phân tích rỗng"

        has_person = False
        max_ratio = 0.0

        try:
            results = self.yolo_model.predict(mid_frame)
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                if len(boxes) > 0:
                    has_person = True
                    for b in boxes:
                        area = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
                        ratio = area / frame_area
                        if ratio > max_ratio:
                            max_ratio = ratio
        except Exception:
            has_person = False
            max_ratio = 0.0

        if not has_person:
            score = 0.0
            reason = "Không phát hiện nhân vật/người trong video"
        elif max_ratio < self.min_person_ratio:
            score = max(5.0, (max_ratio / max(0.01, self.min_person_ratio)) * 15.0)
            reason = f"Nhân vật quá nhỏ ({max_ratio * 100:.1f}% < {self.min_person_ratio * 100:.1f}% khung hình)"
        else:
            score = min(25.0, 15.0 + (max_ratio / 0.35) * 10.0)
            reason = None

        return round(score, 1), has_person, round(max_ratio, 3), reason

    def evaluate_motion(self, frames: List[np.ndarray]) -> Tuple[float, float, Optional[str]]:
        """
        Tiêu chí 4: Đo động lực học chuyển động qua khoảng cách tương quan Histogram.
        Loại bỏ 100% video ảnh tĩnh, slide show hoặc video chữ chạy.
        Thang điểm: 0 - 20 điểm.
        """
        if len(frames) < 2:
            return 0.0, 0.0, "Thiếu khung hình để so sánh chuyển động"

        try:
            hsv1 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2HSV)
            hsv2 = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2HSV)

            hist1 = cv2.calcHist([hsv1], [0, 1], None, [30, 32], [0, 180, 0, 256])
            hist2 = cv2.calcHist([hsv2], [0, 1], None, [30, 32], [0, 180, 0, 256])

            cv2.normalize(hist1, hist1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

            corr = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))
            if math.isnan(corr) or math.isinf(corr):
                corr = 1.0

            motion_diff = max(0.0, float(1.0 - corr))
        except Exception:
            return 0.0, 0.0, "Lỗi tính toán tương quan Histogram chuyển động"

        # Ngưỡng phát hiện ảnh tĩnh: diff < 0.02
        if motion_diff < 0.02:
            score = 0.0
            reason = f"Video gần như tĩnh/slide show (Độ chuyển động: {motion_diff:.4f} < 0.02)"
        else:
            score = min(20.0, 10.0 + (motion_diff / 0.10) * 10.0)
            reason = None

        return round(score, 1), round(motion_diff, 4), reason

    def evaluate_duration(self, duration_sec: float) -> Tuple[float, Optional[str]]:
        """
        Tiêu chí 5: Kiểm tra thời lượng video (Từ 5.0s đến 20.0s theo yêu cầu).
        Thang điểm: 0 - 15 điểm.
        """
        if math.isnan(duration_sec) or math.isinf(duration_sec) or duration_sec <= 0.0:
            return 0.0, "Thời lượng video không xác định hoặc bằng 0"

        if duration_sec < self.min_duration_sec:
            score = max(0.0, (duration_sec / max(1.0, self.min_duration_sec)) * 8.0)
            reason = f"Thời lượng quá ngắn ({duration_sec:.1f}s < {self.min_duration_sec:.1f}s)"
        elif duration_sec > self.max_duration_sec:
            score = 0.0
            reason = f"Thời lượng quá dài ({duration_sec:.1f}s > {self.max_duration_sec:.1f}s, chỉ nhận video dưới 20s)"
        else:
            score = min(15.0, 10.0 + ((duration_sec - self.min_duration_sec) / max(1.0, self.max_duration_sec - self.min_duration_sec)) * 5.0)
            reason = None

        return round(score, 1), reason

    def evaluate(self, video_path: str) -> Dict[str, Any]:
        """
        Đánh giá toàn diện chất lượng video đầu vào.
        
        Returns:
            dict chứa 'pass', 'score' (0-100), 'reasons', 'details', 'meta', 'eval_time_ms'
        """
        t0 = time.perf_counter()
        frames, meta = self.extract_sample_frames(video_path)

        if not frames or len(frames) < 2:
            return {
                'pass': False,
                'score': 0.0,
                'reasons': [meta.get('error', 'Không thể đọc đủ khung hình từ video')],
                'details': {},
                'meta': meta,
                'eval_time_ms': round((time.perf_counter() - t0) * 1000, 2)
            }

        reasons = []

        # 1. Đo độ nét
        sharp_score, avg_sharp, sharp_reason = self.evaluate_sharpness(frames)
        if sharp_reason:
            reasons.append(sharp_reason)

        # 2. Đo ánh sáng
        bright_score, avg_bright, bright_reason = self.evaluate_brightness(frames)
        if bright_reason:
            reasons.append(bright_reason)

        # 3. Đo nhân vật
        person_score, has_person, person_ratio, person_reason = self.evaluate_person(
            frames, meta.get('width', 0), meta.get('height', 0)
        )
        if person_reason:
            reasons.append(person_reason)

        # ⛔ HARD GATE: Nhân vật phải hiện diện và đạt diện tích tối thiểu (person_ratio >= min_person_ratio, mặc định 0.05)
        # Nếu không có người hoặc người quá nhỏ (< 5%), lập tức Hard-Reject trước khi tính motion/duration
        if not has_person or person_ratio < self.min_person_ratio:
            fail_reason = "Không phát hiện người trong khung hình" if not has_person else f"Nhân vật quá nhỏ ({person_ratio * 100:.1f}% < {self.min_person_ratio * 100:.1f}% khung hình)"
            reasons_list = [fail_reason]
            eval_time = (time.perf_counter() - t0) * 1000
            return {
                'pass': False,
                'score': 0.0,
                'reasons': reasons_list,
                'details': {
                    'sharpness_score': sharp_score,
                    'sharpness_val': avg_sharp,
                    'brightness_score': bright_score,
                    'brightness_val': avg_bright,
                    'person_score': person_score,
                    'has_person': has_person,
                    'person_ratio': person_ratio,
                    'motion_score': 0.0,
                    'motion_diff': 0.0,
                    'duration_score': 0.0,
                    'duration_sec': round(meta.get('duration', 0.0), 1)
                },
                'meta': meta,
                'eval_time_ms': round(eval_time, 2)
            }

        # 4. Đo chuyển động
        motion_score, motion_diff, motion_reason = self.evaluate_motion(frames)
        if motion_reason:
            reasons.append(motion_reason)

        # 5. Đo thời lượng
        duration_sec = meta.get('duration', 0.0)
        duration_score, duration_reason = self.evaluate_duration(duration_sec)
        if duration_reason:
            reasons.append(duration_reason)

        # Tổng điểm trên thang 100
        total_score = sharp_score + bright_score + person_score + motion_score + duration_score
        total_score = round(min(100.0, max(0.0, total_score)), 1)

        # Điều kiện ĐẠT (PASS):
        # 1. Tổng điểm >= pass_threshold (mặc định 60.0)
        # 2. BẮT BUỘC phải có người VÀ đạt tỷ lệ diện tích tối thiểu (has_person == True and person_ratio >= min_person_ratio)
        # 3. Không bị liệt vào danh sách ảnh tĩnh chết (motion_score > 0)
        # 4. Thời lượng hợp lệ: [min_duration_sec, max_duration_sec] (5s <= duration <= 20s)
        # 5. Số lý do lỗi không quá 1
        is_passed = (
            total_score >= self.pass_threshold and
            has_person and
            person_ratio >= self.min_person_ratio and
            motion_score > 0 and
            (self.min_duration_sec <= duration_sec <= self.max_duration_sec) and
            len(reasons) <= 1
        )

        eval_time = (time.perf_counter() - t0) * 1000

        return {
            'pass': is_passed,
            'score': total_score,
            'reasons': reasons,
            'details': {
                'sharpness_score': sharp_score,
                'sharpness_val': avg_sharp,
                'brightness_score': bright_score,
                'brightness_val': avg_bright,
                'person_score': person_score,
                'has_person': has_person,
                'person_ratio': person_ratio,
                'motion_score': motion_score,
                'motion_diff': motion_diff,
                'duration_score': duration_score,
                'duration_sec': round(duration_sec, 1)
            },
            'meta': meta,
            'eval_time_ms': round(eval_time, 2)
        }

    def clean_directory(self, input_dir: str, remove_rejected: bool = False) -> Dict[str, Any]:
        """
        Quét và đánh giá toàn bộ thư mục video đầu vào.
        """
        if not os.path.exists(input_dir):
            return {'error': f"Thư mục không tồn tại: {input_dir}"}

        mp4_files = [
            os.path.join(input_dir, f) for f in os.listdir(input_dir)
            if f.endswith('.mp4') and not f.startswith(('temp_', 'FINAL_'))
        ]

        print(f"\n🔍 Bắt đầu quét kiểm tra AI Quality Gate trên {len(mp4_files)} video trong '{input_dir}'...")

        passed_list = []
        rejected_list = []

        for video_path in mp4_files:
            fname = os.path.basename(video_path)
            res = self.evaluate(video_path)

            if res['pass']:
                passed_list.append((fname, res['score']))
                print(f"  ✅ [PASS] {fname:<35} | Điểm: {res['score']}/100 | Thời gian: {res['eval_time_ms']}ms")
            else:
                rejected_list.append((fname, res['score'], res['reasons']))
                reasons_str = "; ".join(res['reasons']) if res['reasons'] else "Điểm dưới ngưỡng"
                print(f"  ❌ [REJECT] {fname:<33} | Điểm: {res['score']}/100 | Lý do: {reasons_str}")

                if remove_rejected:
                    try:
                        os.remove(video_path)
                        print(f"     🗑️ Đã xóa video không đạt chuẩn: {fname}")
                    except Exception as e:
                        print(f"     ⚠️ Không thể xóa: {e}")

        total = len(mp4_files)
        pass_rate = (len(passed_list) / total * 100) if total > 0 else 0.0

        print("\n" + "=" * 70)
        print(f"📊 TỔNG KẾT AI VIDEO QUALITY GATE: {len(passed_list)}/{total} PASS ({pass_rate:.1f}% Pass Rate)")
        print("=" * 70)

        return {
            'total': total,
            'passed': len(passed_list),
            'rejected': len(rejected_list),
            'pass_rate': round(pass_rate, 1),
            'passed_videos': passed_list,
            'rejected_videos': rejected_list
        }


def main():
    parser = argparse.ArgumentParser(description="Pha 5: AI Video Quality Gate & Pre-Render Filter")
    parser.add_argument('--video', type=str, default=None, help="Đường dẫn tới 1 video cụ thể để đánh giá")
    parser.add_argument('--dir', type=str, default=None, help="Thư mục chứa video đầu vào cần quét")
    parser.add_argument('--clean', action='store_true', help="Tự động xóa các video bị REJECT")
    parser.add_argument('--threshold', type=float, default=60.0, help="Ngưỡng điểm tối thiểu để PASS (0-100)")
    parser.add_argument('--min-duration', type=float, default=5.0, help="Thời lượng tối thiểu (giây)")
    parser.add_argument('--max-duration', type=float, default=20.0, help="Thời lượng tối đa (giây)")

    args = parser.parse_args()

    gate = VideoQualityGate(
        pass_threshold=args.threshold,
        min_duration_sec=args.min_duration,
        max_duration_sec=args.max_duration
    )

    if args.video:
        res = gate.evaluate(args.video)
        print("\n" + "=" * 60)
        print(f"🎬 KẾT QUẢ ĐÁNH GIÁ CHẤT LƯỢNG: {os.path.basename(args.video)}")
        print("=" * 60)
        status = "✅ PASS (ĐẠT CHUẨN)" if res['pass'] else "❌ REJECT (LOẠI BỎ)"
        print(f"  Trạng thái:      {status}")
        print(f"  Tổng điểm:       {res['score']} / 100")
        print(f"  Thời gian đo:    {res['eval_time_ms']} ms")
        if res['reasons']:
            print(f"  Lý do loại bỏ:   {', '.join(res['reasons'])}")
        print("\n  Chi tiết điểm số:")
        for k, v in res['details'].items():
            print(f"    - {k:<20}: {v}")
        print("=" * 60)

    elif args.dir:
        gate.clean_directory(args.dir, remove_rejected=args.clean)
    else:
        # Mặc định quét thư mục 1_Input_Raw
        gate.clean_directory('1_Input_Raw', remove_rejected=args.clean)


if __name__ == '__main__':
    main()
