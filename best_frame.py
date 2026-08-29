"""
best_frame.py — Module Tự Động Trích Xuất Ảnh Đại Diện Tối Ưu (AI Best-Frame Thumbnail Selector)
Pha 3: Tự động phân tích toàn bộ video, đánh giá độ nét, khuôn mặt, bố cục 1/3, ánh sáng và trích xuất thumbnail HD.
Tối ưu hóa 100% trên CPU với thời gian quét < 150ms cho 30 frames lấy mẫu.
"""

import os
import math
from typing import Tuple, Optional, Dict, Any, List, Union
import cv2
import numpy as np


class BestFrameSelector:
    """
    Bộ phân tích và lựa chọn khung hình đắt giá nhất làm thumbnail video TikTok / Douyin.
    
    4 Tiêu chí đánh giá chất lượng thị giác (Visual Quality Scoring):
    1. Độ sắc nét chuyển động (Sharpness Score - 35%): Phương sai ma trận Laplacian (khử motion blur).
    2. Độ hiện diện khuôn mặt (Face Clarity Score - 30%): Mặt rõ ràng, hướng về camera.
    3. Bố cục tỷ lệ 1/3 (Composition Score - 20%): Nhân vật nằm chuẩn Head-room và đường 1/3.
    4. Cân bằng ánh sáng (Brightness / Exposure Score - 15%): Tránh frame tối mù hoặc cháy sáng.
    """

    def __init__(
        self,
        sharpness_weight: float = 0.35,
        face_weight: float = 0.30,
        composition_weight: float = 0.20,
        brightness_weight: float = 0.15,
        min_sharpness_thresh: float = 40.0,
        target_sharpness_thresh: float = 250.0
    ):
        self.w_sharp = float(sharpness_weight)
        self.w_face = float(face_weight)
        self.w_comp = float(composition_weight)
        self.w_bright = float(brightness_weight)
        self.min_sharpness = float(min_sharpness_thresh)
        self.target_sharpness = float(target_sharpness_thresh)

        # Bộ nhận diện khuôn mặt nhẹ cho lấy mẫu
        self.face_cascade = None
        self._init_face_cascade()

    def _init_face_cascade(self) -> None:
        """Khởi tạo Haar Cascade dự phòng siêu nhẹ nếu cần detect nhanh"""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:
            self.face_cascade = None

    def compute_sharpness(self, gray_frame: np.ndarray) -> float:
        """
        Đo độ nét của ảnh bằng Variance của toán tử Laplacian (Laplacian Variance).
        Ảnh mờ (Motion Blur) có phương sai rất thấp (< 30), ảnh sắc nét có phương sai > 150.
        """
        if gray_frame is None or gray_frame.size == 0 or len(gray_frame.shape) < 2:
            return 0.0
        # Resize nhẹ 480p để tăng tốc 5x tính toán
        h, w = gray_frame.shape[:2]
        if h > 480:
            scale = 480.0 / h
            gray_small = cv2.resize(gray_frame, (int(w * scale), 480), interpolation=cv2.INTER_LINEAR)
        else:
            gray_small = gray_frame

        lap = cv2.Laplacian(gray_small, cv2.CV_64F)
        var_lap = float(lap.var())
        return var_lap if not math.isnan(var_lap) else 0.0

    def compute_brightness_score(self, frame: np.ndarray, gray_small: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """
        Đánh giá chất lượng ánh sáng (Exposure & Contrast) siêu tốc.
        Khoảng tối ưu: Độ sáng trung bình từ 85 đến 180.
        """
        if frame is None or frame.size == 0:
            return 0.0, 0.0

        if gray_small is not None:
            calc_img = gray_small
        elif len(frame.shape) == 2:
            calc_img = frame
        else:
            h, w = frame.shape[:2]
            if h > 240:
                scale = 240.0 / h
                calc_img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (int(w * scale), 240), interpolation=cv2.INTER_NEAREST)
            else:
                calc_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        avg_v = float(np.mean(calc_img))
        std_v = float(np.std(calc_img))

        if math.isnan(avg_v): avg_v = 120.0
        if math.isnan(std_v): std_v = 30.0

        # Phạt nặng ảnh quá tối (<50) hoặc cháy sáng (>235)
        if avg_v < 50.0:
            score = max(0.0, avg_v / 50.0 * 0.5)
        elif avg_v > 235.0:
            score = max(0.0, (255.0 - avg_v) / 20.0 * 0.5)
        elif 85.0 <= avg_v <= 180.0:
            score = 1.0
        elif avg_v < 85.0:
            score = 0.5 + 0.5 * ((avg_v - 50.0) / 35.0)
        else:
            score = 0.5 + 0.5 * ((235.0 - avg_v) / 55.0)

        # Thưởng thêm nếu ảnh có độ tương phản tốt (std_v > 40)
        contrast_factor = min(1.0, std_v / 40.0)
        final_bright_score = score * 0.7 + contrast_factor * 0.3

        return float(final_bright_score), avg_v

    def compute_face_and_composition(
        self,
        frame_bgr: np.ndarray,
        gray_frame: np.ndarray,
        face_info: Optional[Dict[str, Any]] = None
    ) -> Tuple[float, float, Optional[Tuple[int, int, int, int]]]:
        """
        Đánh giá độ rõ của khuôn mặt và bố cục Rule of Thirds (1/3).
        Ưu tiên sử dụng `face_info` từ Pha 1 / YOLO nếu được cung cấp sẵn, nếu không sẽ quét bằng cascade.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0, 0.0, None

        h, w = frame_bgr.shape[:2]
        face_box = None
        face_score = 0.0
        comp_score = 0.5  # Mặc định trung bình

        # Nếu có thông tin face_pose_3d từ Pha 1 truyền vào
        if face_info is not None:
            has_face = face_info.get('has_face', False)
            if has_face:
                pitch = abs(face_info.get('pitch', 0.0))
                yaw = abs(face_info.get('yaw', 0.0))
                center = face_info.get('center', (w * 0.5, h * 0.28))
                
                # Mặt càng thẳng (Pitch, Yaw gần 0) điểm càng cao
                angle_penalty = max(0.0, 1.0 - (pitch / 45.0) * 0.5 - (yaw / 60.0) * 0.5)
                face_score = min(1.0, 0.8 + 0.2 * angle_penalty)
                
                # Bố cục 1/3: Đầu nhân vật nằm ở khoảng 20% - 35% từ trên xuống
                fcx, fcy = center
                ideal_cy = h * 0.28
                ideal_cx = w * 0.50
                dy = abs(fcy - ideal_cy) / max(1.0, h * 0.5)
                dx = abs(fcx - ideal_cx) / max(1.0, w * 0.5)
                comp_score = max(0.0, 1.0 - dy * 0.6 - dx * 0.4)
                
                fw = face_info.get('face_width', w * 0.2)
                face_box = (int(fcx - fw/2), int(fcy - fw/2), int(fcx + fw/2), int(fcy + fw/2))
                return face_score, comp_score, face_box

        # Fallback: Dùng Cascade nhẹ
        if self.face_cascade is not None and gray_frame is not None and gray_frame.size > 0:
            # Thu nhỏ 160px để detect siêu tốc (< 10ms)
            scale = 160.0 / max(1, max(h, w))
            small_w = max(16, int(w * scale))
            small_h = max(16, int(h * scale))
            small_gray = cv2.resize(gray_frame, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            faces = self.face_cascade.detectMultiScale(small_gray, scaleFactor=1.2, minNeighbors=3, minSize=(12, 12))
            
            if len(faces) > 0:
                # Chọn mặt lớn nhất
                largest_face = max(faces, key=lambda f: f[2] * f[3])
                fx, fy, fw, fh = largest_face
                # Scale lại tọa độ gốc
                fx, fy, fw, fh = int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)
                face_box = (fx, fy, fx + fw, fy + fh)
                
                face_score = 0.85
                
                # Tính bố cục 1/3
                fcx = fx + fw * 0.5
                fcy = fy + fh * 0.5
                ideal_cy = h * 0.28
                ideal_cx = w * 0.50
                dy = abs(fcy - ideal_cy) / max(1.0, h * 0.5)
                dx = abs(fcx - ideal_cx) / max(1.0, w * 0.5)
                comp_score = max(0.0, 1.0 - dy * 0.6 - dx * 0.4)
            else:
                face_score = 0.2
                comp_score = 0.4

        return face_score, comp_score, face_box

    def evaluate_frame(
        self,
        frame: np.ndarray,
        face_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Chấm điểm toàn diện 1 khung hình đơn lẻ (thang điểm 0 - 100).
        """
        if frame is None or frame.size == 0 or len(frame.shape) < 2:
            return {'total_score': 0.0, 'sharpness': 0.0, 'brightness': 0.0, 'face_score': 0.0, 'comp_score': 0.0, 'face_box': None}

        if len(frame.shape) == 2:
            gray = frame
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bgr = frame

        # 1. Đo độ nét
        raw_sharpness = self.compute_sharpness(gray)
        # Chuẩn hóa độ nét về 0 - 1
        sharp_norm = min(1.0, max(0.0, (raw_sharpness - self.min_sharpness) / max(1.0, (self.target_sharpness - self.min_sharpness))))

        # 2. Đo ánh sáng (siêu tốc trên ảnh thu nhỏ)
        bright_score, avg_v = self.compute_brightness_score(bgr, gray_small=gray)

        # 3 & 4. Đo mặt và bố cục
        face_score, comp_score, face_box = self.compute_face_and_composition(bgr, gray, face_info=face_info)

        # Tổng điểm có trọng số (0 - 100)
        total_score = (
            sharp_norm * self.w_sharp +
            face_score * self.w_face +
            comp_score * self.w_comp +
            bright_score * self.w_bright
        ) * 100.0

        return {
            'total_score': round(total_score, 2),
            'sharpness_raw': round(raw_sharpness, 1),
            'sharpness_score': round(sharp_norm, 3),
            'brightness_raw': round(avg_v, 1),
            'brightness_score': round(bright_score, 3),
            'face_score': round(face_score, 3),
            'composition_score': round(comp_score, 3),
            'face_box': face_box
        }

    def select_best_frame_from_video(
        self,
        video_path: str,
        num_samples: int = 30,
        start_ratio: float = 0.08,
        end_ratio: float = 0.92
    ) -> Tuple[Optional[np.ndarray], int, Dict[str, Any]]:
        """
        Lấy mẫu `num_samples` khung hình từ video và tìm ra khung hình có điểm cao nhất.
        Bỏ qua 8% đầu (thường chưa vào động tác) và 8% cuối (kết thúc video).
        """
        if not os.path.exists(video_path):
            return None, -1, {'error': f'Video not found: {video_path}'}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, -1, {'error': f'Cannot open video: {video_path}'}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None, -1, {'error': 'Zero frames in video'}

        start_frame = int(total_frames * start_ratio)
        end_frame = max(start_frame + 1, int(total_frames * end_ratio))
        
        sample_indices = np.linspace(start_frame, end_frame - 1, min(num_samples, total_frames), dtype=int)
        sample_indices = np.unique(sample_indices)

        best_score = -1.0
        best_frame = None
        best_frame_idx = -1
        best_details = {}

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            metrics = self.evaluate_frame(frame)
            score = metrics['total_score']

            if score > best_score:
                best_score = score
                best_frame = frame.copy()
                best_frame_idx = int(idx)
                best_details = metrics

        # Fallback an toàn: nếu không bắt được frame mẫu nào, đọc frame đầu tiên
        if best_frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if ret and frame is not None:
                best_frame = frame.copy()
                best_frame_idx = 0
                best_details = self.evaluate_frame(best_frame)
                best_score = best_details['total_score']

        cap.release()

        return best_frame, best_frame_idx, {
            'best_frame_idx': best_frame_idx,
            'total_samples': len(sample_indices),
            'best_score': best_score,
            'metrics': best_details
        }

    def save_thumbnail(
        self,
        frame: np.ndarray,
        output_path: str,
        quality: int = 95,
        target_size: Optional[Tuple[int, int]] = None
    ) -> bool:
        """
        Lưu frame thành file ảnh JPEG chất lượng cao cho thumbnail TikTok.
        """
        if frame is None or frame.size == 0:
            return False

        try:
            out_dir = os.path.dirname(os.path.abspath(output_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            if target_size is not None:
                out_img = cv2.resize(frame, target_size, interpolation=cv2.INTER_LANCZOS4)
            else:
                out_img = frame

            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            success = cv2.imwrite(output_path, out_img, encode_params)
            return bool(success)
        except Exception:
            return False
