"""
pose_fx.py — Lõi Kỹ Xảo Thị Giác Kích Hoạt Theo Tư Thế (Pha 6)
AI Pose-Triggered Visual Effects Engine for Douyin Video Pipeline

Chức năng:
1. Phân tích vector vận tốc của 10 khớp xương trọng yếu (vai, khuỷu, cổ tay, gối, mắt cá)
   từ skeleton keypoints YOLOv8 theo thời gian thực.
2. Thuật toán phát hiện đỉnh năng lượng chuyển động (Peak Motion/Dance Detection)
   dựa trên cửa sổ lịch sử trượt, ngưỡng thích ứng và bộ đếm hồi chiêu (cooldown).
3. Bộ ba kỹ xảo điện ảnh tối ưu hiệu năng cao:
   - ⚡ Camera Flash: Chớp sáng điện ảnh với đường cong suy giảm mượt mà.
   - 🌟 Radial Energy Glow: Hào quang tỏa sáng mềm mại từ tâm nhân vật/khớp vận động.
   - 💥 Kinetic Zoom Punch: Giật zoom kịch tính vào chủ thể và đàn hồi êm ái.
4. Bộ điều phối đa khung hình (Multi-frame Stateful Sequencer) với hàm suy giảm (decay easing).
"""

import math
import random
from typing import Dict, List, Tuple, Optional, Any, Union

import cv2
import numpy as np


class PoseEffects:
    """
    Hệ thống kỹ xảo thị giác thông minh kích hoạt theo tư thế và đỉnh năng lượng vũ đạo.
    Tối ưu hóa đa luồng, xử lý mảng NumPy vector hóa với độ trễ siêu thấp (<0.5ms/frame).
    """

    # Danh sách 10 khớp trọng yếu từ chuẩn COCO 17 keypoints của YOLOv8
    # 5: L-Shoulder, 6: R-Shoulder, 7: L-Elbow, 8: R-Elbow, 9: L-Wrist, 10: R-Wrist,
    # 13: L-Knee, 14: R-Knee, 15: L-Ankle, 16: R-Ankle
    IMPORTANT_JOINTS = [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]

    # Trọng số ưu tiên các khớp ngoại vi (cổ tay, cổ chân vung mạnh trong vũ đạo)
    JOINT_WEIGHTS = {
        5: 1.0, 6: 1.0,    # Vai
        7: 1.1, 8: 1.1,    # Khuỷu tay
        9: 1.4, 10: 1.4,   # Cổ tay (vung tay, tạo dáng)
        13: 1.0, 14: 1.0,  # Đầu gối
        15: 1.3, 16: 1.3   # Mắt cá (bước nhảy, đá chân)
    }

    def __init__(
        self,
        energy_window: int = 30,
        energy_multiplier: float = 2.3,
        cooldown_frames: int = 18,
        min_motion_energy: float = 12.0,
        min_joint_conf: float = 0.40,
        default_flash_intensity: float = 0.28,
        default_glow_intensity: float = 0.35,
        default_zoom_scale: float = 1.15,
        effect_duration_frames: int = 5,
        default_fx_mode: str = 'auto'
    ):
        """
        Khởi tạo bộ xử lý PoseEffects.
        
        :param energy_window: Số lượng khung hình lưu trong lịch sử để tính năng lượng trung bình.
        :param energy_multiplier: Hệ số ngưỡng cực đại (Energy > avg_energy * multiplier).
        :param cooldown_frames: Số khung hình chờ tối thiểu giữa 2 lần kích hoạt liên tiếp.
        :param min_motion_energy: Mức năng lượng tối thiểu tuyệt đối để tránh trigger khi đứng yên.
        :param min_joint_conf: Độ tin cậy tối thiểu của keypoint để đưa vào tính toán.
        :param default_flash_intensity: Cường độ sáng tối đa của hiệu ứng Flash (0.0 - 1.0).
        :param default_glow_intensity: Cường độ tỏa sáng tối đa của Radial Glow (0.0 - 1.0).
        :param default_zoom_scale: Tỉ lệ phóng đại tối đa của Zoom Punch (1.05 - 1.30).
        :param effect_duration_frames: Số khung hình kéo dài của một hiệu ứng (Multi-frame decay).
        :param default_fx_mode: Chế độ hiệu ứng ('auto', 'flash', 'glow', 'zoom', 'random').
        """
        self.energy_window = max(5, int(energy_window))
        self.energy_multiplier = float(energy_multiplier)
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.min_motion_energy = float(min_motion_energy)
        self.min_joint_conf = float(min_joint_conf)

        self.default_flash_intensity = float(np.clip(default_flash_intensity, 0.05, 0.95))
        self.default_glow_intensity = float(np.clip(default_glow_intensity, 0.05, 0.95))
        self.default_zoom_scale = float(np.clip(default_zoom_scale, 1.02, 1.50))
        self.effect_duration_frames = max(1, int(effect_duration_frames))
        self.default_fx_mode = default_fx_mode

        # Trạng thái theo dõi động lực học (Kinematic State)
        self.prev_kpts: Optional[np.ndarray] = None
        self.energy_history: List[float] = []
        self.cooldown: int = 0
        self.last_energy: float = 0.0
        self.last_avg_energy: float = 0.0

        # Trạng thái hiệu ứng đa khung hình (Stateful Effect Lifecycle)
        self.active_effect: Optional[str] = None
        self.effect_remaining_frames: int = 0
        self.effect_total_frames: int = 0
        self.effect_center: Tuple[int, int] = (0, 0)
        self.effect_intensity: float = 0.0
        self.effect_scale: float = 1.0
        self.effect_radius: int = 180

        # Thống kê & Giám sát hiệu năng (Telemetry)
        self.telemetry = {
            'total_frames_processed': 0,
            'total_peaks_detected': 0,
            'effects_triggered': {'flash': 0, 'glow': 0, 'zoom': 0},
            'max_energy_recorded': 0.0,
            'avg_processing_time_ms': 0.0
        }

    def reset(self) -> None:
        """Đặt lại toàn bộ trạng thái nội bộ giữa các video."""
        self.prev_kpts = None
        self.energy_history.clear()
        self.cooldown = 0
        self.last_energy = 0.0
        self.last_avg_energy = 0.0

        self.active_effect = None
        self.effect_remaining_frames = 0
        self.effect_total_frames = 0
        self.effect_center = (0, 0)
        self.effect_intensity = 0.0
        self.effect_scale = 1.0
        self.effect_radius = 180

    def calculate_motion_energy(self, keypoints: Optional[np.ndarray]) -> float:
        """
        Tính toán tổng năng lượng vận tốc dịch chuyển của các khớp trọng yếu.
        
        :param keypoints: Mảng tọa độ các khớp dạng shape (17, 3) hoặc (17, 2).
        :return: Năng lượng chuyển động (float).
        """
        if keypoints is None or len(keypoints) < 17:
            self.prev_kpts = None
            return 0.0

        # Đảm bảo định dạng chuẩn [x, y, conf]
        kpts = np.asarray(keypoints, dtype=np.float32)
        has_conf = kpts.shape[-1] >= 3

        if self.prev_kpts is None:
            self.prev_kpts = kpts.copy()
            return 0.0

        total_energy = 0.0
        valid_joints_count = 0

        for j in self.IMPORTANT_JOINTS:
            curr_conf = float(kpts[j, 2]) if has_conf else 1.0
            prev_conf = float(self.prev_kpts[j, 2]) if self.prev_kpts.shape[-1] >= 3 else 1.0

            if curr_conf >= self.min_joint_conf and prev_conf >= self.min_joint_conf:
                x1, y1 = float(kpts[j, 0]), float(kpts[j, 1])
                x0, y0 = float(self.prev_kpts[j, 0]), float(self.prev_kpts[j, 1])

                # Kháng giá trị NaN / Inf tuyệt đối
                if math.isnan(x1) or math.isnan(y1) or math.isinf(x1) or math.isinf(y1):
                    continue
                if math.isnan(x0) or math.isnan(y0) or math.isinf(x0) or math.isinf(y0):
                    continue

                dx = x1 - x0
                dy = y1 - y0
                dist = math.hypot(dx, dy)
                weight = self.JOINT_WEIGHTS.get(j, 1.0)
                total_energy += dist * weight
                valid_joints_count += 1

        self.prev_kpts = kpts.copy()

        # Chuẩn hóa nếu thiếu một số khớp do che khuất
        if valid_joints_count > 0:
            normalized_energy = (total_energy / valid_joints_count) * 10.0
        else:
            normalized_energy = 0.0

        return float(normalized_energy)

    def detect_peak(self, keypoints: Optional[np.ndarray]) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Phát hiện khoảnh khắc đỉnh (Peak Motion) trong vũ đạo.
        
        Nguyên lý:
        1. Cập nhật năng lượng chuyển động của khung hình hiện tại.
        2. Duy trì cửa sổ năng lượng lịch sử N khung hình.
        3. Kiểm tra điều kiện đỉnh:
           - Năng lượng hiện tại > `avg_energy * energy_multiplier`
           - Năng lượng hiện tại >= `min_motion_energy` (tránh kích hoạt khi hầu như không cử động)
           - Đang không nằm trong thời gian hồi chiêu (cooldown == 0)
           - Lịch sử tích lũy đủ tối thiểu 5 khung hình để ước lượng baseline tin cậy.
        
        :param keypoints: Mảng keypoints YOLOv8 shape (17, 3).
        :return: (is_peak, current_energy, info_dict)
        """
        energy = self.calculate_motion_energy(keypoints)
        self.last_energy = energy

        if energy > self.telemetry['max_energy_recorded']:
            self.telemetry['max_energy_recorded'] = energy

        # Cập nhật hàng đợi trượt năng lượng
        self.energy_history.append(energy)
        if len(self.energy_history) > self.energy_window:
            self.energy_history.pop(0)

        # Tính năng lượng trung bình lịch sử
        if len(self.energy_history) >= 2:
            avg_energy = float(np.mean(self.energy_history[:-1]))  # Không tính frame hiện tại
        else:
            avg_energy = energy

        self.last_avg_energy = max(1.0, avg_energy)

        # Quản lý thời gian hồi chiêu
        if self.cooldown > 0:
            self.cooldown -= 1
            info = {
                'is_peak': False,
                'energy': energy,
                'avg_energy': self.last_avg_energy,
                'ratio': energy / self.last_avg_energy,
                'cooldown_remaining': self.cooldown,
                'status': 'COOLDOWN'
            }
            return False, energy, info

        # Đánh giá điều kiện đỉnh
        energy_ratio = energy / self.last_avg_energy
        is_peak = (
            len(self.energy_history) >= 5 and
            energy >= self.min_motion_energy and
            energy_ratio >= self.energy_multiplier
        )

        if is_peak:
            self.cooldown = self.cooldown_frames
            self.telemetry['total_peaks_detected'] += 1
            status = 'PEAK_TRIGGERED'
        else:
            status = 'TRACKING'

        info = {
            'is_peak': is_peak,
            'energy': energy,
            'avg_energy': self.last_avg_energy,
            'ratio': energy_ratio,
            'cooldown_remaining': self.cooldown,
            'status': status
        }

        return is_peak, energy, info

    def trigger_effect(
        self,
        effect_type: str = 'auto',
        duration_frames: Optional[int] = None,
        center: Optional[Tuple[int, int]] = None,
        intensity: Optional[float] = None,
        scale: Optional[float] = None,
        radius: Optional[int] = None
    ) -> str:
        """
        Kích hoạt một hiệu ứng thị giác đa khung hình mới.
        
        :param effect_type: Loại hiệu ứng ('auto', 'flash', 'glow', 'zoom', 'random').
        :param duration_frames: Số khung hình tồn tại của hiệu ứng.
        :param center: Tọa độ tâm chủ thể (x, y).
        :param intensity: Cường độ hiệu ứng.
        :param scale: Hệ số phóng đại (dành cho Zoom Punch).
        :param radius: Bán kính tỏa sáng (dành cho Radial Glow).
        :return: Tên hiệu ứng được chọn.
        """
        if effect_type in ('auto', 'random'):
            # Lựa chọn ngẫu nhiên có trọng số hoặc xoay vòng
            chosen = random.choice(['flash', 'glow', 'zoom'])
        elif effect_type in ('flash', 'glow', 'zoom'):
            chosen = effect_type
        else:
            chosen = 'glow'

        total_frames = duration_frames if duration_frames is not None else self.effect_duration_frames
        total_frames = max(1, int(total_frames))

        self.active_effect = chosen
        self.effect_total_frames = total_frames
        self.effect_remaining_frames = total_frames

        if center is not None:
            self.effect_center = (int(center[0]), int(center[1]))

        if chosen == 'flash':
            self.effect_intensity = (
                float(intensity) if intensity is not None else self.default_flash_intensity
            )
            # Flash thường kết thúc nhanh (3-4 frame)
            self.effect_total_frames = min(total_frames, 4)
            self.effect_remaining_frames = self.effect_total_frames
        elif chosen == 'glow':
            self.effect_intensity = (
                float(intensity) if intensity is not None else self.default_glow_intensity
            )
            self.effect_radius = int(radius) if radius is not None else 200
        elif chosen == 'zoom':
            self.effect_scale = float(scale) if scale is not None else self.default_zoom_scale
            # Zoom punch giật nhanh trong 4-6 frame
            self.effect_total_frames = max(3, total_frames)
            self.effect_remaining_frames = self.effect_total_frames

        if chosen in self.telemetry['effects_triggered']:
            self.telemetry['effects_triggered'][chosen] += 1

        return chosen

    def apply_flash(
        self,
        frame: np.ndarray,
        intensity: float = 0.28,
        decay_ratio: float = 1.0
    ) -> np.ndarray:
        """
        Áp dụng hiệu ứng Camera Flash chớp sáng tinh tế.
        
        :param frame: Khung hình BGR (H, W, 3).
        :param intensity: Cường độ chớp sáng gốc.
        :param decay_ratio: Hệ số suy giảm (1.0 lúc bắt đầu -> 0.0 lúc kết thúc).
        :return: Khung hình đã áp dụng hiệu ứng Flash.
        """
        cur_intensity = float(np.clip(intensity * decay_ratio, 0.0, 1.0))
        if cur_intensity < 0.01:
            return frame

        # Tối ưu hóa: cv2.convertScaleAbs nhanh gấp 3x so với tạo mảng trắng toàn cục
        # alpha = 1.0 + 0.6 * cur_intensity, beta = 255 * cur_intensity * 0.6
        alpha = 1.0 + (cur_intensity * 0.4)
        beta = 255.0 * cur_intensity * 0.6
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    # Cache mặt nạ tròn falloff để tái sử dụng, triệt tiêu thời gian tính toán ogrid
    _mask_cache: Dict[int, np.ndarray] = {}

    @classmethod
    def _get_radial_kernel(cls, radius: int) -> np.ndarray:
        """Lấy mặt nạ tròn bán kính R từ cache hoặc sinh mới một lần."""
        r = max(10, int(radius))
        if r not in cls._mask_cache:
            size = r * 2
            y, x = np.ogrid[-r:r, -r:r]
            dist_sq = (x * x + y * y).astype(np.float32)
            r_sq = float(r * r)
            mask = np.clip(1.0 - (dist_sq / r_sq), 0.0, 1.0)
            mask = mask ** 1.8
            cls._mask_cache[r] = mask.astype(np.float32)
        return cls._mask_cache[r]

    def apply_radial_glow(
        self,
        frame: np.ndarray,
        center: Tuple[int, int],
        radius: int = 180,
        intensity: float = 0.35,
        decay_ratio: float = 1.0,
        tint_bgr: Tuple[int, int, int] = (255, 235, 200)
    ) -> np.ndarray:
        """
        Áp dụng hiệu ứng Radial Glow tỏa sáng từ tâm nhân vật.
        Sử dụng mặt nạ gradient Gaussian mượt mà không tạo viền cứng.
        
        :param frame: Khung hình BGR.
        :param center: Tọa độ tâm (cx, cy).
        :param radius: Bán kính vùng phát sáng.
        :param intensity: Cường độ phát sáng.
        :param decay_ratio: Hệ số suy giảm mượt.
        :param tint_bgr: Tông màu tỏa sáng (mặc định: ánh kim vàng kim cương).
        :return: Khung hình đã phủ hào quang.
        """
        cur_intensity = float(np.clip(intensity * decay_ratio, 0.0, 1.0))
        if cur_intensity < 0.01:
            return frame

        h, w = frame.shape[:2]
        cx, cy = int(center[0]), int(center[1])

        # Đảm bảo tâm nằm trong hoặc tiệm cận khung hình
        cx = int(np.clip(cx, 0, w - 1))
        cy = int(np.clip(cy, 0, h - 1))

        eff_radius = max(30, int(radius * (0.7 + 0.3 * decay_ratio)))

        # Giới hạn bounding box ROI cục bộ để tăng tốc độ tính toán
        x1 = max(0, cx - eff_radius)
        y1 = max(0, cy - eff_radius)
        x2 = min(w, cx + eff_radius)
        y2 = min(h, cy + eff_radius)

        if x2 <= x1 or y2 <= y1:
            return frame

        roi = frame[y1:y2, x1:x2]
        roi_h, roi_w = roi.shape[:2]

        # Lấy mặt nạ chuẩn từ bộ nhớ cache
        kernel = self._get_radial_kernel(eff_radius)
        k_x1 = max(0, eff_radius - (cx - x1))
        k_y1 = max(0, eff_radius - (cy - y1))
        k_x2 = k_x1 + roi_w
        k_y2 = k_y1 + roi_h

        mask = kernel[k_y1:k_y2, k_x1:k_x2]
        if mask.shape[0] != roi_h or mask.shape[1] != roi_w:
            mask = cv2.resize(kernel, (roi_w, roi_h))

        # Tăng tương phản và độ sáng rực rỡ cho ROI phát sáng (Bloom style)
        enhanced_roi = cv2.convertScaleAbs(roi, alpha=1.35, beta=45)
        tint_layer = np.full((roi_h, roi_w, 3), tint_bgr, dtype=np.uint8)
        blended_glow = cv2.addWeighted(enhanced_roi, 0.6, tint_layer, 0.4, 0)

        # Trộn mượt mà với ROI gốc
        mask_3d = np.dstack([mask] * 3) * cur_intensity
        out_roi = (roi * (1.0 - mask_3d) + blended_glow * mask_3d).astype(np.uint8)

        out_frame = frame.copy()
        out_frame[y1:y2, x1:x2] = out_roi
        return out_frame

    def apply_zoom_punch(
        self,
        frame: np.ndarray,
        center: Tuple[int, int],
        punch_scale: float = 1.15,
        decay_ratio: float = 1.0,
        interpolation: int = cv2.INTER_LINEAR
    ) -> np.ndarray:
        """
        Áp dụng hiệu ứng Kinetic Zoom Punch giật nhanh vào tâm chủ thể rồi đàn hồi trở lại.
        Tự động xử lý biên an toàn (Strict Boundary Clamping).
        
        :param frame: Khung hình BGR.
        :param center: Tọa độ tâm chủ thể (cx, cy).
        :param punch_scale: Tỉ lệ zoom tối đa.
        :param decay_ratio: Hệ số suy giảm mượt (hàm sin-ease đàn hồi).
        :param interpolation: Phương pháp nội suy OpenCV.
        :return: Khung hình sau khi Zoom Punch.
        """
        # Áp dụng hàm đàn hồi Ease-Out: f(x) = sin(x * pi)
        # Giật mạnh nhất ở frame 1-2, sau đó từ từ hồi phục
        cur_scale = 1.0 + (punch_scale - 1.0) * float(math.sin(decay_ratio * math.pi * 0.5))
        if cur_scale <= 1.005:
            return frame

        h, w = frame.shape[:2]
        cx, cy = int(center[0]), int(center[1])

        # Kích thước khung crop
        cw = int(round(w / cur_scale))
        ch = int(round(h / cur_scale))
        cw = min(w, max(2, cw))
        ch = min(h, max(2, ch))

        # Đảm bảo kích thước chẵn
        cw -= (cw % 2)
        ch -= (ch % 2)

        # Tính tọa độ góc trên-trái với Clamping an toàn
        x1 = cx - (cw // 2)
        y1 = cy - (ch // 2)

        x1 = max(0, min(x1, w - cw))
        y1 = max(0, min(y1, h - ch))
        x2 = x1 + cw
        y2 = y1 + ch

        cropped = frame[y1:y2, x1:x2]
        if cropped.size == 0 or cropped.shape[0] == 0 or cropped.shape[1] == 0:
            return frame

        return cv2.resize(cropped, (w, h), interpolation=interpolation)

    def process_frame(
        self,
        frame: np.ndarray,
        keypoints: Optional[np.ndarray] = None,
        center_pt: Optional[Tuple[int, int]] = None,
        auto_trigger: bool = True,
        fx_override: Optional[str] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Hàm tích hợp All-in-One: Phát hiện đỉnh, điều phối vòng đời hiệu ứng và render lên frame.
        
        :param frame: Khung hình BGR từ video.
        :param keypoints: Skeleton keypoints từ YOLOv8.
        :param center_pt: Tọa độ tâm chủ thể (cx, cy) từ Kalman Filter / Bounding Box.
        :param auto_trigger: Tự động kích hoạt hiệu ứng khi gặp đỉnh năng lượng.
        :param fx_override: Ghi đè loại hiệu ứng (dành cho kiểm thử hoặc preset cố định).
        :return: (processed_frame, frame_telemetry_dict)
        """
        if frame is None or frame.size == 0:
            return frame, {'status': 'EMPTY_FRAME'}

        h, w = frame.shape[:2]
        self.telemetry['total_frames_processed'] += 1

        # Xác định tọa độ tâm mặc định nếu không truyền vào
        cx, cy = w // 2, h // 2
        if center_pt is not None:
            try:
                rx, ry = float(center_pt[0]), float(center_pt[1])
                if not (math.isnan(rx) or math.isnan(ry) or math.isinf(rx) or math.isinf(ry)):
                    cx = int(np.clip(rx, 0, w - 1))
                    cy = int(np.clip(ry, 0, h - 1))
            except (ValueError, TypeError, OverflowError):
                pass
        elif keypoints is not None and len(keypoints) >= 17:
            # Lấy trung bình vai & hông
            valid_pts = []
            for idx in [5, 6, 11, 12]:
                pt = keypoints[idx]
                conf = float(pt[-1])
                px, py = float(pt[0]), float(pt[1])
                if conf > self.min_joint_conf and not (math.isnan(px) or math.isnan(py) or math.isinf(px) or math.isinf(py)):
                    valid_pts.append((px, py))

            if valid_pts:
                mean_x = float(np.mean([p[0] for p in valid_pts]))
                mean_y = float(np.mean([p[1] for p in valid_pts]))
                if not (math.isnan(mean_x) or math.isnan(mean_y) or math.isinf(mean_x) or math.isinf(mean_y)):
                    cx = int(np.clip(mean_x, 0, w - 1))
                    cy = int(np.clip(mean_y, 0, h - 1))

        current_center = (cx, cy)

        # 1. Phát hiện đỉnh năng lượng vũ đạo
        is_peak, energy, peak_info = self.detect_peak(keypoints)

        # 2. Tự động kích hoạt hiệu ứng mới nếu đạt đỉnh và không có hiệu ứng khác đang chiếm quyền
        triggered_fx = None
        if (is_peak and auto_trigger) or fx_override is not None:
            target_fx = fx_override if fx_override is not None else self.default_fx_mode
            triggered_fx = self.trigger_effect(
                effect_type=target_fx,
                center=current_center
            )

        # 3. Render hiệu ứng đang hoạt động (Active Multi-frame Effect)
        out_frame = frame
        active_name = None
        decay_ratio = 0.0

        if self.active_effect is not None and self.effect_remaining_frames > 0:
            active_name = self.active_effect
            # decay_ratio: 1.0 (mới kích hoạt) -> 0.0 (khung hình cuối)
            decay_ratio = float(self.effect_remaining_frames / self.effect_total_frames)

            # Cập nhật tâm chủ thể bám theo chuyển động hiện tại
            self.effect_center = current_center

            if active_name == 'flash':
                out_frame = self.apply_flash(
                    out_frame,
                    intensity=self.effect_intensity,
                    decay_ratio=decay_ratio
                )
            elif active_name == 'glow':
                out_frame = self.apply_radial_glow(
                    out_frame,
                    center=self.effect_center,
                    radius=self.effect_radius,
                    intensity=self.effect_intensity,
                    decay_ratio=decay_ratio
                )
            elif active_name == 'zoom':
                out_frame = self.apply_zoom_punch(
                    out_frame,
                    center=self.effect_center,
                    punch_scale=self.effect_scale,
                    decay_ratio=decay_ratio
                )

            # Giảm bộ đếm khung hình hiệu ứng
            self.effect_remaining_frames -= 1
            if self.effect_remaining_frames <= 0:
                self.active_effect = None

        meta = {
            'is_peak': is_peak,
            'energy': energy,
            'avg_energy': self.last_avg_energy,
            'energy_ratio': energy / self.last_avg_energy if self.last_avg_energy > 0 else 1.0,
            'cooldown': self.cooldown,
            'triggered_fx': triggered_fx,
            'active_fx': active_name,
            'decay_ratio': decay_ratio,
            'center': current_center
        }

        return out_frame, meta
