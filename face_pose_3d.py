"""
face_pose_3d.py — Module ước lượng góc xoay 3D khuôn mặt & Biến dạng mặt nạ phối cảnh 3D
Phiên bản 2.0: Sửa chuẩn hệ tọa độ 3D Euler + Cascaded Full-frame & Head ROI Tracking.
"""

from typing import Optional, Dict, Tuple, Any, List
import math
import sys
import os
import argparse
import time
import cv2
import numpy as np

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Import mediapipe an toàn
try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
except Exception:
    mp = None
    mp_face_mesh = None


# =====================================================================
# CẤU HÌNH VÀ HẰNG SỐ MÔ HÌNH 3D
# =====================================================================
# Mô hình 3D chuẩn khuôn mặt người (Anthropometric 3D Model trong hệ tọa độ Camera OpenCV: X phải, Y xuống, Z trước)
# Gốc tọa độ (0,0,0) tại chóp mũi
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # Chóp mũi (Nose tip - idx 1)
    (0.0, 330.0, 65.0),        # Cằm (Chin - idx 152: Y dương hướng xuống, Z lùi sau)
    (-225.0, -170.0, 135.0),   # Đuôi mắt trái (Left eye corner - idx 33: Y âm hướng lên, Z lùi sau)
    (225.0, -170.0, 135.0),    # Đuôi mắt phải (Right eye corner - idx 263: Y âm hướng lên, Z lùi sau)
    (-150.0, 150.0, 125.0),    # Khóe miệng trái (Left mouth corner - idx 61: Y dương hướng xuống, Z lùi sau)
    (150.0, 150.0, 125.0)      # Khóe miệng phải (Right mouth corner - idx 291: Y dương hướng xuống, Z lùi sau)
], dtype=np.float64)

# Danh sách index landmark tương ứng của MediaPipe FaceMesh
LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

# Giới hạn góc cực đại an toàn (tránh méo hình khi nhân vật quay quá đà)
DEFAULT_MAX_PITCH = 35.0
DEFAULT_MAX_YAW = 45.0
DEFAULT_MAX_ROLL = 45.0
DEFAULT_SMOOTH_FACTOR = 0.35
DEFAULT_BASE_SCALE = 1.5


class FacePose3D:
    """
    Ước lượng góc xoay 3D khuôn mặt (Pitch, Yaw, Roll) từ ảnh BGR.
    Hỗ trợ cơ chế đa tầng:
    - Tầng 1: Full-frame FaceMesh với inference scale tối ưu
    - Tầng 2: Guided Head ROI FaceMesh (phóng to vùng đầu khi người ở xa/toàn thân)
    """
    def __init__(
        self,
        min_detection_confidence: float = 0.25,
        min_tracking_confidence: float = 0.25,
        smooth_factor: float = DEFAULT_SMOOTH_FACTOR,
        infer_width: int = 480
    ):
        self.available: bool = mp_face_mesh is not None
        self.face_mesh = None
        self.infer_width: int = infer_width
        self.smooth_factor: float = smooth_factor
        self.prev_pose: Optional[Dict[str, Any]] = None

        if self.available:
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )

    def reset(self) -> None:
        """Reset bộ nhớ làm mượt EMA khi bắt đầu video mới"""
        self.prev_pose = None

    def _solve_pnP_from_landmarks(
        self,
        image_points: np.ndarray,
        frame_w: int,
        frame_h: int
    ) -> Optional[Tuple[float, float, float, Tuple[float, float], float, Tuple[float, float]]]:
        """Giải PnP từ 6 điểm 2D trên kích thước gốc của frame"""
        focal_length = float(frame_w)
        center_cam = (frame_w / 2.0, frame_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center_cam[0]],
            [0, focal_length, center_cam[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, _ = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        rot_mat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)

        raw_pitch = float(angles[0])
        raw_yaw = float(angles[1])
        raw_roll = float(angles[2])

        # Khử nhánh đối xứng 180 độ của Euler decomposition
        if raw_roll > 90.0:
            raw_roll -= 180.0
            raw_pitch = 180.0 - raw_pitch if raw_pitch > 0 else -180.0 - raw_pitch
            raw_yaw = 180.0 - raw_yaw if raw_yaw > 0 else -180.0 - raw_yaw
        elif raw_roll < -90.0:
            raw_roll += 180.0
            raw_pitch = 180.0 - raw_pitch if raw_pitch > 0 else -180.0 - raw_pitch
            raw_yaw = 180.0 - raw_yaw if raw_yaw > 0 else -180.0 - raw_yaw

        if raw_pitch > 90.0:
            raw_pitch = 180.0 - raw_pitch
        elif raw_pitch < -90.0:
            raw_pitch = -180.0 - raw_pitch

        if raw_yaw > 90.0:
            raw_yaw = 180.0 - raw_yaw
        elif raw_yaw < -90.0:
            raw_yaw = -180.0 - raw_yaw

        pt_left_eye = image_points[2]
        pt_right_eye = image_points[3]
        pt_nose = image_points[0]
        pt_chin = image_points[1]

        face_width = float(np.linalg.norm(pt_left_eye - pt_right_eye) * 2.2)
        center_x = float((pt_left_eye[0] + pt_right_eye[0]) / 2.0)
        center_y = float((pt_nose[1] + pt_chin[1]) / 2.0 - face_width * 0.15)

        return raw_pitch, raw_yaw, raw_roll, (center_x, center_y), face_width, (float(pt_nose[0]), float(pt_nose[1]))

    def estimate(
        self,
        frame_bgr: np.ndarray,
        head_roi: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Ước lượng 3D Face Pose từ frame BGR.
        Tham số:
        - frame_bgr: Khung hình gốc
        - head_roi: Tọa độ (x1, y1, x2, y2) vùng đầu từ YOLO (nếu có) để kích hoạt Tầng 2
        """
        if not self.available or self.face_mesh is None:
            return None

        h, w = frame_bgr.shape[:2]
        landmarks = None
        mode = "3d_full"

        # --- TẦNG 1: Full-frame inference ---
        if self.infer_width and w > self.infer_width:
            scale = self.infer_width / float(w)
            infer_h = int(h * scale)
            infer_frame = cv2.resize(frame_bgr, (self.infer_width, infer_h), interpolation=cv2.INTER_LINEAR)
            frame_rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(frame_rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            image_points = np.empty((6, 2), dtype=np.float64)
            for i, idx in enumerate(LANDMARK_INDICES):
                lm = landmarks[idx]
                image_points[i, 0] = lm.x * w
                image_points[i, 1] = lm.y * h
        elif head_roi is not None:
            # --- TẦNG 2: Guided Head ROI FaceMesh ---
            rx1, ry1, rx2, ry2 = head_roi
            rx1 = max(0, rx1)
            ry1 = max(0, ry1)
            rx2 = min(w, rx2)
            ry2 = min(h, ry2)
            roi_w = rx2 - rx1
            roi_h = ry2 - ry1

            if roi_w > 20 and roi_h > 20:
                crop = frame_bgr[ry1:ry2, rx1:rx2]
                roi_resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
                res_roi = self.face_mesh.process(roi_rgb)
                if res_roi.multi_face_landmarks:
                    mode = "3d_roi"
                    roi_lms = res_roi.multi_face_landmarks[0].landmark
                    image_points = np.empty((6, 2), dtype=np.float64)
                    for i, idx in enumerate(LANDMARK_INDICES):
                        lm = roi_lms[idx]
                        image_points[i, 0] = rx1 + lm.x * roi_w
                        image_points[i, 1] = ry1 + lm.y * roi_h
                else:
                    return None
            else:
                return None
        else:
            return None

        # Giải bài toán PnP
        pnp_res = self._solve_pnP_from_landmarks(image_points, w, h)
        if pnp_res is None:
            return None

        pitch, yaw, roll, center, face_width, nose_tip = pnp_res

        current_pose = {
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll,
            'center': center,
            'face_width': face_width,
            'nose_tip': nose_tip,
            'mode': mode
        }

        # Làm mượt chuyển động thích ứng (Adaptive EMA)
        if self.prev_pose is not None:
            sf = self.smooth_factor
            current_pose['pitch'] = self.prev_pose['pitch'] * (1 - sf) + current_pose['pitch'] * sf
            current_pose['yaw'] = self.prev_pose['yaw'] * (1 - sf) + current_pose['yaw'] * sf
            current_pose['roll'] = self.prev_pose['roll'] * (1 - sf) + current_pose['roll'] * sf

            p_cx, p_cy = self.prev_pose['center']
            smooth_cx = p_cx * (1 - sf) + center[0] * sf
            smooth_cy = p_cy * (1 - sf) + center[1] * sf
            current_pose['center'] = (smooth_cx, smooth_cy)
            current_pose['face_width'] = self.prev_pose['face_width'] * (1 - sf) + face_width * sf

        self.prev_pose = current_pose
        return current_pose


def warp_mask_3d(
    mask_img: np.ndarray,
    pitch: float,
    yaw: float,
    roll: float,
    target_width: float,
    target_height: Optional[float] = None,
    max_yaw: float = DEFAULT_MAX_YAW,
    max_pitch: float = DEFAULT_MAX_PITCH,
    max_roll: float = DEFAULT_MAX_ROLL
) -> Tuple[Optional[np.ndarray], float, float]:
    """
    Biến dạng phối cảnh 3D trực tiếp từ ảnh gốc (Single-Pass Homography Warping).
    Trả về: (warped_mask, offset_x, offset_y)
    """
    if mask_img is None or mask_img.shape[2] != 4:
        return None, 0.0, 0.0

    orig_h, orig_w = mask_img.shape[:2]
    aspect_ratio = orig_h / float(orig_w)
    mw = max(10.0, float(target_width))
    mh = max(10.0, mw * aspect_ratio if target_height is None else float(target_height))

    # Giới hạn góc cực đại an toàn
    c_pitch = float(np.clip(pitch, -max_pitch, max_pitch))
    c_yaw = float(np.clip(yaw, -max_yaw, max_yaw))
    c_roll = float(np.clip(roll, -max_roll, max_roll))

    # 4 góc gốc trên ảnh mask_img ban đầu
    src_pts = np.array([
        [0.0, 0.0],
        [float(orig_w), 0.0],
        [float(orig_w), float(orig_h)],
        [0.0, float(orig_h)]
    ], dtype=np.float32)

    # 4 đỉnh 3D mục tiêu sau khi scale
    half_w = mw / 2.0
    half_h = mh / 2.0
    corners_3d = np.array([
        [-half_w, -half_h, 0.0],  # Top-Left
        [half_w, -half_h, 0.0],   # Top-Right
        [half_w, half_h, 0.0],    # Bottom-Right
        [-half_w, half_h, 0.0]    # Bottom-Left
    ], dtype=np.float64)

    # Ma trận xoay Euler theo Pitch (X), Yaw (Y), Roll (Z)
    rad_x = math.radians(c_pitch)
    rad_y = math.radians(-c_yaw)  # Đảo dấu yaw cho đúng hướng quay camera
    rad_z = math.radians(c_roll)

    cos_x, sin_x = math.cos(rad_x), math.sin(rad_x)
    cos_y, sin_y = math.cos(rad_y), math.sin(rad_y)
    cos_z, sin_z = math.cos(rad_z), math.sin(rad_z)

    Rx = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]])
    Ry = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    Rz = np.array([[cos_z, -sin_z, 0], [sin_z, cos_z, 0], [0, 0, 1]])

    # R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx
    rotated_corners = (R @ corners_3d.T).T

    # Phép chiếu phối cảnh 3D -> 2D
    focal_d = max(mw, mh) * 2.0
    dst_pts = np.empty((4, 2), dtype=np.float32)
    for i in range(4):
        x, y, z = rotated_corners[i]
        factor = focal_d / (focal_d + z)
        dst_pts[i, 0] = x * factor + half_w
        dst_pts[i, 1] = y * factor + half_h

    # Bounding box mới sau khi biến dạng
    min_x = float(np.min(dst_pts[:, 0]))
    max_x = float(np.max(dst_pts[:, 0]))
    min_y = float(np.min(dst_pts[:, 1]))
    max_y = float(np.max(dst_pts[:, 1]))

    out_w = max(1, int(math.ceil(max_x - min_x)))
    out_h = max(1, int(math.ceil(max_y - min_y)))

    # Tịnh tiến dst_pts về gốc (0, 0)
    dst_pts[:, 0] -= min_x
    dst_pts[:, 1] -= min_y

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped_mask = cv2.warpPerspective(
        mask_img,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    return warped_mask, min_x, min_y


def overlay_mask_3d(
    frame: np.ndarray,
    mask_img: np.ndarray,
    pose_info: Dict[str, Any],
    base_scale: float = DEFAULT_BASE_SCALE
) -> np.ndarray:
    """
    Dán mặt nạ 3D lên frame với alpha blending siêu tốc và an toàn 100% không tràn biên.
    """
    if mask_img is None or pose_info is None:
        return frame

    pitch = pose_info.get('pitch', 0.0)
    yaw = pose_info.get('yaw', 0.0)
    roll = pose_info.get('roll', 0.0)
    cx, cy = pose_info['center']
    face_width = pose_info.get('face_width', 100.0)

    target_mw = face_width * base_scale
    warped_mask, min_x, min_y = warp_mask_3d(
        mask_img, pitch, yaw, roll, target_width=target_mw
    )

    if warped_mask is None:
        return frame

    mw_h, mw_w = warped_mask.shape[:2]

    # Vị trí trên frame chính
    top_left_x = int(cx - (target_mw / 2.0) + min_x)
    top_left_y = int(cy - (mw_h / 2.0) + min_y)

    frame_h, frame_w = frame.shape[:2]

    # Cắt biên an toàn (Safety Boundary Clipping)
    x1 = max(0, top_left_x)
    y1 = max(0, top_left_y)
    x2 = min(frame_w, top_left_x + mw_w)
    y2 = min(frame_h, top_left_y + mw_h)

    if x1 >= x2 or y1 >= y2:
        return frame

    mask_x1 = max(0, -top_left_x)
    mask_y1 = max(0, -top_left_y)
    mask_x2 = mask_x1 + (x2 - x1)
    mask_y2 = mask_y1 + (y2 - y1)

    mask_crop = warped_mask[mask_y1:mask_y2, mask_x1:mask_x2]
    if mask_crop.shape[0] == 0 or mask_crop.shape[1] == 0:
        return frame

    # Tối ưu hóa Alpha Blending với uint16 bitshift
    alpha_u16 = mask_crop[:, :, 3:4].astype(np.uint16)
    if not np.any(alpha_u16 > 0):
        return frame

    inv_alpha = 255 - alpha_u16
    rgb_u16 = mask_crop[:, :, 0:3].astype(np.uint16)
    roi_u16 = frame[y1:y2, x1:x2].astype(np.uint16)

    blended = (roi_u16 * inv_alpha + rgb_u16 * alpha_u16) >> 8
    frame[y1:y2, x1:x2] = blended.astype(np.uint8)

    return frame


# =====================================================================
# CLI DEMO & KIỂM THỬ TRỰC QUAN
# =====================================================================
def run_cli_demo():
    parser = argparse.ArgumentParser(description="3D Face Pose & Perspective Mask Warping Demo")
    parser.add_argument("--webcam", action="store_true", help="Chạy realtime với webcam")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video để xử lý")
    parser.add_argument("--mask", type=str, default="mask.png", help="Đường dẫn file mặt nạ PNG")
    args = parser.parse_args()

    if not args.webcam and args.video is None:
        print("💡 Chạy module ở chế độ kiểm tra nhanh. Dùng --webcam hoặc --video <file> để xem realtime.")
        import test_phase1
        test_phase1.run_tests()
        return

    mask_img = cv2.imread(args.mask, cv2.IMREAD_UNCHANGED) if os.path.exists(args.mask) else None
    if mask_img is None:
        print(f"❌ Không tìm thấy mặt nạ: {args.mask}")
        return

    source = 0 if args.webcam else args.video
    cap = cv2.VideoCapture(source)
    estimator = FacePose3D()

    print("🚀 Bắt đầu phát trực tiếp... Nhấn 'q' để thoát.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        pose = estimator.estimate(frame)
        if pose is not None:
            frame = overlay_mask_3d(frame, mask_img, pose)
            p, y, r = pose['pitch'], pose['yaw'], pose['roll']
            hud_text = f"P: {p:+.1f}deg | Y: {y:+.1f}deg | R: {r:+.1f}deg [{pose['mode']}]"
            cv2.putText(frame, hud_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        fps = 1.0 / (time.perf_counter() - t0 + 1e-6)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("3D Face Pose & Mask Warping", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    run_cli_demo()
