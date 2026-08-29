"""
fast_inference.py — Lõi Suy Luận Siêu Tốc Bằng C++ Runtimes (Pha 4)
Pha 4: OpenVINO INT8 / ONNX Direct Execution Engine
Bypass toàn bộ overhead trung gian của Python wrapper, tiền xử lý và hậu xử lý NMS trực tiếp
bằng C++ OpenCV & NumPy Vectorization để đạt tốc độ tối đa trên CPU.
"""

import os
import sys
import time
import math
from typing import Tuple, List, Optional, Dict, Any, Union

import cv2
import numpy as np

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


class SimpleBoxContainer:
    """Duck-typed wrapper mô phỏng cấu trúc `results[0].boxes` của Ultralytics."""
    def __init__(self, xyxy_np: np.ndarray, conf_np: np.ndarray, ids_np: Optional[np.ndarray] = None):
        self.xyxy = _TensorWrapper(xyxy_np)
        self.conf = _TensorWrapper(conf_np)
        self.id = _TensorWrapper(ids_np) if ids_np is not None else None

    def __len__(self):
        return len(self.xyxy.data)


class SimpleKeypointsContainer:
    """Duck-typed wrapper mô phỏng cấu trúc `results[0].keypoints` của Ultralytics."""
    def __init__(self, kpts_np: np.ndarray):
        self.data = _TensorWrapper(kpts_np)

    def __len__(self):
        return len(self.data.data)


class _TensorWrapper:
    """Mô phỏng thuộc tính .cpu().numpy() của PyTorch Tensor để tương thích ngược 100%."""
    def __init__(self, np_arr: np.ndarray):
        self.data = np_arr

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def __getitem__(self, item):
        return self.data[item]

    def __len__(self):
        return len(self.data)


class SimpleResultContainer:
    """Duck-typed wrapper mô phỏng cấu trúc `results[0]` của Ultralytics."""
    def __init__(self, boxes: Optional[SimpleBoxContainer], keypoints: Optional[SimpleKeypointsContainer]):
        self.boxes = boxes
        self.keypoints = keypoints


class FastPoseEngine:
    """
    Lõi suy luận YOLOv8 Pose trực tiếp qua OpenVINO C++ runtime hoặc ONNX Runtime.
    Đạt độ trễ thấp nhất có thể trên CPU bằng cách loại bỏ các bước convert PyTorch Tensor thừa.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        imgsz: int = 320,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.50,
        prefer_engine: str = 'auto',
        num_threads: int = 2
    ):
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.num_threads = num_threads
        self.workspace_dir = os.path.dirname(os.path.abspath(__file__))

        self.backend_type = None
        self.session = None
        self.compiled_model = None
        self.infer_request = None
        self.input_name = None

        # Trạng thái theo dõi ID liên tục
        self._next_track_id = 1
        self._tracked_boxes: List[Dict[str, Any]] = []

        self._init_engine(model_path, prefer_engine)

    def _init_engine(self, model_path: Optional[str], prefer_engine: str):
        """Khởi tạo engine tối ưu nhất."""
        prefer_engine = prefer_engine.lower()

        # Tìm kiếm đường dẫn mô hình nếu chưa chỉ định
        int8_ov = os.path.join(self.workspace_dir, "yolov8n-pose_int8_openvino_model", "yolov8n-pose.xml")
        fp32_ov = os.path.join(self.workspace_dir, "yolov8n-pose_openvino_model", "yolov8n-pose.xml")
        onnx_file = os.path.join(self.workspace_dir, "yolov8n-pose.onnx")

        # 1. Ưu tiên OpenVINO INT8 / FP32 nếu có
        if (prefer_engine in ['auto', 'openvino', 'int8']) and (os.path.exists(int8_ov) or os.path.exists(fp32_ov)):
            chosen_xml = int8_ov if os.path.exists(int8_ov) and prefer_engine != 'openvino' else (fp32_ov if os.path.exists(fp32_ov) else int8_ov)
            try:
                import openvino as ov
                core = ov.Core()
                model = core.read_model(chosen_xml)
                self.compiled_model = core.compile_model(
                    model,
                    'CPU',
                    {
                        'PERFORMANCE_HINT': 'LATENCY',
                        'INFERENCE_NUM_THREADS': self.num_threads
                    }
                )
                self.infer_request = self.compiled_model.create_infer_request()
                self.backend_type = 'openvino_int8' if 'int8' in chosen_xml else 'openvino_fp32'
                self.model_path = chosen_xml
                return
            except Exception as e:
                print(f"⚠️ Không thể nạp OpenVINO Direct: {e}")

        # 2. Ưu tiên ONNX Runtime
        if (prefer_engine in ['auto', 'onnx']) and os.path.exists(onnx_file):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.session = ort.InferenceSession(onnx_file, opts, providers=['CPUExecutionProvider'])
                self.input_name = self.session.get_inputs()[0].name
                self.backend_type = 'onnx'
                self.model_path = onnx_file
                return
            except Exception as e:
                print(f"⚠️ Không thể nạp ONNX Direct: {e}")

        self.backend_type = 'none'

    def preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Letterbox và chuẩn hóa ảnh sang NCHW Float32 [0.0 - 1.0] siêu tốc.
        """
        h0, w0 = img_bgr.shape[:2]
        r = min(self.imgsz / h0, self.imgsz / w0)
        new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
        dw = (self.imgsz - new_unpad[0]) / 2
        dh = (self.imgsz - new_unpad[1]) / 2

        if (w0, h0) != new_unpad:
            img_resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
        else:
            img_resized = img_bgr

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        # BGR to RGB, transpose HWC -> CHW, normalize / 255.0
        blob = img_padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)  # (1, 3, 320, 320)

        return blob, r, (left, top)

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        """Thực thi suy luận mô hình C++."""
        if self.infer_request is not None:
            # OpenVINO direct
            self.infer_request.infer({0: blob})
            output = self.infer_request.get_output_tensor(0).data
            return output
        elif self.session is not None:
            # ONNX direct
            outputs = self.session.run(None, {self.input_name: blob})
            return outputs[0]
        else:
            raise RuntimeError("Chưa khởi tạo backend hợp lệ cho FastPoseEngine!")

    def postprocess(
        self,
        raw_output: np.ndarray,
        scale_ratio: float,
        pad: Tuple[int, int],
        orig_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Giải mã vector [1, 56, 2100] sang Bounding Boxes và 17 Keypoints tọa độ gốc.
        """
        # raw_output: shape (1, 56, 2100) -> transpose sang (2100, 56)
        preds = raw_output[0].T  # (2100, 56)
        scores = preds[:, 4]

        # Lọc nhanh theo confidence threshold
        mask = scores > self.conf_thresh
        if not np.any(mask):
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 17, 3), dtype=np.float32)

        candidates = preds[mask]
        cand_scores = scores[mask]

        # Trích xuất box (cx, cy, w, h)
        cx = candidates[:, 0]
        cy = candidates[:, 1]
        bw = candidates[:, 2]
        bh = candidates[:, 3]

        x1 = cx - bw / 2
        y1 = cy - bh / 2
        boxes_for_nms = np.stack([x1, y1, bw, bh], axis=1).tolist()

        # NMS siêu tốc qua OpenCV C++
        indices = cv2.dnn.NMSBoxes(boxes_for_nms, cand_scores.tolist(), score_threshold=self.conf_thresh, nms_threshold=self.iou_thresh)

        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 17, 3), dtype=np.float32)

        indices = np.array(indices).flatten()

        left_pad, top_pad = pad
        h_orig, w_orig = orig_shape

        # Unscale boxes
        final_boxes = []
        final_scores = []
        final_kpts = []

        for idx in indices:
            row = candidates[idx]
            bx1 = (row[0] - row[2] / 2 - left_pad) / scale_ratio
            by1 = (row[1] - row[3] / 2 - top_pad) / scale_ratio
            bx2 = (row[0] + row[2] / 2 - left_pad) / scale_ratio
            by2 = (row[1] + row[3] / 2 - top_pad) / scale_ratio

            bx1 = max(0.0, min(float(w_orig), float(bx1)))
            by1 = max(0.0, min(float(h_orig), float(by1)))
            bx2 = max(0.0, min(float(w_orig), float(bx2)))
            by2 = max(0.0, min(float(h_orig), float(by2)))

            final_boxes.append([bx1, by1, bx2, by2])
            final_scores.append(float(cand_scores[idx]))

            # Keypoints: 17 điểm (x, y, conf)
            kpt_raw = row[5:56].reshape(17, 3)
            kpt_unscaled = kpt_raw.copy()
            kpt_unscaled[:, 0] = (kpt_raw[:, 0] - left_pad) / scale_ratio
            kpt_unscaled[:, 1] = (kpt_raw[:, 1] - top_pad) / scale_ratio
            final_kpts.append(kpt_unscaled)

        return (
            np.array(final_boxes, dtype=np.float32),
            np.array(final_scores, dtype=np.float32),
            np.array(final_kpts, dtype=np.float32)
        )

    def predict(self, frame: np.ndarray, imgsz: Optional[int] = None, verbose: bool = False) -> List[SimpleResultContainer]:
        """
        API tương thích 100% với Ultralytics `model.predict(frame)`
        """
        if frame is None or frame.size == 0:
            return [SimpleResultContainer(None, None)]

        h_orig, w_orig = frame.shape[:2]
        blob, r, pad = self.preprocess(frame)
        raw_out = self.forward_raw(blob)
        boxes_np, scores_np, kpts_np = self.postprocess(raw_out, r, pad, (h_orig, w_orig))

        if len(boxes_np) == 0:
            return [SimpleResultContainer(None, None)]

        box_container = SimpleBoxContainer(boxes_np, scores_np)
        kpt_container = SimpleKeypointsContainer(kpts_np)

        return [SimpleResultContainer(box_container, kpt_container)]

    def track(self, frame: np.ndarray, persist: bool = True, tracker: str = "bytetrack.yaml", classes: Any = None, verbose: bool = False, imgsz: Optional[int] = None) -> List[SimpleResultContainer]:
        """
        API tương thích 100% với Ultralytics `model.track(frame)` kèm IoU Tracker siêu nhẹ.
        """
        results = self.predict(frame, imgsz=imgsz, verbose=verbose)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return results

        boxes_np = results[0].boxes.xyxy.data
        conf_np = results[0].boxes.conf.data
        kpts_np = results[0].keypoints.data.data

        # Gán Track ID dựa trên IoU với các frame trước
        assigned_ids = self._assign_track_ids(boxes_np)
        box_container = SimpleBoxContainer(boxes_np, conf_np, ids_np=assigned_ids)
        kpt_container = SimpleKeypointsContainer(kpts_np)

        return [SimpleResultContainer(box_container, kpt_container)]

    def _assign_track_ids(self, current_boxes: np.ndarray) -> np.ndarray:
        """Gán ID đối tượng qua IoU matching cực nhanh."""
        assigned_ids = np.zeros(len(current_boxes), dtype=np.int32)
        used_tracks = set()

        for i, box in enumerate(current_boxes):
            best_iou = 0.0
            best_track_idx = -1

            for t_idx, prev in enumerate(self._tracked_boxes):
                if t_idx in used_tracks:
                    continue
                iou = self._calc_iou(box, prev['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_track_idx = t_idx

            if best_iou >= 0.3 and best_track_idx >= 0:
                assigned_ids[i] = self._tracked_boxes[best_track_idx]['id']
                used_tracks.add(best_track_idx)
            else:
                assigned_ids[i] = self._next_track_id
                self._next_track_id += 1

        # Cập nhật danh sách tracking
        self._tracked_boxes = [{'box': box, 'id': assigned_ids[i]} for i, box in enumerate(current_boxes)]
        return assigned_ids

    @staticmethod
    def _calc_iou(b1: np.ndarray, b2: np.ndarray) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0
