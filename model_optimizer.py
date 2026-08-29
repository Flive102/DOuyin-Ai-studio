"""
model_optimizer.py — Module Xuất & Tối Ưu Hóa Mô Hình AI YOLOv8 Pose
Pha 4: OpenVINO / ONNX Quantization Acceleration
Hỗ trợ xuất mô hình sang ONNX, OpenVINO FP32, OpenVINO INT8 và kiểm định độ chính xác đối chiếu.
"""

import os
import sys
import time
import argparse
from typing import Dict, Any, Optional

import numpy as np
import cv2

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from ultralytics import YOLO


class ModelOptimizer:
    """
    Quản lý việc xuất, tối ưu hóa và xác thực mô hình AI YOLOv8 Pose.
    Hỗ trợ xuất sang OpenVINO INT8/FP32 và ONNX format với độ phân giải tùy biến (mặc định 320x320).
    """

    def __init__(self, base_model_path: str = 'yolov8n-pose.pt', imgsz: int = 320):
        self.base_model_path = base_model_path
        self.imgsz = imgsz
        self.base_name = os.path.splitext(os.path.basename(base_model_path))[0]
        self.base_dir = os.path.dirname(os.path.abspath(base_model_path))

        self.onnx_path = os.path.join(self.base_dir, f"{self.base_name}.onnx")
        self.openvino_dir = os.path.join(self.base_dir, f"{self.base_name}_openvino_model")
        self.openvino_int8_dir = os.path.join(self.base_dir, f"{self.base_name}_int8_openvino_model")

    def export_onnx(self, dynamic: bool = False, simplify: bool = True, half: bool = False, overwrite: bool = False) -> str:
        """
        Xuất mô hình YOLOv8 sang định dạng ONNX.
        """
        if os.path.exists(self.onnx_path) and not overwrite:
            print(f"📦 [ONNX] File đã tồn tại: {self.onnx_path} (Bỏ qua bước xuất, dùng file có sẵn)")
            return self.onnx_path

        print(f"🚀 [ONNX] Đang xuất mô hình '{self.base_model_path}' sang ONNX (imgsz={self.imgsz}, simplify={simplify})...")
        t0 = time.perf_counter()
        
        model = YOLO(self.base_model_path)
        exported_path = model.export(
            format='onnx',
            imgsz=self.imgsz,
            dynamic=dynamic,
            simplify=simplify,
            half=half,
            verbose=False
        )
        
        dt = (time.perf_counter() - t0) * 1000
        print(f"✅ [ONNX] Xuất thành công sau {dt:.1f}ms: {exported_path}")
        return exported_path

    def export_openvino(self, half: bool = False, int8: bool = False, data: str = 'coco8-pose.yaml', overwrite: bool = False) -> str:
        """
        Xuất mô hình YOLOv8 sang định dạng OpenVINO IR (tối ưu hóa phần cứng Intel CPU).
        """
        target_dir = self.openvino_int8_dir if int8 else self.openvino_dir
        xml_path = os.path.join(target_dir, f"{self.base_name}.xml")
        bin_path = os.path.join(target_dir, f"{self.base_name}.bin")

        if os.path.exists(xml_path) and os.path.exists(bin_path) and not overwrite:
            print(f"📦 [OpenVINO] Thư mục OpenVINO IR ({'INT8' if int8 else 'FP32'}) đã tồn tại: {target_dir}")
            return target_dir

        label = "INT8 Quantized" if int8 else "FP32"
        print(f"🚀 [OpenVINO] Đang xuất mô hình '{self.base_model_path}' sang OpenVINO {label} (imgsz={self.imgsz})...")
        t0 = time.perf_counter()

        model = YOLO(self.base_model_path)
        kwargs = {'format': 'openvino', 'imgsz': self.imgsz, 'half': half, 'int8': int8, 'verbose': False}
        if int8:
            kwargs['data'] = data

        exported_path = model.export(**kwargs)

        dt = (time.perf_counter() - t0) * 1000
        print(f"✅ [OpenVINO] Xuất thành công sau {dt:.1f}ms: {exported_path}")
        return exported_path

    def export_all(self, overwrite: bool = False) -> Dict[str, Optional[str]]:
        """
        Xuất toàn bộ các định dạng mục tiêu (ONNX + OpenVINO FP32 + OpenVINO INT8).
        """
        print("=" * 60)
        print("🔥 BẮT ĐẦU QUY TRÌNH XUẤT TỐI ƯU HÓA MÔ HÌNH AI (PHA 4)")
        print("=" * 60)

        results = {}
        try:
            results['onnx'] = self.export_onnx(overwrite=overwrite)
        except Exception as e:
            print(f"❌ Lỗi xuất ONNX: {e}")
            results['onnx'] = None

        try:
            results['openvino_fp32'] = self.export_openvino(int8=False, overwrite=overwrite)
        except Exception as e:
            print(f"❌ Lỗi xuất OpenVINO FP32: {e}")
            results['openvino_fp32'] = None

        try:
            results['openvino_int8'] = self.export_openvino(int8=True, overwrite=overwrite)
        except Exception as e:
            print(f"❌ Lỗi xuất OpenVINO INT8: {e}")
            results['openvino_int8'] = None

        print("\n📊 Tổng kết xuất mô hình:")
        for fmt, path in results.items():
            status = "✅ Sẵn sàng" if path and os.path.exists(path) else "❌ Thất bại"
            print(f"  - {fmt.upper()}: {status} ({path})")
        print("=" * 60)

        return results

    def validate_model_alignment(self, sample_img: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Đối chiếu kết quả suy luận giữa PyTorch baseline và các model đã xuất.
        Kiểm tra độ tương đồng của Bounding Box và Keypoints (MSE / IoU).
        """
        if sample_img is None:
            sample_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(sample_img, (200, 100), (440, 420), (200, 180, 160), -1)
            cv2.circle(sample_img, (320, 160), 40, (220, 200, 190), -1)

        base_model = YOLO(self.base_model_path)
        base_res = base_model.predict(sample_img, imgsz=self.imgsz, verbose=False)

        eval_report = {
            'baseline': {'boxes_count': len(base_res[0].boxes) if base_res[0].boxes is not None else 0},
            'comparisons': {}
        }

        # So sánh với ONNX
        if os.path.exists(self.onnx_path):
            try:
                onnx_model = YOLO(self.onnx_path)
                onnx_res = onnx_model.predict(sample_img, imgsz=self.imgsz, verbose=False)
                eval_report['comparisons']['onnx'] = self._calc_diff(base_res, onnx_res)
            except Exception as e:
                eval_report['comparisons']['onnx'] = {'error': str(e)}

        # So sánh với OpenVINO FP32
        if os.path.exists(self.openvino_dir):
            try:
                ov_model = YOLO(self.openvino_dir)
                ov_res = ov_model.predict(sample_img, imgsz=self.imgsz, verbose=False)
                eval_report['comparisons']['openvino_fp32'] = self._calc_diff(base_res, ov_res)
            except Exception as e:
                eval_report['comparisons']['openvino_fp32'] = {'error': str(e)}

        # So sánh với OpenVINO INT8
        if os.path.exists(self.openvino_int8_dir):
            try:
                ov8_model = YOLO(self.openvino_int8_dir)
                ov8_res = ov8_model.predict(sample_img, imgsz=self.imgsz, verbose=False)
                eval_report['comparisons']['openvino_int8'] = self._calc_diff(base_res, ov8_res)
            except Exception as e:
                eval_report['comparisons']['openvino_int8'] = {'error': str(e)}

        return eval_report

    @staticmethod
    def _calc_diff(res_base, res_target) -> Dict[str, Any]:
        b_boxes = res_base[0].boxes.xyxy.cpu().numpy() if res_base[0].boxes is not None else np.array([])
        t_boxes = res_target[0].boxes.xyxy.cpu().numpy() if res_target[0].boxes is not None else np.array([])

        if len(b_boxes) == 0 and len(t_boxes) == 0:
            return {'box_match': True, 'iou': 1.0, 'kpt_rmse': 0.0, 'aligned': True}
        
        if len(b_boxes) != len(t_boxes):
            return {'box_match': False, 'base_count': len(b_boxes), 'target_count': len(t_boxes), 'iou': 0.0, 'aligned': False}

        b1, b2 = b_boxes[0], t_boxes[0]
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        b1_area = (b1[2] - b1[0]) * (b1[3] - b1[1])
        b2_area = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union_area = b1_area + b2_area - inter_area
        iou = inter_area / union_area if union_area > 0 else 1.0

        kpt_rmse = 0.0
        if (res_base[0].keypoints is not None and res_target[0].keypoints is not None and
                len(res_base[0].keypoints.data) > 0 and len(res_target[0].keypoints.data) > 0):
            bk = res_base[0].keypoints.data[0, :, :2].cpu().numpy()
            tk = res_target[0].keypoints.data[0, :, :2].cpu().numpy()
            kpt_rmse = float(np.sqrt(np.mean((bk - tk) ** 2)))

        return {
            'box_match': True,
            'iou': float(iou),
            'kpt_rmse': kpt_rmse,
            'aligned': iou >= 0.85 and kpt_rmse <= 4.0
        }


def main():
    parser = argparse.ArgumentParser(description="Pha 4: Export and Optimize YOLOv8 Pose Models")
    parser.add_argument('--model', type=str, default='yolov8n-pose.pt', help="Path to base .pt model")
    parser.add_argument('--imgsz', type=int, default=320, help="Inference resolution")
    parser.add_argument('--onnx', action='store_true', help="Export to ONNX only")
    parser.add_argument('--openvino', action='store_true', help="Export to OpenVINO FP32 only")
    parser.add_argument('--int8', action='store_true', help="Export to OpenVINO INT8 only")
    parser.add_argument('--all', action='store_true', help="Export all formats")
    parser.add_argument('--validate', action='store_true', help="Validate accuracy against PyTorch")
    parser.add_argument('--overwrite', action='store_true', help="Force re-export existing models")

    args = parser.parse_args()

    optimizer = ModelOptimizer(base_model_path=args.model, imgsz=args.imgsz)

    if args.onnx:
        optimizer.export_onnx(overwrite=args.overwrite)
    elif args.openvino:
        optimizer.export_openvino(int8=False, overwrite=args.overwrite)
    elif args.int8:
        optimizer.export_openvino(int8=True, overwrite=args.overwrite)
    elif args.all or (not args.onnx and not args.openvino and not args.int8 and not args.validate):
        optimizer.export_all(overwrite=args.overwrite)

    if args.validate or args.all:
        print("\n🔍 Đang kiểm định độ tương đồng kết quả đầu ra...")
        report = optimizer.validate_model_alignment()
        for engine, res in report.get('comparisons', {}).items():
            print(f"  [{engine.upper()}] Kết quả đối chiếu: {res}")


if __name__ == '__main__':
    main()
