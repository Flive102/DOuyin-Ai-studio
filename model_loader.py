"""
model_loader.py — Bộ Nạp & Tăng Tốc Mô Hình AI YOLOv8 Thích Ứng (Pha 4)
Tự động phát hiện và nạp engine tối ưu nhất trên CPU: OpenVINO INT8 > OpenVINO FP32 > ONNX Runtime > PyTorch
Hỗ trợ cả chế độ Fast Direct C++ Engine (Tăng tốc 3x) và Standard Ultralytics Tracker Engine.
"""

import os
import sys
import time
from typing import Tuple, Optional, Any, Dict, Union

import numpy as np

if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from ultralytics import YOLO
from fast_inference import FastPoseEngine


class OptimizedYOLOLoader:
    """
    Lõi Quản Lý & Tăng Tốc Mô Hình AI YOLOv8 Pose.
    Tự động lựa chọn backend suy luận có hiệu năng cao nhất trên CPU hiện tại.
    """

    SUPPORTED_ENGINES = ['auto', 'openvino_int8', 'openvino', 'onnx', 'pytorch']

    def __init__(self, base_model_name: str = 'yolov8n-pose', default_imgsz: int = 320):
        self.base_model_name = os.path.splitext(base_model_name)[0]
        self.default_imgsz = default_imgsz
        self.workspace_dir = os.path.dirname(os.path.abspath(__file__))

        self.pt_path = os.path.join(self.workspace_dir, f"{self.base_model_name}.pt")
        self.onnx_path = os.path.join(self.workspace_dir, f"{self.base_model_name}.onnx")
        self.openvino_dir = os.path.join(self.workspace_dir, f"{self.base_model_name}_openvino_model")
        self.openvino_int8_dir = os.path.join(self.workspace_dir, f"{self.base_model_name}_int8_openvino_model")

        self.active_engine: Optional[str] = None
        self.active_model_path: Optional[str] = None
        self.active_model: Any = None
        self.warmup_latency_ms: float = 0.0
        self.is_accelerated: bool = False
        self.is_int8: bool = False
        self.engine_mode: str = 'standard'

    def discover_available_engines(self) -> Dict[str, Dict[str, Any]]:
        """
        Quét tìm các định dạng mô hình đang sẵn có trong workspace.
        """
        int8_ready = (
            os.path.isdir(self.openvino_int8_dir) and
            os.path.exists(os.path.join(self.openvino_int8_dir, f"{self.base_model_name}.xml")) and
            os.path.exists(os.path.join(self.openvino_int8_dir, f"{self.base_model_name}.bin"))
        )

        openvino_ready = (
            os.path.isdir(self.openvino_dir) and
            os.path.exists(os.path.join(self.openvino_dir, f"{self.base_model_name}.xml")) and
            os.path.exists(os.path.join(self.openvino_dir, f"{self.base_model_name}.bin"))
        )
        onnx_ready = os.path.isfile(self.onnx_path)
        pytorch_ready = os.path.isfile(self.pt_path)

        return {
            'openvino_int8': {'ready': int8_ready, 'path': self.openvino_int8_dir, 'is_int8': True},
            'openvino': {'ready': openvino_ready, 'path': self.openvino_dir, 'is_int8': False},
            'onnx': {'ready': onnx_ready, 'path': self.onnx_path, 'is_int8': False},
            'pytorch': {'ready': pytorch_ready, 'path': self.pt_path, 'is_int8': False}
        }

    def get_model(
        self,
        prefer_engine: str = 'auto',
        mode: str = 'fast',
        imgsz: Optional[int] = None,
        warmup: bool = True,
        verbose: bool = True
    ) -> Union[FastPoseEngine, YOLO]:
        """
        Khởi tạo và nạp mô hình YOLO tối ưu nhất với cơ chế Graceful Fallback.
        
        Args:
            prefer_engine: 'auto', 'openvino_int8', 'openvino', 'onnx', 'pytorch'
            mode: 'fast' (dùng FastPoseEngine C++ 3x speedup) hoặc 'standard' (dùng YOLO wrapper)
            imgsz: Kích thước phân giải đầu vào (mặc định 320)
            warmup: Thực hiện chạy thử 1 frame khởi động để tránh trễ
            verbose: In nhật ký nạp
        """
        target_imgsz = imgsz or self.default_imgsz
        prefer_engine = prefer_engine.lower()
        self.engine_mode = mode

        available = self.discover_available_engines()

        # 1. Chế độ Siêu Tốc (Fast Direct Engine):
        if mode == 'fast':
            try:
                fast_eng = FastPoseEngine(
                    imgsz=target_imgsz,
                    prefer_engine=prefer_engine,
                    num_threads=2
                )
                if fast_eng.backend_type != 'none':
                    if warmup:
                        dummy = np.zeros((target_imgsz, target_imgsz, 3), dtype=np.uint8)
                        t0 = time.perf_counter()
                        _ = fast_eng.predict(dummy)
                        self.warmup_latency_ms = (time.perf_counter() - t0) * 1000

                    self.active_engine = fast_eng.backend_type
                    self.active_model_path = fast_eng.model_path
                    self.active_model = fast_eng
                    self.is_accelerated = True
                    self.is_int8 = ('int8' in fast_eng.backend_type)

                    if verbose:
                        badge = "🔥 OPEN VINO INT8 (3.0x SPEEDUP)" if self.is_int8 else f"⚡ {fast_eng.backend_type.upper()}"
                        print(f"🚀 Nạp thành công FastPoseEngine [{badge}] | Warmup: {self.warmup_latency_ms:.1f}ms")

                    return fast_eng
            except Exception as e:
                if verbose:
                    print(f"⚠️ Không thể khởi tạo FastPoseEngine: {e}. Fallback sang Standard Engine...")

        # 2. Chế độ Tiêu Chuẩn (Ultralytics Model with Fallback):
        candidate_engines = []
        if prefer_engine in ['auto', 'openvino_int8']:
            candidate_engines = ['openvino_int8', 'openvino', 'onnx', 'pytorch']
        elif prefer_engine == 'openvino':
            candidate_engines = ['openvino', 'onnx', 'pytorch']
        elif prefer_engine == 'onnx':
            candidate_engines = ['onnx', 'pytorch']
        else:
            candidate_engines = ['pytorch']

        loaded_model = None
        selected_engine = None
        selected_path = None
        is_int8_flag = False

        for engine in candidate_engines:
            info = available.get(engine, {})
            if not info.get('ready', False):
                continue

            candidate_path = info.get('path')
            try:
                if verbose:
                    display_name = {
                        'openvino_int8': '🔥 OpenVINO INT8 Quantized (Tối ưu hóa sâu Intel CPU)',
                        'openvino': '⚡ OpenVINO FP32 IR (Intel AVX Acceleration)',
                        'onnx': '🚀 ONNX Runtime CPU',
                        'pytorch': '🛡️ PyTorch Standard Baseline'
                    }.get(engine, engine.upper())
                    print(f"🤖 Đang nạp mô hình AI: [{display_name}] từ '{os.path.basename(candidate_path)}'...")

                model = YOLO(candidate_path)

                # Warmup test
                dummy_img = np.zeros((target_imgsz, target_imgsz, 3), dtype=np.uint8)
                t0 = time.perf_counter()
                _ = model.predict(dummy_img, imgsz=target_imgsz, verbose=False)
                t_first = (time.perf_counter() - t0) * 1000

                loaded_model = model
                selected_engine = engine
                selected_path = candidate_path
                is_int8_flag = info.get('is_int8', False)
                self.warmup_latency_ms = t_first
                break

            except Exception as e:
                if verbose:
                    print(f"⚠️ Không thể khởi tạo engine '{engine}': {e}. Đang chuyển backend dự phòng...")
                continue

        # Fallback khẩn cấp nếu thất bại
        if loaded_model is None:
            if os.path.exists(self.pt_path):
                if verbose:
                    print(f"🛡️ Fallback khẩn cấp: Dùng PyTorch '{self.pt_path}'")
                loaded_model = YOLO(self.pt_path)
                selected_engine = 'pytorch'
                selected_path = self.pt_path
            else:
                raise FileNotFoundError(f"❌ Không tìm thấy bất kỳ mô hình AI nào tại '{self.pt_path}'!")

        self.active_engine = selected_engine
        self.active_model_path = selected_path
        self.active_model = loaded_model
        self.is_accelerated = (selected_engine in ['openvino_int8', 'openvino', 'onnx'])
        self.is_int8 = is_int8_flag

        if verbose:
            acc_badge = "🔥 TĂNG TỐC ĐÃ KÍCH HOẠT" if self.is_accelerated else "🛡️ CHẾ ĐỘ TIÊU CHUẨN"
            print(f"✅ Nạp mô hình AI thành công: [{self.active_engine.upper()}] | {acc_badge} (Warmup: {self.warmup_latency_ms:.1f}ms)")

        return loaded_model

    def get_telemetry(self) -> Dict[str, Any]:
        """
        Trả về metadata chẩn đoán của engine hiện tại.
        """
        return {
            'active_engine': self.active_engine,
            'model_path': self.active_model_path,
            'is_accelerated': self.is_accelerated,
            'is_int8': self.is_int8,
            'engine_mode': self.engine_mode,
            'warmup_latency_ms': round(self.warmup_latency_ms, 2),
            'imgsz': self.default_imgsz
        }


def load_accelerated_yolo(
    prefer_engine: str = 'auto',
    mode: str = 'fast',
    imgsz: int = 320,
    verbose: bool = True
) -> Tuple[Union[FastPoseEngine, YOLO], Dict[str, Any]]:
    """
    Hàm helper nạp mô hình YOLO tối ưu trong 1 dòng lệnh.
    """
    loader = OptimizedYOLOLoader(default_imgsz=imgsz)
    model = loader.get_model(prefer_engine=prefer_engine, mode=mode, imgsz=imgsz, verbose=verbose)
    return model, loader.get_telemetry()
