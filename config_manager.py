"""
config_manager.py — Centralized Configuration Loader & Schema Validator (Pha 10)
Douyin AI Multimodal Video Processing Pipeline & MLOps Infrastructure

Quản lý tập trung toàn bộ tham số cấu hình cho 8 Pha AI từ `configs/pipeline_config.yaml`.
Hỗ trợ:
- Tự động nạp tệp YAML hoặc fallback về default an toàn.
- Ghi đè biến môi trường (Environment Variable Overrides).
- Truy xuất dạng thuộc tính (Dot-notation dictionary access).
"""

import os
import sys
from typing import Any, Dict, Optional

# Đảm bảo console Windows hỗ trợ in UTF-8
if sys.platform == 'win32' and sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Thư viện YAML chuẩn
try:
    import yaml
except ImportError:
    yaml = None


class ConfigDict(dict):
    """Lớp Dictionary mở rộng cho phép truy xuất qua thuộc tính dạng dict.key.subkey."""
    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
            if isinstance(val, dict) and not isinstance(val, ConfigDict):
                val = ConfigDict(val)
            return val
        except KeyError:
            raise AttributeError(f"Cấu hình không tồn tại khóa '{key}'")

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class PipelineConfigManager:
    """Bộ quản lý cấu hình tập trung cho toàn bộ hệ thống AI."""
    
    DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "pipeline_config.yaml")

    _instance: Optional['PipelineConfigManager'] = None
    _config_data: Dict[str, Any] = {}

    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super(PipelineConfigManager, cls).__new__(cls)
            cls._instance._load_config(config_path)
        return cls._instance

    def _load_config(self, config_path: Optional[str] = None) -> None:
        """Nạp cấu hình từ tệp YAML."""
        path_to_load = config_path or self.DEFAULT_CONFIG_PATH
        
        if os.path.exists(path_to_load) and yaml is not None:
            try:
                with open(path_to_load, "r", encoding="utf-8") as f:
                    self._config_data = yaml.safe_load(f) or {}
            except Exception as e:
                print(f"[WARN] Không thể đọc {path_to_load}: {e}. Sử dụng cấu hình mặc định.")
                self._config_data = self._get_fallback_defaults()
        else:
            self._config_data = self._get_fallback_defaults()

        # Áp dụng ghi đè từ biến môi trường
        self._apply_env_overrides()

    def _get_fallback_defaults(self) -> Dict[str, Any]:
        """Cấu hình dự phòng an toàn khi không có tệp YAML."""
        return {
            "version": "1.0.0",
            "environment": "production",
            "inference": {
                "device": "CPU",
                "framework": "openvino",
                "precision": "INT8",
                "input_image_size": 320,
                "conf_threshold": 0.35,
                "iou_threshold": 0.45,
                "num_threads": 4
            },
            "face_pose_3d": {
                "cascade_strategy": "facemesh_first",
                "mask_path": "mask.png",
                "scale_multiplier": 1.05,
                "y_offset": -0.15
            },
            "smart_camera": {
                "target_aspect_ratio": "9:16",
                "target_width": 720,
                "target_height": 1280,
                "easing_factor": 0.12,
                "even_dimension_enforce": True
            },
            "quality_gate": {
                "enabled": True,
                "min_sharpness_laplacian": 30.0,
                "duration_range_seconds": [5.0, 20.0],
                "auto_reject_garbage": True
            },
            "visual_effects": {
                "enabled": True,
                "velocity_peak_multiplier": 2.2,
                "cooldown_frames": 12,
                "kinetic_zoom": {"scale_factor": 1.18}
            },
            "beat_sync": {
                "enabled": True,
                "speed_ramping": {
                    "slowmo_factor": 0.55,
                    "fastdrop_factor": 1.75
                },
                "viral_hook": {"window_seconds": [1.0, 4.0]}
            },
            "feature_store": {
                "db_path": "pipeline_intelligence.db",
                "journal_mode": "WAL"
            }
        }

    def _apply_env_overrides(self) -> None:
        """Ghi đè cấu hình nếu có biến môi trường định nghĩa."""
        if "DOUYIN_ENV" in os.environ:
            self._config_data["environment"] = os.environ["DOUYIN_ENV"]
        if "DOUYIN_DB_PATH" in os.environ:
            self._config_data.setdefault("feature_store", {})["db_path"] = os.environ["DOUYIN_DB_PATH"]

    def get(self, key: str, default: Any = None) -> Any:
        """Lấy giá trị theo khóa chính."""
        return self._config_data.get(key, default)

    @property
    def config(self) -> ConfigDict:
        """Trả về cấu hình dạng ConfigDict."""
        return ConfigDict(self._config_data)


# Singleton instance để sử dụng thuận tiện khắp dự án
def get_pipeline_config(config_path: Optional[str] = None) -> ConfigDict:
    return PipelineConfigManager(config_path).config
