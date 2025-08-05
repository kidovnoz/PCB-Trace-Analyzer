# config.py
from pydantic import BaseModel, Field, ValidationError
import yaml
import numpy as np
from typing import Optional, Tuple, Literal


class PreprocessingConfig(BaseModel):
    min_area_threshold: int
    mean_shift_sp: int
    mean_shift_sr: int
    clahe_clip_limit: float
    blur_kernel_size: int


class MeasurementConfig(BaseModel):
    min_measurement: int
    max_measurement: int
    polygon_distance_threshold: int


class DebugConfig(BaseModel):
    debug_mode: bool


class AppConfig(BaseModel):
    """
    Cấu hình ứng dụng, đọc từ config.yaml và được validate bởi Pydantic.
    """

    image_path: str
    pixels_per_mm: float
    # Sử dụng Literal để giới hạn giá trị của execution_mode
    execution_mode: Literal["width", "gap"]

    polygon_width_str: str = Field(
        alias="width"
    )  # Ánh xạ 'width' từ section 'polygons'
    polygon_gap_str: str = Field(alias="gap")  # Ánh xạ 'gap' từ section 'polygons'

    preprocessing: PreprocessingConfig  # Cấu hình lồng nhau
    measurement: MeasurementConfig
    debug: DebugConfig

    @classmethod
    def load_from_yaml(cls, config_file: str = "config.yaml"):
        """Đọc và phân tích cú pháp file config.yaml, sau đó validate bằng Pydantic."""
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                raw_config = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Không tìm thấy file cấu hình '{config_file}'.")
        except yaml.YAMLError as e:
            raise IOError(f"Lỗi khi phân tích cú pháp file YAML '{config_file}': {e}")
        except Exception as e:
            raise IOError(
                f"Lỗi không xác định khi đọc file cấu hình '{config_file}': {e}"
            )

        # Pydantic có thể đọc từ dictionary.
        # Chúng ta cần chuẩn bị dictionary cho phù hợp với cấu trúc BaseModel.
        # Lưu ý cách xử lý các section lồng nhau và alias cho polygons.

        try:
            # Lấy các giá trị trực tiếp từ 'default' section
            final_config_data = {
                "image_path": raw_config.get("default", {}).get("image_path"),
                "pixels_per_mm": raw_config.get("default", {}).get("pixels_per_mm"),
                "execution_mode": raw_config.get("default", {}).get("execution_mode"),
            }

            # Lấy giá trị cho polygon_width_str và polygon_gap_str từ section 'polygons'
            # Pydantic alias sẽ tự động ánh xạ chúng.
            final_config_data.update(raw_config.get("polygons", {}))

            # Lấy các section con và truyền vào BaseModel tương ứng
            final_config_data["preprocessing"] = raw_config.get("preprocessing", {})
            final_config_data["measurement"] = raw_config.get("measurement", {})
            final_config_data["debug"] = raw_config.get("debug", {})

            # Tạo instance của AppConfig, Pydantic sẽ tự động validate
            return cls(**final_config_data)
        except ValidationError as e:
            raise ValueError(f"Lỗi validate cấu hình từ '{config_file}': {e}")

    def get_polygon_string(self) -> str:
        """Trả về chuỗi polygon tương ứng với chế độ thực thi."""
        if self.execution_mode == "width":
            return self.polygon_width_str
        elif self.execution_mode == "gap":
            return self.polygon_gap_str
        else:
            # Lớp Pydantic sẽ bắt lỗi này sớm hơn nếu execution_mode không phải "width" hoặc "gap"
            # nhưng vẫn nên có để đảm bảo an toàn.
            raise ValueError(
                "Chế độ thực thi không hợp lệ. Vui lòng chọn 'width' hoặc 'gap'."
            )

    def parse_polygon_from_string(self, s: str) -> Optional[np.ndarray]:
        """Chuyển đổi chuỗi polygon thành mảng numpy."""
        try:
            pts = [int(v.strip()) for v in s.split(",")]
            if len(pts) < 6 or len(pts) % 2:
                return None
            return np.array(pts, dtype=np.int32).reshape(-1, 2)
        except ValueError:
            return None


def dbg(msg: str, config: AppConfig):
    """Hàm debug in thông báo nếu DEBUG_MODE là True."""
    if config.debug.debug_mode:
        print(msg)
