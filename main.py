# main.py
import cv2
import numpy as np
from config import AppConfig, dbg  # Import AppConfig từ file config mới
from processor import CircuitInspector, MeasurementResult
from typing import Tuple, Optional, List


class ResultVisualizer:
    """
    Hiển thị kết quả đo lường trên ảnh.
    """

    def __init__(self, config: AppConfig):
        self.config = config

    def visualize(
        self,
        img_original: np.ndarray,
        poly_str: str,
        measurement: Optional[MeasurementResult],
        mode: str,
        mode_width_px: float,
        contours: List[np.ndarray],
    ):
        img_viz = img_original.copy()
        poly = self.config.parse_polygon_from_string(poly_str)

        if measurement:
            p1, p2 = measurement.p1, measurement.p2
            dist_mm = mode_width_px / self.config.pixels_per_mm

            print(f"\n🏆 KẾT QUẢ CUỐI CÙNG (CHẾ ĐỘ: {mode.upper()}):")
            print(f" ----------------------------------------------------")
            print(
                f"   • {mode.capitalize()} ổn định nhất: {mode_width_px:.2f} px  ≈  {dist_mm:.4f} mm"
            )
            print(f"   • Phép đo đại diện tại: P1({int(p1[0])}, {int(p1[1])})")
            print(f" ----------------------------------------------------")

            cv2.line(img_viz, tuple(map(int, p1)), tuple(map(int, p2)), (0, 255, 0), 2)
            cv2.circle(img_viz, tuple(map(int, p1)), 5, (0, 255, 0), -1)
            cv2.circle(img_viz, tuple(map(int, p2)), 5, (0, 255, 0), -1)

            text = (
                f"Stable {mode.capitalize()}: {dist_mm:.4f} mm ({mode_width_px:.1f} px)"
            )
            # Vẽ viền đen cho text
            cv2.putText(
                img_viz,
                text,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            # Vẽ text màu vàng
            cv2.putText(
                img_viz,
                text,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 255, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            print("\n⚠️ Không có phép đo hợp lệ nào để hiển thị.")
            cv2.putText(
                img_viz,
                "No valid measurement found",
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        if poly is not None:
            cv2.polylines(img_viz, [poly], True, (255, 0, 255), 2)
        if contours:
            cv2.drawContours(img_viz, contours, -1, (100, 155, 255), 2)

            # --- VẼ DIỆN TÍCH LÊN TỪNG CONTOUR ---
            for c in contours:
                # Tính diện tích contour
                area = cv2.contourArea(c)

                # Bỏ qua các contour quá nhỏ để tránh làm rối ảnh
                if area < 20:
                    continue

                # Tính toán "moments" để tìm tâm của contour
                M = cv2.moments(c)

                # Tìm tọa độ tâm (centroid)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    # Nếu không tìm được tâm, dùng điểm đầu tiên của contour
                    cx, cy = c[0][0]

                # Chuẩn bị text và vị trí để vẽ
                area_text = f"{int(area)}"
                text_pos = (cx - 15, cy + 5)

                # Vẽ text diện tích với viền đen cho dễ đọc
                cv2.putText(
                    img_viz,
                    area_text,
                    text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    img_viz,
                    area_text,
                    text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            # --- [KẾT THÚC PHẦN VẼ DIỆN TÍCH] ---

        cv2.imwrite("result.jpg", img_viz)
        # cv2.imshow(f"{mode.capitalize()} Measurement", img_viz)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        # Khởi tạo cấu hình - AppConfig sẽ tự động đọc và validate từ config.yaml
        config = AppConfig.load_from_yaml()

        polygon_string = config.get_polygon_string()
        print(f"Chạy ở chế độ đo {config.execution_mode.upper()}")

        # === DÒNG QUAN TRỌNG NHẤT ===
        # Đặt debug_mode=True để đảm bảo CircuitInspector in ra đầy đủ log xử lý.
        # Tất cả các bước bên trong inspector.measure() sẽ được hiển thị trên console.
        inspector = CircuitInspector(config, debug_mode=True)

        measurement_result = inspector.measure(
            polygon_string, mode=config.execution_mode
        )

        mode_width_px = 0.0
        if measurement_result:
            mode_width_px = measurement_result.width

        visualizer = ResultVisualizer(config)
        visualizer.visualize(
            inspector.img_original,
            polygon_string,
            measurement_result,
            config.execution_mode,
            mode_width_px,
            inspector.contours,
        )

    except FileNotFoundError:
        print(f"❌ Lỗi nghiêm trọng: Không tìm thấy file ảnh hoặc cấu hình.")
    except ValueError as e:
        print(f"❌ Lỗi cấu hình hoặc dữ liệu: {e}")
    except Exception as e:
        print(f"❌ Đã xảy ra lỗi không mong muốn: {e}")
        # Truy cập debug_mode thông qua config.debug.debug_mode
        if "config" in locals() and config.debug.debug_mode:
            import traceback

            traceback.print_exc()
