import cv2
import numpy as np
import math
import yaml
from typing import Tuple, Optional, List
from dataclasses import dataclass

# =============================================================================
# PHẦN 1: CẤU HÌNH VÀ CÁC LỚP DỮ LIỆU (KHÔNG THAY ĐỔI)
# =============================================================================


@dataclass
class PreprocessingConfig:
    """Cấu hình cho các bước tiền xử lý ảnh."""

    bilateral_d: int = 15
    bilateral_sigma_color: int = 150
    bilateral_sigma_space: int = 150
    clahe_clip_limit: float = 2.5
    blur_kernel_size: int = 5
    min_area_threshold: int = 500


@dataclass
class MeasurementConfig:
    """Cấu hình cho các tham số đo lường."""

    min_measurement: float = 10.0
    max_measurement: float = 250.0
    polygon_distance_threshold: float = 20.0
    normal_look_around: int = 15
    max_candidate_points: int = 150


@dataclass
class MeasurementResult:
    """Lưu trữ kết quả của một phép đo."""

    p1: Tuple[float, float]
    p2: Tuple[float, float]
    width: float
    proximity: float
    tangent_vec: Optional[Tuple[float, float]] = None
    normal_vec: Optional[Tuple[float, float]] = None
    # Lưu sai số độ thẳng của vị trí đo (càng thấp càng tốt)
    straightness_error: float = 0.0

    def __repr__(self):
        return (
            f"MeasurementResult(width={self.width:.2f}, "
            f"error={self.straightness_error:.4f}, "
            f"p1=({self.p1[0]:.1f}, {self.p1[1]:.1f}), "
            f"p2=({self.p2[0]:.1f}, {self.p2[1]:.1f}))"
        )


class AppConfig:
    """Lớp cấu hình chính của ứng dụng."""

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.preprocessing = PreprocessingConfig()
        self.measurement = MeasurementConfig()

    def parse_polygon_from_string(self, poly_str: str) -> Optional[np.ndarray]:
        """Chuyển đổi một chuỗi tọa độ thành một mảng numpy."""
        try:
            points = [float(p.strip()) for p in poly_str.split(",")]
            if len(points) % 2 != 0:
                return None
            return np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        except (ValueError, IndexError):
            return None


# =============================================================================
# PHẦN 2: LỚP XỬ LÝ CHÍNH (ĐÃ CẬP NHẬT)
# =============================================================================


class CircuitInspector:
    """Xử lý hình ảnh để đo chiều rộng hoặc khoảng cách trên bảng mạch."""

    def __init__(self, config: AppConfig, debug_mode: bool = False):
        self.config = config
        self.debug_mode = debug_mode
        self.img_original = cv2.imread(self.config.image_path)
        if self.img_original is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh: {self.config.image_path}")

        self.binary_image: Optional[np.ndarray] = None
        self.roi_coords: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self.roi_offset: Tuple[int, int] = (0, 0)
        self.valid_contours_roi: List[np.ndarray] = []

    # --- THÊM MỚI ---
    def _rotate_polygon(
        self, poly: np.ndarray, angle_degrees: int = 90
    ) -> Optional[np.ndarray]:
        """Xoay một đa giác quanh tâm của nó."""
        try:
            x, y, w, h = cv2.boundingRect(poly)
            center = (x + w / 2, y + h / 2)

            # Tạo ma trận xoay
            rotation_matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)

            # Chuyển đổi định dạng polygon để áp dụng phép biến đổi
            poly_points = poly.reshape(-1, 2).astype(np.float32)

            # Áp dụng phép xoay
            transformed_points = cv2.transform(
                np.array([poly_points]), rotation_matrix
            )[0]

            # Chuyển về định dạng ban đầu
            rotated_poly = transformed_points.astype(np.int32).reshape((-1, 1, 2))
            return rotated_poly
        except Exception as e:
            if self.debug_mode:
                print(f" Lỗi khi xoay polygon: {e}")
            return None

    def measure(
        self, poly_str: str, mode: str = "width"
    ) -> Optional[MeasurementResult]:
        """Hàm điều phối chính để thực hiện quy trình đo lường."""
        poly = self.config.parse_polygon_from_string(poly_str)
        if poly is None:
            print("❌ Lỗi: Polygon không hợp lệ.")
            return None

        if self.debug_mode:
            print("\n" + "=" * 70)
            print(f"⚙️  BẮT ĐẦU QUY TRÌNH ĐO LƯỜNG (CHẾ ĐỘ: {mode.upper()})")
            print("=" * 70)

        rotated_poly_for_viz = None  # --- THÊM MỚI ---
        try:
            # --- BƯỚC 1 ---
            if self.debug_mode:
                print("\n[BƯỚC 1]: TIỀN XỬ LÝ ẢNH VÀ CHỌN CONTOUR MỤC TIÊU")
            target_contour = self._preprocess_and_select_contour(poly, mode)
            if self.debug_mode:
                print("✅  Hoàn thành Bước 1: Đã xác định được contour mục tiêu.")

        except RuntimeError as e:
            print(f"❌ Lỗi ở Bước 1: {e}")
            if self.debug_mode:
                self._visualize_results(poly, None, [], None, mode, "Failure")
            return None

        # --- BƯỚC 2 ---
        if self.debug_mode:
            print("\n[BƯỚC 2]: TÌM CÁC ỨNG VIÊN ĐO LƯỜNG (PHƯƠNG PHÁP CHÍNH)")
        all_measurements = self._find_all_measurements(
            target_contour, poly, is_fallback=False
        )

        if not all_measurements:
            if self.debug_mode:
                print(
                    "\n[BƯỚC 2 - FALLBACK]: KHÔNG TÌM THẤY KẾT QUẢ, THỬ PHƯƠNG PHÁP DỰ PHÒNG"
                )
            all_measurements = self._find_all_measurements(
                target_contour, poly, is_fallback=True
            )

        # --- THAY ĐỔI: THÊM BƯỚC FALLBACK XOAY POLYGON ---
        if not all_measurements:
            if self.debug_mode:
                print(
                    "\n[BƯỚC 2 - ROTATION FALLBACK]: Vẫn không có kết quả, thử xoay polygon 90 độ..."
                )
            rotated_poly = self._rotate_polygon(poly, 90)
            if rotated_poly is not None:
                rotated_poly_for_viz = rotated_poly  # Lưu lại để visualize
                # Thử lại với phương pháp chính trên polygon đã xoay
                all_measurements = self._find_all_measurements(
                    target_contour, rotated_poly, is_fallback=False
                )
                if self.debug_mode:
                    print(
                        f"    -> Kết quả sau khi xoay: tìm thấy {len(all_measurements)} ứng viên."
                    )

        if self.debug_mode:
            print(
                f"✅  Hoàn thành Bước 2: Tìm thấy tổng cộng {len(all_measurements)} ứng viên đo lường."
            )

        # --- BƯỚC 3 ---
        if self.debug_mode:
            print("\n[BƯỚC 3]: LỌC VÀ CHỌN KẾT QUẢ TỐT NHẤT")

        final_measurement = None
        if not all_measurements:
            if self.debug_mode:
                print("❌  Không có ứng viên nào hợp lệ để lựa chọn.")
        else:
            all_measurements.sort(key=lambda m: m.straightness_error)
            final_measurement = all_measurements[0]
            if self.debug_mode:
                print(
                    f"ℹ️   Sắp xếp {len(all_measurements)} ứng viên dựa trên sai số độ thẳng (thấp đến cao)."
                )
                print(
                    f"✅  Hoàn thành Bước 3: Chọn ứng viên tốt nhất với sai số thẳng = {final_measurement.straightness_error:.4f}"
                )

        # --- BƯỚC 4 ---
        if self.debug_mode:
            print("\n[BƯỚC 4]: TRỰC QUAN HÓA VÀ LƯU KẾT QUẢ")
            self._visualize_results(
                poly=poly,
                target_contour=target_contour,
                all_measurements=all_measurements,
                final_measurement=final_measurement,
                mode=mode,
                window_title="Debug Visualization",
                rotated_poly=rotated_poly_for_viz,  # --- THÊM MỚI ---
            )
            print(
                "ℹ️   Cửa sổ trực quan hóa gỡ lỗi đang hiển thị (nhấn phím bất kỳ để đóng)."
            )

        if final_measurement:
            self.save_result_image(poly, final_measurement)
            return final_measurement

        return None

    def _preprocess_and_select_contour(self, poly: np.ndarray, mode: str) -> np.ndarray:
        """Cắt ROI, tiền xử lý và chọn ra contour mục tiêu duy nhất."""
        x, y, w, h = cv2.boundingRect(poly)
        margin = 200
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(self.img_original.shape[1], x + w + margin), min(
            self.img_original.shape[0], y + h + margin
        )
        self.roi_offset = (x1, y1)
        self.roi_coords = (x1, y1, x2, y2)
        roi = self.img_original[y1:y2, x1:x2]
        if self.debug_mode:
            print(f"  - (1.1) Đã cắt vùng quan tâm (ROI) tại [{x1}, {y1}, {x2}, {y2}].")

        cfg = self.config.preprocessing
        processed = cv2.bilateralFilter(
            roi, cfg.bilateral_d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space
        )
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.medianBlur(gray, cfg.blur_kernel_size)
        if self.debug_mode:
            print("  - (1.2) Áp dụng các bộ lọc: Bilateral, CLAHE, Median Blur.")

        _, binary_image = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if self.debug_mode:
            print("  - (1.3) Tạo ảnh nhị phân bằng ngưỡng Otsu.")

        if mode == "gap":
            binary_image = cv2.bitwise_not(binary_image)
            if self.debug_mode:
                print("  - (1.4) Đảo ngược ảnh nhị phân cho chế độ 'gap'.")

        close_kernel = np.ones((5, 5), np.uint8)
        binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, close_kernel)
        open_kernel = np.ones((3, 3), np.uint8)
        self.binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, open_kernel)
        if self.debug_mode:
            print(
                "  - (1.5) Áp dụng phép toán hình thái học (Close, Open) để làm mịn và loại bỏ nhiễu."
            )
            cv2.imwrite("binary_debug.jpg", self.binary_image)
            print("      -> Đã lưu ảnh nhị phân vào 'binary_debug.jpg'.")

        contours, _ = cv2.findContours(
            self.binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            raise RuntimeError("Không tìm thấy contour nào trong ROI")
        if self.debug_mode:
            print(f"  - (1.6) Tìm contours: Tìm thấy {len(contours)} contours ban đầu.")

        self.valid_contours_roi = [
            c for c in contours if cv2.contourArea(c) >= cfg.min_area_threshold
        ]
        if not self.valid_contours_roi:
            raise RuntimeError("Không có contour nào đủ lớn được tìm thấy.")
        if self.debug_mode:
            print(
                f"      -> Lọc theo diện tích (>= {cfg.min_area_threshold}px): Còn lại {len(self.valid_contours_roi)} contours."
            )

        poly_roi = poly - self.roi_offset
        poly_mask = np.zeros_like(self.binary_image)
        cv2.fillPoly(poly_mask, [poly_roi], 255)

        target_contour, max_intersection_area = None, 0
        if self.debug_mode:
            print(
                "  - (1.7) Chọn contour mục tiêu bằng cách tìm vùng giao lớn nhất với polygon đầu vào."
            )
        for c in self.valid_contours_roi:
            contour_mask = np.zeros_like(self.binary_image)
            cv2.drawContours(contour_mask, [c], -1, 255, -1)
            intersection_mask = cv2.bitwise_and(poly_mask, contour_mask)
            intersection_area = np.sum(intersection_mask)
            if intersection_area > max_intersection_area:
                max_intersection_area, target_contour = intersection_area, c

        if target_contour is None:
            raise RuntimeError("Không có contour nào giao với polygon đầu vào.")

        return target_contour + self.roi_offset

    def _find_all_measurements(
        self, contour: np.ndarray, poly: np.ndarray, is_fallback: bool
    ) -> List[MeasurementResult]:
        """Tìm tất cả các phép đo hợp lệ và tính điểm độ thẳng cho mỗi phép đo."""
        all_measurements = []
        all_contour_points = contour[:, 0, :].astype(np.float64)

        if self.debug_mode:
            print(
                f"  - (2.1) Tìm các điểm ứng viên trên contour (fallback={is_fallback})."
            )

        candidate_points_with_indices = []
        for i, pt in enumerate(all_contour_points):
            # Sử dụng pointPolygonTest để kiểm tra điểm có nằm trong/trên/ngoài polygon
            # và tính khoảng cách gần nhất đến cạnh polygon
            signed_dist = cv2.pointPolygonTest(poly, tuple(pt), True)
            if (
                not is_fallback
                and signed_dist <= 0  # Điểm nằm ngoài hoặc trên biên
                and abs(signed_dist)
                <= self.config.measurement.polygon_distance_threshold
            ) or (
                is_fallback and signed_dist > 5
            ):  # Fallback: điểm nằm trong và cách xa biên
                candidate_points_with_indices.append(((tuple(pt), abs(signed_dist)), i))

        candidate_points_with_indices.sort(key=lambda x: x[0][1], reverse=is_fallback)

        if self.debug_mode:
            print(
                f"      -> Tìm thấy {len(candidate_points_with_indices)} điểm ứng viên tiềm năng."
            )

        max_candidates = self.config.measurement.max_candidate_points
        if self.debug_mode:
            print(
                f"  - (2.2) Lặp qua tối đa {max_candidates} ứng viên tốt nhất để dựng phép đo."
            )

        for (p1, dist_to_poly), index in candidate_points_with_indices[:max_candidates]:
            # Đảm bảo điểm bắt đầu (p1) nằm ngoài polygon kiểm tra
            if cv2.pointPolygonTest(poly, p1, False) >= 0:
                continue

            normal_vec, tangent_vec, straightness_error = (
                self._calculate_normal_at_point(contour, index)
            )
            if normal_vec == (0, 0):
                continue

            # Thử cả 2 hướng của vector pháp tuyến
            for vec in [normal_vec, (-normal_vec[0], -normal_vec[1])]:
                p2 = self._find_crossing_point(p1, vec)
                if p2:
                    # Điểm kết thúc (p2) cũng phải nằm ngoài polygon
                    if cv2.pointPolygonTest(poly, p2, False) >= 0:
                        continue
                    width = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if (
                        self.config.measurement.min_measurement
                        <= width
                        <= self.config.measurement.max_measurement
                    ):
                        all_measurements.append(
                            MeasurementResult(
                                p1,
                                p2,
                                width,
                                dist_to_poly,
                                tangent_vec,
                                normal_vec,
                                straightness_error,
                            )
                        )
                        break  # Đã tìm thấy, không cần thử hướng ngược lại
        return all_measurements

    def _calculate_normal_at_point(
        self, contour, index
    ) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """Tính vector pháp tuyến, tiếp tuyến VÀ sai số độ thẳng."""
        num_points = len(contour)
        look_around = self.config.measurement.normal_look_around
        points = np.array(
            [
                contour[(index + i + num_points) % num_points][0]
                for i in range(-look_around, look_around + 1)
            ]
        )

        if len(points) < 2:
            return (0, 0), (0, 0), float("inf")

        # fitLine cho kết quả ổn định hơn
        line = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = line[0][0], line[1][0], line[2][0], line[3][0]

        # Tính tổng khoảng cách từ các điểm tới đường thẳng vừa fit -> độ thẳng
        total_distance = np.sum(
            np.abs(vy * (points[:, 0] - x0) - vx * (points[:, 1] - y0))
        )
        straightness_error = total_distance / len(points)

        return (-vy, vx), (vx, vy), straightness_error

    # --- THAY ĐỔI: THÊM THAM SỐ rotated_poly ---
    def _visualize_results(
        self,
        poly: np.ndarray,
        target_contour: Optional[np.ndarray],
        all_measurements: List[MeasurementResult],
        final_measurement: Optional[MeasurementResult],
        mode: str,
        window_title: str,
        rotated_poly: Optional[np.ndarray] = None,
    ):
        """Vẽ tất cả các thông tin debug lên ảnh một cách trực quan."""
        vis_img = self.img_original.copy()
        h, w, _ = vis_img.shape

        if self.roi_coords != (0, 0, 0, 0):
            x1, y1, x2, y2 = self.roi_coords
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 255), 2)  # ROI màu vàng
            cv2.putText(
                vis_img,
                "ROI",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

        for contour_roi in self.valid_contours_roi:
            cv2.drawContours(
                vis_img,
                [contour_roi + self.roi_offset],
                -1,
                (128, 128, 128),
                1,  # Contour khác màu xám
            )

        if target_contour is not None:
            cv2.drawContours(
                vis_img, [target_contour], -1, (0, 255, 0), 3
            )  # Contour mục tiêu màu xanh lá
        if poly is not None:
            cv2.polylines(vis_img, [poly], True, (0, 0, 255), 2)  # Polygon gốc màu đỏ

        # --- THÊM MỚI: Vẽ polygon đã xoay nếu có ---
        if rotated_poly is not None:
            cv2.polylines(
                vis_img, [rotated_poly], True, (255, 165, 0), 2
            )  # Polygon xoay màu cam
            cv2.putText(
                vis_img,
                "Rotated Poly",
                (rotated_poly[0][0][0], rotated_poly[0][0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 165, 0),
                2,
            )

        for m in all_measurements:
            p1, p2 = (int(m.p1[0]), int(m.p1[1])), (int(m.p2[0]), int(m.p2[1]))
            cv2.line(vis_img, p1, p2, (255, 0, 255), 1)  # Các ứng viên màu hồng
            cv2.circle(
                vis_img, p1, 3, (255, 255, 0), -1
            )  # Điểm bắt đầu ứng viên màu xanh cyan

        if final_measurement:
            self.draw_measurement_on_image(vis_img, final_measurement, is_final=True)

        overlay = vis_img.copy()
        info_box_x, info_box_y, info_box_w, info_box_h = 15, 15, 450, 160
        cv2.rectangle(
            overlay,
            (info_box_x, info_box_y),
            (info_box_x + info_box_w, info_box_y + info_box_h),
            (0, 0, 0),
            -1,
        )
        vis_img = cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0)

        font, font_scale, text_color, line_height = (
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            25,
        )
        y_text = info_box_y + 25
        cv2.putText(
            vis_img,
            f"Execution Mode: {mode.upper()}",
            (info_box_x + 10, y_text),
            font,
            font_scale,
            text_color,
            1,
        )
        y_text += line_height
        cv2.putText(
            vis_img,
            f"Contours in ROI: {len(self.valid_contours_roi)}",
            (info_box_x + 10, y_text),
            font,
            font_scale,
            text_color,
            1,
        )
        y_text += line_height
        cv2.putText(
            vis_img,
            f"Measurement Candidates: {len(all_measurements)}",
            (info_box_x + 10, y_text),
            font,
            font_scale,
            text_color,
            1,
        )
        y_text += line_height

        if final_measurement:
            cv2.putText(
                vis_img,
                f"Best Straightness Error: {final_measurement.straightness_error:.4f}",
                (info_box_x + 10, y_text),
                font,
                font_scale,
                text_color,
                1,
            )
            y_text += line_height
            cv2.putText(
                vis_img,
                f"FINAL WIDTH: {final_measurement.width:.2f} px",
                (info_box_x + 10, y_text),
                font,
                font_scale,
                (0, 255, 255),
                2,
            )
        else:
            cv2.putText(
                vis_img,
                "FINAL WIDTH: FAILED",
                (info_box_x + 10, y_text + line_height),
                font,
                font_scale,
                (0, 0, 255),
                2,
            )

        max_h, max_w = 900, 1400
        if h > max_h or w > max_w:
            vis_img = cv2.resize(
                vis_img,
                (
                    int(w * min(max_h / h, max_w / w)),
                    int(h * min(max_h / h, max_w / w)),
                ),
            )

        cv2.imshow(window_title, vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def draw_measurement_on_image(
        self, image, measurement: MeasurementResult, is_final=False
    ):
        p1_int, p2_int = (int(measurement.p1[0]), int(measurement.p1[1])), (
            int(measurement.p2[0]),
            int(measurement.p2[1]),
        )
        if is_final:
            cv2.line(image, p1_int, p2_int, (0, 0, 0), 5)
            cv2.line(
                image, p1_int, p2_int, (0, 255, 255), 3
            )  # Đường đo cuối cùng màu vàng
        else:
            cv2.line(image, p1_int, p2_int, (255, 255, 255), 3)

        cv2.circle(image, p1_int, 7, (0, 0, 0), -1)
        cv2.circle(image, p1_int, 5, (255, 255, 0), -1)
        cv2.circle(image, p2_int, 7, (0, 0, 0), -1)
        cv2.circle(image, p2_int, 5, (0, 165, 255), -1)

        if is_final:
            if measurement.tangent_vec:
                tx, ty = measurement.tangent_vec
                p_start, p_end = (int(p1_int[0] - tx * 50), int(p1_int[1] - ty * 50)), (
                    int(p1_int[0] + tx * 50),
                    int(p1_int[1] + ty * 50),
                )
                cv2.line(image, p_start, p_end, (0, 255, 0), 2)
                cv2.putText(
                    image,
                    "Tangent",
                    (p_end[0] + 5, p_end[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            if measurement.normal_vec:
                nx, ny = measurement.normal_vec
                cv2.arrowedLine(
                    image,
                    p1_int,
                    (int(p1_int[0] + nx * 60), int(p1_int[1] + ny * 60)),
                    (255, 255, 0),
                    2,
                    tipLength=0.2,
                )

        label = f"Width: {measurement.width:.2f} px"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_pos = (p1_int[0], p1_int[1] - 20)
        cv2.rectangle(
            image,
            (label_pos[0] - 5, label_pos[1] - text_h - 5),
            (label_pos[0] + text_w + 5, label_pos[1] + 5),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            image,
            label,
            (label_pos[0], label_pos[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    def save_result_image(self, poly, final_measurement, path="result.jpg"):
        result_image = self.img_original.copy()
        cv2.polylines(result_image, [poly], True, (0, 0, 255), 1)
        self.draw_measurement_on_image(result_image, final_measurement, is_final=False)
        cv2.imwrite(path, result_image)
        if self.debug_mode:
            print(f"✅  Hoàn thành Bước 4: Đã lưu ảnh kết quả vào '{path}'.")

    def _find_crossing_point(
        self, start_point, direction_vec
    ) -> Optional[Tuple[float, float]]:
        vx, vy = direction_vec
        h, w = self.binary_image.shape
        p1_roi_x, p1_roi_y = (
            start_point[0] - self.roi_offset[0],
            start_point[1] - self.roi_offset[1],
        )
        for t in range(1, int(self.config.measurement.max_measurement) + 50):
            px_roi, py_roi = int(p1_roi_x + t * vx), int(p1_roi_y + t * vy)
            if not (0 <= py_roi < h and 0 <= px_roi < w):
                return None
            if self.binary_image[py_roi, px_roi] == 0:
                p_in_x, p_in_y = p1_roi_x + (t - 1) * vx, p1_roi_y + (t - 1) * vy
                p_out_x, p_out_y = p1_roi_x + t * vx, p1_roi_y + t * vy
                return (
                    (p_in_x + p_out_x) / 2.0 + self.roi_offset[0],
                    (p_in_y + p_out_y) / 2.0 + self.roi_offset[1],
                )
        return None


# =============================================================================
# PHẦN 3: ĐIỂM VÀO CHÍNH (KHÔNG THAY ĐỔI)
# =============================================================================

if __name__ == "__main__":
    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        DEBUG_MODE = config_data.get("debug_mode", False)
        IMAGE_PATH = config_data["default"]["image_path"]
        EXECUTION_MODE = config_data["default"]["execution_mode"]
        if EXECUTION_MODE not in config_data["polygons"]:
            raise ValueError(f"Không tìm thấy polygon cho mode '{EXECUTION_MODE}'")
        POLY_STR = config_data["polygons"][EXECUTION_MODE]
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"❌ Lỗi cấu hình: {e}")
        if not isinstance(e, (KeyError, ValueError)):
            default_config = {
                "debug_mode": True,
                "default": {"image_path": "test_image.jpg", "execution_mode": "width"},
                "polygons": {
                    "width": "180, 280, 820, 280, 820, 520, 180, 520",
                    "gap": "0,0",
                },
            }
            with open("config.yaml", "w", encoding="utf-8") as f:
                yaml.dump(default_config, f, allow_unicode=True)
            print("📝 Đã tạo file config.yaml mẫu. Vui lòng chỉnh sửa và chạy lại.")
        exit()

    try:
        app_config = AppConfig(image_path=IMAGE_PATH)
        inspector = CircuitInspector(config=app_config, debug_mode=DEBUG_MODE)
        result = inspector.measure(poly_str=POLY_STR, mode=EXECUTION_MODE)
        if result:
            print(
                "\n" + "🎉" * 20 + "\n🎉 KẾT QUẢ ĐO LƯỜNG THÀNH CÔNG 🎉\n" + "🎉" * 20
            )
            print(
                f"  - Measurement: ≈ {result.width / 10:.2f} mm (tạm tính, 10px = 1mm)"
            )
            print(f"  - Chi tiết: {result}")
        else:
            print("\n" + "😢" * 20 + "\n😢 ĐO LƯỜNG THẤT BẠI 😢\n" + "😢" * 20)
    except FileNotFoundError:
        print(f"❌ Lỗi: Không tìm thấy file ảnh tại '{IMAGE_PATH}'")
    except Exception as e:
        import traceback

        print(f"❌ Đã xảy ra lỗi không mong muốn: {e}")
        if DEBUG_MODE:
            traceback.print_exc()
