import sys
import os
import subprocess
import re
import shutil
from pathlib import Path
import csv
from datetime import datetime

# --- IMPORT THƯ VIỆN CHO BIỂU ĐỒ ---
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
except ImportError as e:
    print(
        f"LỖI: Thiếu thư viện '{e.name}'. Vui lòng cài đặt bằng: pip install pandas matplotlib"
    )
    sys.exit(1)

# --- IMPORT TRỰC TIẾP TỪ FILE PROCESSOR ---
try:
    from processor import CircuitInspector, AppConfig
except ImportError:
    print(
        "LỖI: Không tìm thấy file 'processor.py'. Vui lòng đặt file này cùng thư mục."
    )
    sys.exit(1)

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QGraphicsView,
    QGraphicsScene,
    QFrame,
    QFileDialog,
    QMessageBox,
    QRadioButton,
    QDialog,
    QCheckBox,
    QPlainTextEdit,
    QGraphicsOpacityEffect,
)
from PyQt6.QtGui import QPixmap, QFont, QColor, QBrush, QKeyEvent, QPainter
from PyQt6.QtCore import (
    Qt,
    QRunnable,
    QThreadPool,
    pyqtSignal,
    QObject,
    QPropertyAnimation,
    QEasingCurve,
)


# --- CÁC LỚP HỖ TRỢ ---
class StreamRedirect(QObject):
    textWritten = pyqtSignal(str)

    def write(self, text):
        self.textWritten.emit(str(text))

    def flush(self):
        pass


class WorkerSignals(QObject):
    finished, error, result = pyqtSignal(), pyqtSignal(str), pyqtSignal(dict)


class AnalysisWorker(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs, self.signals = (
            fn,
            args,
            kwargs,
            WorkerSignals(),
        )

    def run(self):
        try:
            self.signals.result.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:
            import traceback

            self.signals.error.emit(f"Lỗi trong Worker: {e}\n{traceback.format_exc()}")
        finally:
            self.signals.finished.emit()


class StatusIcon(QWidget):
    def __init__(self, status="pending"):
        super().__init__()
        self.setFixedSize(12, 12)
        self.status = status

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        color_map = {
            "unprocessed": "#a0aec0",
            "processing": "#63b3ed",
            "pending": "#fbbf24",
            "accepted": "#34d399",
            "rejected": "#f87171",
            "no_defect": "#48bb78",
            "error": "#ed8936",
        }
        painter.setBrush(QBrush(QColor(color_map.get(self.status, "gray"))))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(0, 0, self.width(), self.height())


class ResultListItem(QWidget):
    def __init__(self, result_data):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        status = result_data.get("status", "unprocessed")
        self.status_icon = StatusIcon(status)
        text_widget = QWidget()
        text_layout = QVBoxLayout(text_widget)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(0)
        id_label = QLabel(result_data["id"])
        id_label.setFont(QFont("Inter", 10, QFont.Weight.Bold))
        id_label.setWordWrap(True)
        status_text = status.replace("_", " ").capitalize()
        if status == "error":
            status_text = "Lỗi xử lý"
        defect_text = result_data.get("defectType", status_text)
        defect_label = QLabel(defect_text)
        defect_label.setFont(QFont("Inter", 9))
        defect_label.setStyleSheet("color: #a0aec0;")
        defect_label.setWordWrap(True)
        text_layout.addWidget(id_label)
        text_layout.addWidget(defect_label)
        layout.addWidget(self.status_icon)
        layout.addWidget(text_widget)
        layout.addStretch()


class StatsChartDialog(QDialog):
    def __init__(self, decision_counts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Biểu đồ Thống kê Quyết định")
        self.setStyleSheet("background-color: #2d3748; color: white;")
        self.setMinimumSize(600, 600)
        try:
            plt.rcParams["font.family"] = "Arial"
        except:
            print(
                "Cảnh báo: Không tìm thấy font 'Arial'. Tiêu đề có thể không hiển thị đúng tiếng Việt."
            )
            plt.rcParams["font.family"] = "sans-serif"
        self.figure = Figure(facecolor="#1a202c")
        self.canvas = FigureCanvas(self.figure)
        self.plot(decision_counts)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)

    def plot(self, decision_counts):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        labels_map = {"accepted": "Chấp nhận", "rejected": "Từ chối"}
        labels = decision_counts.index.map(labels_map)
        sizes = decision_counts.values
        colors = ["#34d399", "#f87171"]
        total_decisions = sizes.sum()
        bars = ax.bar(labels, sizes, color=colors, width=0.5)
        for bar in bars:
            yval = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                yval,
                int(yval),
                va="bottom",
                ha="center",
                color="white",
                fontsize=12,
            )
        ax.set_facecolor("#2d3748")
        ax.set_ylabel("Số lượng", color="white", fontsize=12)
        ax.tick_params(axis="y", colors="white")
        ax.tick_params(axis="x", colors="white", labelsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("gray")
        ax.spines["bottom"].set_color("gray")
        if sizes.max() > 0:
            ax.set_ylim(bottom=0, top=sizes.max() * 1.15)
        ax.set_title(
            f"Thống kê Quyết định\nTổng cộng: {total_decisions} quyết định",
            fontsize=16,
            color="white",
            pad=20,
        )
        self.figure.tight_layout()
        self.canvas.draw()


# =============================================================================
# LỚP ỨNG DỤNG CHÍNH
# =============================================================================
class ReviewApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ứng dụng Đánh giá Kết quả AI")
        self.setGeometry(100, 100, 1200, 850)
        self.setStyleSheet("background-color: #1a202c; color: white;")
        self.script_dir = Path(os.getcwd()).resolve()
        self.results_data = []
        self.threadpool = QThreadPool()
        self.is_batch_running = False
        self.accepted_count = 0
        self.rejected_count = 0
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.addWidget(self.create_left_panel(), 1)
        main_layout.addWidget(self.create_right_panel(), 3)
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.stdout_redirect = StreamRedirect()
        self.stdout_redirect.textWritten.connect(self.append_to_log)
        sys.stdout = self.stdout_redirect
        sys.stderr = self.stdout_redirect
        self.update_button_states()
        print(f"Sử dụng tối đa {self.threadpool.maxThreadCount()} luồng")
        print(f"Thư mục làm việc: {self.script_dir}")
        print("Sẵn sàng nhận lệnh.")

    def append_to_log(self, text):
        self.log_viewer.insertPlainText(text)
        self.log_viewer.verticalScrollBar().setValue(
            self.log_viewer.verticalScrollBar().maximum()
        )

    def closeEvent(self, event):
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        print("Ứng dụng đã đóng.")
        super().closeEvent(event)

    def show_stats_popup(self):
        if not self.results_data:
            self.show_message("Thông báo", "Chưa có dữ liệu ảnh nào được tải.")
            return
        base_folder = os.path.dirname(self.results_data[0]["original_image_path"])
        csv_path = os.path.join(base_folder, "results_log.csv")
        if not os.path.exists(csv_path):
            self.show_message(
                "Thông báo",
                f"Không tìm thấy file 'results_log.csv' trong thư mục:\n{base_folder}",
            )
            return
        try:
            df = pd.read_csv(csv_path)
            decision_df = df[df["decision"].isin(["accepted", "rejected"])]
            if decision_df.empty:
                self.show_message(
                    "Thông báo",
                    "Chưa có quyết định 'accepted' hoặc 'rejected' nào trong file log.",
                )
                return
            decision_counts = decision_df["decision"].value_counts()
            dialog = StatsChartDialog(decision_counts, self)
            dialog.exec()
        except Exception as e:
            self.show_message(
                "Lỗi", f"Không thể tạo biểu đồ từ file CSV:\n{e}", is_error=True
            )

    def show_message(self, title, message, is_error=False):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.setIcon(
            QMessageBox.Icon.Critical if is_error else QMessageBox.Icon.Information
        )
        msg_box.exec()
        log_prefix = "LỖI:" if is_error else "THÔNG BÁO:"
        print(f"[{log_prefix}] {title} - {message}\n")

    def get_current_mode(self):
        return "width" if self.radio_width.isChecked() else "gap"

    def create_left_panel(self):
        left_panel = QFrame()
        left_panel.setStyleSheet("background-color: #2d3748; border-radius: 12px;")
        layout = QVBoxLayout(left_panel)
        base_style = (
            "QPushButton { color: white; font-size: 14px; font-weight: bold; padding: 12px; border-radius: 8px; border: 1px solid #2d3748; }"
            "QPushButton:disabled { background-color: #4a5568; color: #a0aec0; }"
        )

        def btn_style(base, hover, pressed, margin="0px 10px 5px 10px"):
            return (
                base_style
                + f"QPushButton {{ background-color: {base}; margin: {margin}; }} QPushButton:hover {{ background-color: {hover}; }} QPushButton:pressed {{ background-color: {pressed}; }}"
            )

        self.load_files_btn = QPushButton("📂    Tải nhiều ảnh")
        self.load_files_btn.setStyleSheet(
            btn_style("#4a5568", "#718096", "#2d3748", "10px 10px 5px 10px")
        )
        self.load_folder_btn = QPushButton("📁    Tải thư mục")
        self.load_folder_btn.setStyleSheet(
            btn_style("#4a5568", "#718096", "#2d3748", "0px 10px 10px 10px")
        )
        mode_box = QFrame()
        mode_box.setStyleSheet(
            "margin: 0 10px 10px 10px; padding: 10px; border: 1px solid #4a5568; border-radius: 8px;"
        )
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.addWidget(QLabel("Chọn chế độ đo:"))
        self.radio_gap = QRadioButton("Đo khoảng cách (Gap)")
        self.radio_width = QRadioButton("Đo độ rộng (Width)")
        self.radio_width.setChecked(True)
        self.debug_checkbox = QCheckBox("Bật chế độ Debug")
        self.debug_checkbox.setStyleSheet("margin-top: 5px;")
        mode_layout.addWidget(self.radio_gap)
        mode_layout.addWidget(self.radio_width)
        mode_layout.addWidget(self.debug_checkbox)
        self.process_btn = QPushButton("▶️    Xử lý ảnh được chọn")
        self.process_btn.setStyleSheet(btn_style("#3182ce", "#63b3ed", "#2b6cb0"))
        self.process_all_btn = QPushButton("⏯️    Xử lý tất cả")
        self.process_all_btn.setStyleSheet(btn_style("#2c5282", "#4c51bf", "#2a4365"))
        self.stop_process_btn = QPushButton("⏹️    Dừng xử lý")
        self.stop_process_btn.setStyleSheet(btn_style("#c53030", "#f56565", "#9b2c2c"))
        self.stop_process_btn.hide()
        self.stats_btn = QPushButton("📊    Thống kê")
        self.stats_btn.setStyleSheet(
            btn_style("#b7791f", "#d69e2e", "#975a16", "0px 10px 10px 10px")
        )
        list_style = "QListWidget { border: none; } QListWidget::item:selected { background-color: #4a5568; border-radius: 6px; }"
        unprocessed_title = QLabel("Danh sách chờ xử lý")
        unprocessed_title.setFont(QFont("Inter", 12, QFont.Weight.Bold))
        self.unprocessed_list_widget = QListWidget()
        self.unprocessed_list_widget.setStyleSheet(list_style)
        processed_title = QLabel("Danh sách đã xử lý")
        processed_title.setFont(QFont("Inter", 12, QFont.Weight.Bold))
        self.processed_list_widget = QListWidget()
        self.processed_list_widget.setStyleSheet(list_style)
        layout.addWidget(self.load_files_btn)
        layout.addWidget(self.load_folder_btn)
        layout.addWidget(mode_box)
        layout.addWidget(self.process_btn)
        layout.addWidget(self.process_all_btn)
        layout.addWidget(self.stop_process_btn)
        layout.addWidget(self.stats_btn)
        layout.addWidget(unprocessed_title)
        layout.addWidget(self.unprocessed_list_widget, 1)
        layout.addWidget(processed_title)
        layout.addWidget(self.processed_list_widget, 1)
        self.load_files_btn.clicked.connect(self.select_multiple_files)
        self.load_folder_btn.clicked.connect(self.select_folder)
        self.process_btn.clicked.connect(self.process_selected_image)
        self.process_all_btn.clicked.connect(self.start_batch_processing)
        self.stop_process_btn.clicked.connect(self.stop_batch_processing)
        self.stats_btn.clicked.connect(self.show_stats_popup)
        self.unprocessed_list_widget.itemSelectionChanged.connect(
            self.on_unprocessed_selection_changed
        )
        self.unprocessed_list_widget.installEventFilter(self)
        self.processed_list_widget.itemSelectionChanged.connect(
            self.on_processed_selection_changed
        )
        self.processed_list_widget.installEventFilter(self)
        return left_panel

    def create_right_panel(self):
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(15)
        self.image_view = QGraphicsView()
        self.image_scene = QGraphicsScene()
        self.image_view.setScene(self.image_scene)
        self.image_view.setStyleSheet(
            "background-color: #2d3748; border: none; border-radius: 12px;"
        )
        info_panel = QFrame()
        info_panel.setStyleSheet(
            "background-color: #2d3748; border-radius: 12px; padding: 15px;"
        )
        info_panel.setFixedHeight(200)
        info_layout = QVBoxLayout(info_panel)
        self.result_title = QLabel("Tải ảnh để bắt đầu")
        self.result_title.setFont(QFont("Inter", 10, QFont.Weight.Bold))
        self.result_title.setStyleSheet("color: #63b3ed;")
        details_layout = QHBoxLayout()
        defect_widget = QWidget()
        defect_v_layout = QVBoxLayout(defect_widget)
        defect_v_layout.addWidget(QLabel("Loại lỗi"))
        self.defect_value = QLabel("-")
        defect_v_layout.addWidget(self.defect_value)
        measurement_widget = QWidget()
        measurement_v_layout = QVBoxLayout(measurement_widget)
        measurement_v_layout.addWidget(QLabel("Thông số đo (px)"))
        self.measurement_value = QLabel("-")
        measurement_v_layout.addWidget(self.measurement_value)
        details_layout.addWidget(defect_widget)
        details_layout.addWidget(measurement_widget)
        button_layout = QHBoxLayout()
        self.reject_btn = QPushButton("Từ chối (R)")
        self.accept_btn = QPushButton("Chấp nhận (A)")
        self.accept_opacity_effect = QGraphicsOpacityEffect(self.accept_btn)
        self.reject_opacity_effect = QGraphicsOpacityEffect(self.reject_btn)
        self.accept_btn.setGraphicsEffect(self.accept_opacity_effect)
        self.reject_btn.setGraphicsEffect(self.reject_opacity_effect)
        self.accept_fade_in = self.create_fade_animation(self.accept_opacity_effect)
        self.reject_fade_in = self.create_fade_animation(self.reject_opacity_effect)
        button_layout.addStretch()
        button_layout.addWidget(self.reject_btn)
        button_layout.addWidget(self.accept_btn)
        info_layout.addWidget(self.result_title)
        info_layout.addLayout(details_layout)
        info_layout.addStretch()
        info_layout.addLayout(button_layout)
        log_title = QLabel("Log hệ thống")
        log_title.setFont(QFont("Inter", 11, QFont.Weight.Bold))
        self.log_viewer = QPlainTextEdit()
        self.log_viewer.setReadOnly(True)
        self.log_viewer.setStyleSheet(
            "background-color: #2d3748; border-radius: 8px; font-family: 'Courier New', monospace; color: #cbd5e0; padding: 5px;"
        )
        self.log_viewer.setFixedHeight(150)
        right_layout.addWidget(self.image_view, 1)
        right_layout.addWidget(info_panel)
        right_layout.addWidget(log_title)
        right_layout.addWidget(self.log_viewer)
        self.accept_btn.clicked.connect(lambda: self.handle_decision("accepted"))
        self.reject_btn.clicked.connect(lambda: self.handle_decision("rejected"))
        return right_panel

    def create_fade_animation(self, effect):
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(300)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.InOutQuad)
        return anim

    def update_button_states(self):
        is_running = self.is_batch_running
        self.load_files_btn.setEnabled(not is_running)
        self.load_folder_btn.setEnabled(not is_running)
        self.process_btn.setEnabled(
            not is_running and self.unprocessed_list_widget.currentItem() is not None
        )
        self.process_all_btn.setVisible(not is_running)
        self.process_all_btn.setEnabled(
            any(item["status"] == "unprocessed" for item in self.results_data)
        )
        self.stop_process_btn.setVisible(is_running)
        is_pending = False
        current_processed_item = self.processed_list_widget.currentItem()
        if current_processed_item:
            item_id = current_processed_item.data(Qt.ItemDataRole.UserRole)
            item_data = next(
                (item for item in self.results_data if item["id"] == item_id), None
            )
            if item_data and item_data.get("status") == "pending":
                is_pending = True
        is_currently_visible = self.accept_btn.isVisible()
        if is_pending and not is_currently_visible:
            self.accept_btn.setVisible(True)
            self.reject_btn.setVisible(True)
            self.accept_fade_in.start()
            self.reject_fade_in.start()
        elif not is_pending and is_currently_visible:
            self.accept_btn.setVisible(False)
            self.reject_btn.setVisible(False)
        self.accept_btn.setEnabled(is_pending)
        self.reject_btn.setEnabled(is_pending)

    def handle_decision(self, decision):
        current_item = self.processed_list_widget.currentItem()
        if not current_item:
            return
        image_id = current_item.data(Qt.ItemDataRole.UserRole)
        result_item = next(
            (item for item in self.results_data if item["id"] == image_id), None
        )
        if not result_item or result_item.get("status") != "pending":
            return
        result_item["status"] = decision
        if decision == "accepted":
            self.accepted_count += 1
        elif decision == "rejected":
            self.rejected_count += 1
        self.write_to_csv(result_item)
        try:
            if "result_image_path" in result_item and os.path.exists(
                result_item["result_image_path"]
            ):
                result_path = Path(result_item["result_image_path"])
                base_folder = result_path.parent.parent
                decision_folder = base_folder / decision
                decision_folder.mkdir(exist_ok=True)
                new_path = decision_folder / result_path.name
                shutil.move(str(result_path), str(new_path))
                result_item["result_image_path"] = str(new_path)
        except Exception as e:
            print(f"Lỗi khi di chuyển file cho '{result_item['id']}': {e}")
        self.processed_list_widget.blockSignals(True)
        self.update_all_lists()
        next_pending_row = -1
        for row in range(self.processed_list_widget.count()):
            item_id_loop = self.processed_list_widget.item(row).data(
                Qt.ItemDataRole.UserRole
            )
            item_data_loop = next(
                (d for d in self.results_data if d["id"] == item_id_loop), None
            )
            if item_data_loop and item_data_loop.get("status") == "pending":
                next_pending_row = row
                break
        if next_pending_row != -1:
            self.processed_list_widget.setCurrentRow(next_pending_row)
        self.processed_list_widget.blockSignals(False)
        self.display_selected_item()

    def display_selected_item(self):
        current_item = (
            self.unprocessed_list_widget.currentItem()
            or self.processed_list_widget.currentItem()
        )
        if not current_item:
            self.update_button_states()
            return
        image_id = current_item.data(Qt.ItemDataRole.UserRole)
        result_data = next(
            (item for item in self.results_data if item["id"] == image_id), None
        )
        if not result_data:
            return
        self.result_title.setText(f"ID: {result_data['id']}")
        self.defect_value.setText(result_data.get("defectType", "-"))
        self.measurement_value.setText(result_data.get("measurement", "-"))
        image_path = result_data.get(
            "result_image_path", result_data.get("original_image_path")
        )
        self.image_scene.clear()
        if image_path and os.path.exists(image_path):
            pixmap = QPixmap(image_path)
            self.image_scene.addPixmap(pixmap)
            self.image_view.fitInView(
                self.image_scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio
            )
        else:
            original_path = result_data.get("original_image_path")
            if original_path and os.path.exists(original_path):
                pixmap = QPixmap(original_path)
                self.image_scene.addPixmap(pixmap)
                self.image_view.fitInView(
                    self.image_scene.itemsBoundingRect(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                )
        self.update_button_states()

    def on_unprocessed_selection_changed(self):
        if (
            self.unprocessed_list_widget.currentItem()
            and self.unprocessed_list_widget.hasFocus()
        ):
            self.processed_list_widget.clearSelection()
            self.display_selected_item()

    def on_processed_selection_changed(self):
        if (
            self.processed_list_widget.currentItem()
            and self.processed_list_widget.hasFocus()
        ):
            self.unprocessed_list_widget.clearSelection()
            self.display_selected_item()

    def eventFilter(self, source, event):
        if event.type() == QKeyEvent.Type.KeyPress:
            if source is self.unprocessed_list_widget and (
                event.key() == Qt.Key.Key_Return or event.key() == Qt.Key.Key_Space
            ):
                self.process_selected_image()
                return True
            elif source is self.processed_list_widget:
                if event.key() == Qt.Key.Key_A:
                    if self.accept_btn.isEnabled():
                        self.accept_btn.click()
                    return True
                elif event.key() == Qt.Key.Key_R:
                    if self.reject_btn.isEnabled():
                        self.reject_btn.click()
                    return True
        return super().eventFilter(source, event)

    def run_analysis_on_image(self, image_path, image_id):
        image_name = os.path.basename(image_path)
        print(f"--- Bắt đầu xử lý: {image_name} ---")
        script_path_detect = str(self.script_dir / "AIDetect.py")
        cmd_detect = [
            sys.executable,
            script_path_detect,
            "--image_path",
            str(image_path),
            "--confidence",
            "0.4",
        ]
        proc_detect = subprocess.run(
            cmd_detect, capture_output=True, text=True, encoding="utf-8", timeout=60
        )
        result_payload = {"id": image_id}
        if proc_detect.returncode != 0:
            error_msg = f"AIDetect.py thất bại: {proc_detect.stderr.strip()}"
            print(error_msg)
            result_payload.update({"status": "error", "error": error_msg})
            return result_payload
        full_output = proc_detect.stdout.strip()
        valid_result_line = None
        for line in reversed(full_output.splitlines()):
            line = line.strip()
            if re.match(r"(\w+)\s\(([\d,.-]+)\)", line) or line.lower() == "no detect":
                valid_result_line = line
                break
        if valid_result_line is None:
            error_msg = f"Không tìm thấy dòng kết quả hoặc 'no detect' trong output:\n{full_output}"
            print(error_msg)
            result_payload.update({"status": "error", "error": error_msg})
            return result_payload
        if valid_result_line.lower() == "no detect":
            print("INFO: AIDetect không tìm thấy lỗi nào.")
            result_payload.update({"status": "no_defect"})
            return result_payload
        match = re.match(r"(\w+)\s\(([\d,.-]+)\)", valid_result_line)
        if not match:
            error_msg = f"Dòng kết quả tìm thấy không hợp lệ: '{valid_result_line}'"
            print(error_msg)
            result_payload.update({"status": "error", "error": error_msg})
            return result_payload
        defect_type, poly_str = match.groups()
        print(f"Phát hiện '{defect_type}' với polygon: {poly_str[:30]}...")
        try:
            app_config = AppConfig(image_path=str(image_path))
            is_debug = self.debug_checkbox.isChecked()
            inspector = CircuitInspector(config=app_config, debug_mode=is_debug)
            current_mode = self.get_current_mode()
            measurement_result = inspector.measure(poly_str=poly_str, mode=current_mode)
            payload_update = {
                "defectType": defect_type,
                "status": "pending",
                "mode": current_mode,
                "poly_str": poly_str,
            }
            if measurement_result:
                payload_update["measurement"] = f"{measurement_result.width:.2f}"
                payload_update["p1"] = (
                    f"{measurement_result.p1[0]:.2f},{measurement_result.p1[1]:.2f}"
                )
                payload_update["p2"] = (
                    f"{measurement_result.p2[0]:.2f},{measurement_result.p2[1]:.2f}"
                )
            else:
                payload_update["measurement"] = "N/A"
                payload_update["p1"] = "N/A"
                payload_update["p2"] = "N/A"
            temp_result_image_path = self.script_dir / "result.jpg"
            if not is_debug and (
                not measurement_result or not temp_result_image_path.exists()
            ):
                error_msg = "Processor không tạo ra kết quả đo hoặc ảnh."
                print(error_msg)
                result_payload.update(
                    {"status": "error", "error": error_msg, "defectType": defect_type}
                )
                return result_payload
            if temp_result_image_path.exists():
                image_dir = Path(image_path).parent
                results_subdir = image_dir / "_results"
                results_subdir.mkdir(exist_ok=True)
                new_result_image_name = f"{Path(image_name).stem}_result.jpg"
                final_result_image_path = results_subdir / new_result_image_name
                shutil.move(str(temp_result_image_path), str(final_result_image_path))
                print(f"Đã lưu kết quả vào: {final_result_image_path}")
                result_payload["result_image_path"] = str(final_result_image_path)
            result_payload.update(payload_update)
            return result_payload
        except Exception as e:
            import traceback

            error_msg = (
                f"LỖI nghiêm trọng trong processor: {e}\n{traceback.format_exc()}"
            )
            print(error_msg)
            return {"id": image_id, "status": "error", "error": error_msg}

    def select_multiple_files(self, *args, **kwargs):
        if self.is_batch_running:
            return
        image_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn một hoặc nhiều ảnh",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp)",
        )
        if image_paths:
            self.load_image_paths(image_paths)

    def select_folder(self, *args, **kwargs):
        if self.is_batch_running:
            return
        folder_path = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa ảnh")
        if folder_path:
            image_paths = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            ]
            if image_paths:
                self.load_image_paths(image_paths)
            else:
                self.show_message(
                    "Thông báo", "Không tìm thấy tệp ảnh nào trong thư mục đã chọn."
                )

    def load_image_paths(self, image_paths):
        self.results_data.clear()
        self.accepted_count, self.rejected_count = 0, 0
        for path in image_paths:
            self.results_data.append(
                {
                    "id": Path(path).stem,
                    "original_image_path": path,
                    "status": "unprocessed",
                }
            )
        self.update_all_lists()
        if self.unprocessed_list_widget.count() > 0:
            self.unprocessed_list_widget.setCurrentRow(0)

    def process_selected_image(self, *args, **kwargs):
        if not self.unprocessed_list_widget.currentItem() or self.is_batch_running:
            return
        item_widget = self.unprocessed_list_widget.currentItem()
        image_id = item_widget.data(Qt.ItemDataRole.UserRole)
        item_data = next(
            (item for item in self.results_data if item["id"] == image_id), None
        )
        if not item_data or item_data["status"] != "unprocessed":
            return
        item_data["status"] = "processing"
        self.update_all_lists()
        self.update_button_states()
        worker = AnalysisWorker(
            self.run_analysis_on_image,
            item_data["original_image_path"],
            item_data["id"],
        )
        worker.signals.result.connect(self.handle_analysis_result)
        worker.signals.error.connect(self.handle_analysis_error)
        worker.signals.finished.connect(self.handle_analysis_finished)
        self.threadpool.start(worker)

    def start_batch_processing(self, *args, **kwargs):
        unprocessed_items = [
            item for item in self.results_data if item["status"] == "unprocessed"
        ]
        if not unprocessed_items:
            self.show_message("Thông báo", "Không có ảnh nào cần xử lý.")
            return
        self.is_batch_running = True
        self.update_button_states()
        self.process_next_in_batch(unprocessed_items)

    def stop_batch_processing(self, *args, **kwargs):
        self.is_batch_running = False

    def process_next_in_batch(self, items_queue):
        if not items_queue or not self.is_batch_running:
            self.is_batch_running = False
            self.update_button_states()
            msg = "Đã xử lý xong." if not items_queue else "Đã dừng xử lý hàng loạt."
            self.show_message("Thông báo", msg)
            return
        item_data = items_queue.pop(0)
        item_data["status"] = "processing"
        self.update_all_lists()
        worker = AnalysisWorker(
            self.run_analysis_on_image,
            item_data["original_image_path"],
            item_data["id"],
        )
        worker.signals.result.connect(self.handle_analysis_result)
        worker.signals.error.connect(self.handle_analysis_error)
        worker.signals.finished.connect(lambda: self.process_next_in_batch(items_queue))
        self.threadpool.start(worker)

    def handle_analysis_result(self, result_payload):
        image_id = result_payload.get("id")
        if not image_id:
            return
        item_data = next(
            (item for item in self.results_data if item["id"] == image_id), None
        )
        if item_data:
            item_data.update(result_payload)
        self.update_all_lists()
        if not self.is_batch_running:
            for row in range(self.processed_list_widget.count()):
                if (
                    self.processed_list_widget.item(row).data(Qt.ItemDataRole.UserRole)
                    == image_id
                ):
                    self.processed_list_widget.setCurrentRow(row)
                    break

    def handle_analysis_error(self, error_message):
        self.show_message("Lỗi Worker", error_message, is_error=True)
        if self.is_batch_running:
            self.is_batch_running = False
        for item in self.results_data:
            if item.get("status") == "processing":
                item["status"] = "error"
                break
        self.update_all_lists()
        self.update_button_states()

    def handle_analysis_finished(self):
        print("Luồng xử lý đã kết thúc.\n")
        if not self.is_batch_running:
            self.update_button_states()

    def update_all_lists(self):
        selected_unprocessed_id = (
            self.unprocessed_list_widget.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.unprocessed_list_widget.currentItem()
            else None
        )
        selected_processed_id = (
            self.processed_list_widget.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.processed_list_widget.currentItem()
            else None
        )
        self.unprocessed_list_widget.clear()
        self.processed_list_widget.clear()
        for item_data in sorted(self.results_data, key=lambda x: x["id"]):
            list_item = QListWidgetItem()
            list_item.setData(Qt.ItemDataRole.UserRole, item_data["id"])
            custom_widget = ResultListItem(item_data)
            list_item.setSizeHint(custom_widget.sizeHint())
            target_list = (
                self.unprocessed_list_widget
                if item_data.get("status") in ["unprocessed", "processing"]
                else self.processed_list_widget
            )
            target_list.addItem(list_item)
            target_list.setItemWidget(list_item, custom_widget)
        if selected_unprocessed_id:
            for row in range(self.unprocessed_list_widget.count()):
                if (
                    self.unprocessed_list_widget.item(row).data(
                        Qt.ItemDataRole.UserRole
                    )
                    == selected_unprocessed_id
                ):
                    self.unprocessed_list_widget.setCurrentRow(row)
                    break
        if selected_processed_id:
            for row in range(self.processed_list_widget.count()):
                if (
                    self.processed_list_widget.item(row).data(Qt.ItemDataRole.UserRole)
                    == selected_processed_id
                ):
                    self.processed_list_widget.setCurrentRow(row)
                    break

    def write_to_csv(self, result_data):
        base_folder = os.path.dirname(result_data["original_image_path"])
        csv_path = os.path.join(base_folder, "results_log.csv")
        header = [
            "timestamp",
            "image_id",
            "defect_type",
            "measurement_px",
            "decision",
            "mode",
            "poly_str",
            "p1",
            "p2",
        ]
        file_exists = os.path.isfile(csv_path)
        try:
            with open(csv_path, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=header)
                if not file_exists:
                    writer.writeheader()
                row_to_write = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "image_id": result_data.get("id", "N/A"),
                    "defect_type": result_data.get("defectType", "N/A"),
                    "measurement_px": result_data.get("measurement", "N/A"),
                    "decision": result_data.get("status", "N/A"),
                    "mode": result_data.get("mode", "N/A"),
                    "poly_str": result_data.get("poly_str", "N/A"),
                    "p1": result_data.get("p1", "N/A"),
                    "p2": result_data.get("p2", "N/A"),
                }
                writer.writerow(row_to_write)
            print(f"Kết quả đã được ghi vào: {csv_path}")
        except Exception as e:
            print(f"Lỗi khi ghi file CSV: {e}")


if __name__ == "__main__":
    try:
        import cv2, numpy, yaml, ultralytics
    except ImportError as e:
        original_stdout = sys.stdout
        sys.stdout = sys.__stdout__
        print(
            f"Lỗi thiếu thư viện: {e.name}. Vui lòng cài đặt bằng 'pip install opencv-python numpy pyyaml ultralytics pandas matplotlib'"
        )
        sys.stdout = original_stdout
        sys.exit(1)
    app = QApplication(sys.argv)
    window = ReviewApp()
    window.show()
    sys.exit(app.exec())
