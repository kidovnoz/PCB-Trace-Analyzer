#!/usr/bin/env python3
"""
AIDetect.py - Final Production Version
"""
import os
import sys
import argparse
import contextlib
import concurrent.futures
from pathlib import Path
from ultralytics import YOLO


# Context manager to suppress stdout and stderr
@contextlib.contextmanager
def suppress_stdout_stderr():
    """A context manager that redirects stdout and stderr to devnull"""
    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
            yield


class OfflineAIDetector:
    def __init__(self):
        self.engine_paths = [
            r"D:\AOI-MKAC\VRS_AI\aoi_inspection\models\OBBModel\AutoVRS_Thuadong.v1i.yolov8-obb\weights\best.engine",
            r"D:\AOI-MKAC\VRS_AI\aoi_inspection\models\OBBModel\AutoVRS_Khuyetmach.v1i.yolov8-obb\weights\best.engine",
            r"D:\AOI-MKAC\VRS_AI\aoi_inspection\models\OBBModel\AutoVRS_Nganmach.v1i.yolov8-obb\weights\best.engine",
            r"D:\AOI-MKAC\VRS_AI\aoi_inspection\models\OBBModel\AutoVRS_Vetlom.v1i.yolov8-obb\weights\best.engine",
            r"D:\AOI-MKAC\VRS_AI\aoi_inspection\models\OBBModel\AutoVRS_Xuoc.v1i.yolov8-obb\weights\best.engine",
        ]
        self.engine_names = ["Thuadong", "KhuyetMach", "NganMach", "VetLom", "Xuoc"]
        self.models = {}
        self.load_models()

    def load_models(self):
        print("Initializing models...", file=sys.stderr)
        for engine_path, engine_name in zip(self.engine_paths, self.engine_names):
            if os.path.exists(engine_path):
                try:
                    # SỬA LỖI: Tắt toàn bộ log thừa từ thư viện khi tải model
                    with suppress_stdout_stderr():
                        model = YOLO(engine_path, task="obb")
                    self.models[engine_name] = {"model": model, "type": "obb"}
                    print(f"OK: Loaded {engine_name}", file=sys.stderr)
                except Exception as e:
                    print(f"ERROR: Failed to load {engine_name}: {e}", file=sys.stderr)

        if not self.models:
            print("FATAL: No models were loaded. Check paths.", file=sys.stderr)
            sys.exit(1)

    def infer_single_model(self, model_name, image_path, conf_threshold):
        try:
            model_info = self.models[model_name]
            model = model_info["model"]
            results = model(image_path, conf=conf_threshold, verbose=False)
            detections = []

            # Logic xử lý kết quả giữ nguyên, đã rất tốt
            if (
                model_info["type"] == "obb"
                and hasattr(results[0], "obb")
                and results[0].obb
                and len(results[0].obb.xyxyxyxy) > 0
            ):
                for obb_points, conf in zip(
                    results[0].obb.xyxyxyxy.cpu().numpy(),
                    results[0].obb.conf.cpu().numpy(),
                ):
                    points = obb_points.astype(int).flatten().tolist()
                    detections.append(
                        {
                            "confidence": float(conf),
                            "class_name": model_name,
                            "coordinates": tuple(points),
                        }
                    )
            elif (
                hasattr(results[0], "boxes")
                and results[0].boxes
                and len(results[0].boxes.xyxy) > 0
            ):
                for box, conf in zip(
                    results[0].boxes.xyxy.cpu().numpy(),
                    results[0].boxes.conf.cpu().numpy(),
                ):
                    x1, y1, x2, y2 = box.astype(int)
                    polygon = (x1, y1, x2, y1, x2, y2, x1, y2)
                    detections.append(
                        {
                            "confidence": float(conf),
                            "class_name": model_name,
                            "coordinates": tuple(polygon),
                        }
                    )

            return detections
        except Exception as e:
            print(f"ERROR: Inference failed for {model_name}: {e}", file=sys.stderr)
            return []

    def detect_offline(self, image_path, confidence_threshold):
        if not os.path.exists(image_path):
            print(f"ERROR: Image not found at '{image_path}'", file=sys.stderr)
            return None

        all_detections = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.models) or 1
        ) as executor:
            futures = [
                executor.submit(
                    self.infer_single_model, name, image_path, confidence_threshold
                )
                for name in self.models.keys()
            ]
            for future in concurrent.futures.as_completed(futures):
                all_detections.extend(future.result())

        if not all_detections:
            return None

        return max(all_detections, key=lambda x: x["confidence"])


def main():
    parser = argparse.ArgumentParser(description="Offline OBB Detector")
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--confidence", type=float, required=True)
    args = parser.parse_args()

    try:
        detector = OfflineAIDetector()
        result = detector.detect_offline(args.image_path, args.confidence)

        if result and result["confidence"] >= args.confidence:
            class_name = result["class_name"]
            coords = result["coordinates"]
            coord_str = ",".join(map(str, coords))
            # Chỉ in duy nhất dòng này ra stdout
            print(f"{class_name} ({coord_str})")
        else:
            # Hoặc dòng này
            print("No detect")

    except Exception as e:
        print(f"FATAL ERROR in main: {e}", file=sys.stderr)
        print("No detect")
        sys.exit(0)


if __name__ == "__main__":
    main()
