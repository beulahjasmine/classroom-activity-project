# detector.py
# YOLOv8 Object Detection Module
# Detects students (persons), phones, laptops, and other classroom objects

from ultralytics import YOLO
import cv2
import numpy as np
from utils.helpers import CONFIG, CLASSROOM_CLASSES, draw_box, draw_overlay, calculate_engagement


class ClassroomDetector:
    """
    Handles all YOLOv8 object detection for classroom monitoring.
    """

    def __init__(self):
        print("[INFO] Loading YOLOv8 model... (first run will download ~6MB)")
        self.model = YOLO(CONFIG["yolo_model"])  # Downloads automatically on first run
        self.confidence = CONFIG["detection_confidence"]
        print(f"[INFO] YOLOv8 model loaded: {CONFIG['yolo_model']}")

        # Track detection history for smoothing
        self.history = {
            "students": [],
            "phones": [],
            "laptops": [],
        }
        self.history_length = 10  # Smooth over last 10 frames

    def detect(self, frame):
        """
        Run YOLOv8 detection on a single frame.

        Returns:
            annotated_frame: Frame with bounding boxes drawn
            stats: Dictionary of detection counts and metrics
        """
        # Run YOLO inference
        results = self.model(frame, conf=self.confidence, verbose=False)

        # Counters
        student_count = 0
        phone_count = 0
        laptop_count = 0
        detections = []

        # Parse results
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Only process classroom-relevant classes
                if class_id not in CLASSROOM_CLASSES:
                    continue

                label = CLASSROOM_CLASSES[class_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Count by category
                if label == "person":
                    student_count += 1
                elif label == "cell phone":
                    phone_count += 1
                elif label == "laptop":
                    laptop_count += 1

                detections.append({
                    "label": label,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2)
                })

                # Draw bounding box on frame
                draw_box(frame, x1, y1, x2, y2, label, confidence)

        # Smooth counts using rolling average
        student_count = self._smooth("students", student_count)
        phone_count = self._smooth("phones", phone_count)
        laptop_count = self._smooth("laptops", laptop_count)

        # Calculate engagement score
        engagement = calculate_engagement(student_count, phone_count)

        stats = {
            "students": student_count,
            "phones": phone_count,
            "laptops": laptop_count,
            "engagement": engagement,
            "detections": detections,
        }

        # Draw HUD overlay
        frame = draw_overlay(frame, stats)

        return frame, stats

    def _smooth(self, key: str, value: int) -> int:
        """Smooth noisy detection counts using a rolling average."""
        self.history[key].append(value)
        if len(self.history[key]) > self.history_length:
            self.history[key].pop(0)
        return int(round(sum(self.history[key]) / len(self.history[key])))

    def detect_from_image(self, image_path: str):
        """Run detection on a static image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Could not load image: {image_path}")
            return None, {}
        return self.detect(frame)
