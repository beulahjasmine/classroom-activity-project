# utils/helpers.py
# Utility functions for Classroom Activity Monitoring

import cv2
import numpy as np
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION — Edit these settings as needed
# ─────────────────────────────────────────────
CONFIG = {
    "camera_index": 0,           # 0 = default webcam, 1 = external camera
    "frame_width": 1280,         # Camera frame width
    "frame_height": 720,         # Camera frame height
    "detection_confidence": 0.5, # Minimum confidence for YOLO detections
    "skip_frames": 2,            # Process every Nth frame (higher = faster)
    "yolo_model": "yolov8n.pt",  # yolov8n=fast, yolov8s=balanced, yolov8m=accurate
    "known_faces_dir": "data/known_faces",
    "attendance_dir": "data/attendance",
    "logs_dir": "data/logs",
    "snapshot_dir": "data/snapshots",
}

# COCO class names relevant to classroom
CLASSROOM_CLASSES = {
    0:  "person",
    63: "laptop",
    67: "cell phone",
    73: "book",
    56: "chair",
    60: "dining table",  # treated as desk
    62: "tv",
}

# Color palette for bounding boxes (BGR format for OpenCV)
COLORS = {
    "person":     (0, 255, 100),    # Green
    "cell phone": (0, 60, 255),     # Red (distraction)
    "laptop":     (255, 180, 0),    # Blue
    "book":       (0, 200, 255),    # Yellow
    "chair":      (180, 180, 180),  # Gray
    "default":    (200, 200, 0),    # Cyan
}


def get_color(label: str) -> tuple:
    """Return BGR color for a given class label."""
    return COLORS.get(label.lower(), COLORS["default"])


def draw_box(frame, x1, y1, x2, y2, label: str, confidence: float):
    """Draw a bounding box with label on a frame."""
    color = get_color(label)
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # Build label text
    text = f"{label} {confidence:.0%}"
    # Background for text
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - h - 8), (x1 + w + 4, y1), color, -1)
    # Text
    cv2.putText(frame, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_overlay(frame, stats: dict):
    """Draw a HUD overlay with live stats on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Title
    cv2.putText(frame, "CLASSROOM MONITOR", (10, 25),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 220, 255), 1, cv2.LINE_AA)

    # Stats row
    timestamp = datetime.now().strftime("%H:%M:%S")
    stats_text = (
        f"Students: {stats.get('students', 0)}  |  "
        f"Phones: {stats.get('phones', 0)}  |  "
        f"Engagement: {stats.get('engagement', 0)}%  |  "
        f"{timestamp}"
    )
    cv2.putText(frame, stats_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Warning if phones detected
    if stats.get("phones", 0) > 0:
        cv2.putText(frame, f"⚠ DISTRACTION DETECTED ({stats['phones']} phone(s))",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 60, 255), 2)

    return frame


def resize_frame(frame, width: int = None, height: int = None):
    """Resize frame maintaining aspect ratio."""
    h, w = frame.shape[:2]
    if width is None and height is None:
        return frame
    if width is None:
        scale = height / h
    elif height is None:
        scale = width / w
    else:
        scale = min(width / w, height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h))


def ensure_dirs():
    """Create all required directories if they don't exist."""
    for key in ["known_faces_dir", "attendance_dir", "logs_dir", "snapshot_dir"]:
        path = CONFIG[key]
        os.makedirs(path, exist_ok=True)


def save_snapshot(frame, label: str = "snapshot"):
    """Save a snapshot image with timestamp."""
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CONFIG["snapshot_dir"], f"{label}_{ts}.jpg")
    cv2.imwrite(path, frame)
    print(f"[INFO] Snapshot saved: {path}")
    return path


def calculate_engagement(student_count: int, phone_count: int,
                          raised_hands: int = 0) -> int:
    """
    Simple engagement score (0-100%).
    Formula: starts at 100, deducts for phones, boosts for raised hands.
    """
    if student_count == 0:
        return 0
    score = 100
    # Deduct 20 points per phone relative to student count
    distraction_ratio = phone_count / max(student_count, 1)
    score -= int(distraction_ratio * 60)
    # Add bonus for raised hands
    participation_ratio = raised_hands / max(student_count, 1)
    score += int(participation_ratio * 20)
    return max(0, min(100, score))
