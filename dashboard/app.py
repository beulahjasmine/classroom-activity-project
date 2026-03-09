# dashboard/app.py
# Flask Web Dashboard for Classroom Monitoring
# Run this file, then open: http://127.0.0.1:5000

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, render_template, jsonify, Response
import cv2
import threading
import time
from detector import ClassroomDetector
from analytics import ClassroomAnalytics
from utils.helpers import CONFIG, ensure_dirs

# Attendance is optional — works without face_recognition installed
try:
    from attendance import AttendanceSystem
    attendance_available = True
except Exception as e:
    print(f"[WARNING] Attendance module could not load: {e}")
    attendance_available = False

app = Flask(__name__)

# ── Global shared state ──────────────────────────────────────
detector   = None
attendance = None
analytics  = None
camera     = None
latest_stats = {
    "students": 0, "phones": 0, "laptops": 0,
    "engagement": 0, "attendance_pct": 0,
    "present": 0, "total": 0,
    "present_names": [], "absent_students": [],
}
frame_lock   = threading.Lock()
output_frame = None


# ── Initialize system ────────────────────────────────────────
def init_system():
    global detector, attendance, analytics, camera

    ensure_dirs()
    detector  = ClassroomDetector()
    analytics = ClassroomAnalytics()

    if attendance_available:
        try:
            attendance = AttendanceSystem()
        except Exception as e:
            print(f"[WARNING] Could not start AttendanceSystem: {e}")

    camera = cv2.VideoCapture(CONFIG["camera_index"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])

    if not camera.isOpened():
        print(f"[ERROR] Cannot open camera index {CONFIG['camera_index']}")
        print("[TIP]   Change 'camera_index' in utils/helpers.py (try 0 or 1)")


# ── Background thread: process frames ────────────────────────
def process_frames():
    global output_frame, latest_stats
    frame_idx = 0

    while True:
        if camera is None or not camera.isOpened():
            time.sleep(0.1)
            continue

        ret, frame = camera.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_idx += 1

        # YOLO detection every frame
        frame, stats = detector.detect(frame)
        latest_stats.update(stats)

        # Face recognition every 5 frames
        if attendance and frame_idx % 5 == 0:
            try:
                frame, _ = attendance.process_frame(frame)
                att = attendance.get_summary()
                latest_stats["attendance_pct"]  = att["attendance_pct"]
                latest_stats["present"]         = att["present"]
                latest_stats["total"]           = att["total"]
                latest_stats["present_names"]   = list(att["records"].keys())
                latest_stats["absent_students"] = attendance.get_absent_students()
            except Exception as e:
                pass  # Silently skip on error

        # Log analytics every 60 frames
        if frame_idx % 60 == 0:
            analytics.record(latest_stats, latest_stats)

        # Encode frame as JPEG for streaming
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with frame_lock:
            output_frame = buffer.tobytes()

        time.sleep(0.03)


# ── MJPEG stream generator ────────────────────────────────────
def generate_stream():
    while True:
        with frame_lock:
            if output_frame is None:
                time.sleep(0.05)
                continue
            frame_bytes = output_frame
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.03)


# ── Flask Routes ──────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/stats")
def api_stats():
    data = {k: v for k, v in latest_stats.items() if k != "detections"}
    if analytics:
        data["chart"] = analytics.get_chart_data()
    return jsonify(data)

@app.route("/api/report")
def api_report():
    if analytics:
        return jsonify(analytics.get_session_summary())
    return jsonify({"error": "No data yet"})


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  CLASSROOM DASHBOARD")
    print("  Open browser → http://127.0.0.1:5000")
    print("=" * 50)
    init_system()
    thread = threading.Thread(target=process_frames, daemon=True)
    thread.start()
    app.run(host="0.0.0.0", port=5000, debug=False)
