# main.py
# ─────────────────────────────────────────────────────────────
# Classroom Activity Monitoring — Main Entry Point
# Press Q to quit | S to save snapshot | R to print report
# ─────────────────────────────────────────────────────────────

import cv2
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector import ClassroomDetector
from analytics import ClassroomAnalytics
from utils.helpers import CONFIG, ensure_dirs, save_snapshot

# Attendance is optional — no crash if face_recognition not installed
try:
    from attendance import AttendanceSystem
    attendance_available = True
except Exception:
    attendance_available = False

ANALYTICS_LOG_INTERVAL = 30   # Log stats every N frames
FACE_SCAN_INTERVAL     = 5    # Run face recognition every N frames


def main():
    print("=" * 55)
    print("   CLASSROOM ACTIVITY MONITORING SYSTEM")
    print("   Q = Quit  |  S = Snapshot  |  R = Report")
    print("=" * 55)

    ensure_dirs()
    detector  = ClassroomDetector()
    analytics = ClassroomAnalytics()

    attendance = None
    if attendance_available:
        try:
            attendance = AttendanceSystem()
        except Exception as e:
            print(f"[WARNING] Attendance disabled: {e}")

    # Open webcam
    cap = cv2.VideoCapture(CONFIG["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CONFIG['camera_index']}")
        print("[TIP]   Change 'camera_index' in utils/helpers.py (try 0 or 1)")
        return

    print(f"[INFO] Camera opened OK. Starting detection...")
    print(f"[INFO] Face recognition: {'ACTIVE' if attendance else 'DISABLED (face_recognition not installed)'}")

    frame_idx    = 0
    last_stats   = {"students": 0, "phones": 0, "engagement": 0}
    last_att     = {"attendance_pct": 0, "present": 0, "total": 0}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame. Check camera connection.")
            break

        frame_idx += 1

        # Skip frames for speed
        if frame_idx % CONFIG["skip_frames"] != 0:
            cv2.imshow("Classroom Monitor  [Q=Quit  S=Snapshot  R=Report]", frame)
        else:
            # ── YOLO Detection ─────────────────────────────
            frame, last_stats = detector.detect(frame)

            # ── Face Recognition ───────────────────────────
            if attendance and frame_idx % FACE_SCAN_INTERVAL == 0:
                try:
                    frame, _ = attendance.process_frame(frame)
                    last_att = attendance.get_summary()
                except Exception:
                    pass

            # ── Log Analytics ──────────────────────────────
            if frame_idx % ANALYTICS_LOG_INTERVAL == 0:
                analytics.record(last_stats, last_att)

            cv2.imshow("Classroom Monitor  [Q=Quit  S=Snapshot  R=Report]", frame)

        # ── Key controls ────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n[INFO] Quitting...")
            break
        elif key == ord('s'):
            save_snapshot(frame)
        elif key == ord('r'):
            print_report(analytics, attendance)

    cap.release()
    cv2.destroyAllWindows()
    print_report(analytics, attendance)
    print("[INFO] Session ended. Goodbye!")


def print_report(analytics, attendance):
    print("\n" + "=" * 45)
    print("  SESSION REPORT")
    print("=" * 45)
    s = analytics.get_session_summary()
    if s:
        print(f"  Date          : {s.get('session_date')}")
        print(f"  Start Time    : {s.get('session_start')}")
        print(f"  Duration      : {s.get('duration_minutes')} min")
        print(f"  Avg Students  : {s.get('avg_students')}")
        print(f"  Avg Engagement: {s.get('avg_engagement')}%")
        print(f"  Phone Alerts  : {s.get('total_phone_detections')}")
        print(f"  Distraction   : {s.get('distraction_index')}")
        print(f"  Log saved     : {s.get('log_path')}")
    if attendance:
        a = attendance.get_summary()
        print(f"\n  Attendance    : {a['present']}/{a['total']} ({a['attendance_pct']}%)")
        print(f"  CSV saved     : {a['csv_path']}")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    main()
