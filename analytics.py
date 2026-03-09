# analytics.py
# Analytics & Reporting Module
# Logs detection data and generates classroom reports

import csv
import os
import json
from datetime import datetime, date
from collections import defaultdict
from utils.helpers import CONFIG


class ClassroomAnalytics:
    """
    Records and analyzes classroom activity data over time.
    Generates reports on attendance, engagement, and distractions.
    """

    def __init__(self):
        self.session_start = datetime.now()
        self.today_str = date.today().strftime("%Y-%m-%d")
        self.log_path = os.path.join(
            CONFIG["logs_dir"], f"session_{self.today_str}.csv"
        )
        os.makedirs(CONFIG["logs_dir"], exist_ok=True)
        self._init_log()

        # In-memory session data
        self.frame_count = 0
        self.data_points = []  # List of per-frame stats dicts

    # ── Log Initialization ─────────────────────────────────────────────────

    def _init_log(self):
        """Create CSV log file with headers if it doesn't exist."""
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Frame",
                    "Students", "Phones", "Laptops",
                    "Engagement", "Attendance_Pct"
                ])

    # ── Record a frame ─────────────────────────────────────────────────────

    def record(self, detection_stats: dict, attendance_stats: dict):
        """
        Log one frame's detection + attendance data.
        Call this every N frames from main.py.
        """
        self.frame_count += 1
        ts = datetime.now().strftime("%H:%M:%S")

        row = {
            "Timestamp": ts,
            "Frame": self.frame_count,
            "Students": detection_stats.get("students", 0),
            "Phones": detection_stats.get("phones", 0),
            "Laptops": detection_stats.get("laptops", 0),
            "Engagement": detection_stats.get("engagement", 0),
            "Attendance_Pct": attendance_stats.get("attendance_pct", 0),
        }

        self.data_points.append(row)

        # Write to CSV
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)

    # ── Generate Summary ───────────────────────────────────────────────────

    def get_session_summary(self) -> dict:
        """
        Compute session-wide summary statistics.
        Returns a dictionary of averaged and total metrics.
        """
        if not self.data_points:
            return {}

        students_vals = [d["Students"] for d in self.data_points]
        phones_vals = [d["Phones"] for d in self.data_points]
        engagement_vals = [d["Engagement"] for d in self.data_points]

        duration = datetime.now() - self.session_start
        minutes = int(duration.total_seconds() / 60)

        summary = {
            "session_date": self.today_str,
            "session_start": self.session_start.strftime("%H:%M:%S"),
            "duration_minutes": minutes,
            "total_frames_analyzed": self.frame_count,
            "avg_students": round(sum(students_vals) / len(students_vals), 1),
            "max_students": max(students_vals),
            "avg_engagement": round(sum(engagement_vals) / len(engagement_vals), 1),
            "min_engagement": min(engagement_vals),
            "total_phone_detections": sum(phones_vals),
            "avg_phones": round(sum(phones_vals) / len(phones_vals), 2),
            "distraction_index": self._distraction_index(phones_vals, students_vals),
            "log_path": self.log_path,
        }
        return summary

    def _distraction_index(self, phones: list, students: list) -> str:
        """
        Classify distraction level as Low / Medium / High.
        """
        avg_phones = sum(phones) / max(len(phones), 1)
        avg_students = sum(students) / max(len(students), 1)
        if avg_students == 0:
            return "N/A"
        ratio = avg_phones / avg_students
        if ratio < 0.1:
            return "Low"
        elif ratio < 0.3:
            return "Medium"
        else:
            return "High"

    def get_chart_data(self) -> dict:
        """
        Return time-series data formatted for Chart.js or Matplotlib.
        Groups data into 1-minute buckets.
        """
        buckets = defaultdict(lambda: {"engagement": [], "students": [], "phones": []})

        for d in self.data_points:
            # Use first 5 chars of timestamp as minute bucket (HH:MM)
            minute = d["Timestamp"][:5]
            buckets[minute]["engagement"].append(d["Engagement"])
            buckets[minute]["students"].append(d["Students"])
            buckets[minute]["phones"].append(d["Phones"])

        labels = sorted(buckets.keys())
        chart = {
            "labels": labels,
            "engagement": [
                round(sum(buckets[m]["engagement"]) / len(buckets[m]["engagement"]), 1)
                for m in labels
            ],
            "students": [
                round(sum(buckets[m]["students"]) / len(buckets[m]["students"]), 1)
                for m in labels
            ],
            "phones": [
                round(sum(buckets[m]["phones"]) / len(buckets[m]["phones"]), 1)
                for m in labels
            ],
        }
        return chart

    def export_json(self) -> str:
        """Export session summary as JSON string."""
        summary = self.get_session_summary()
        return json.dumps(summary, indent=2)
