# attendance.py
# Attendance Module using OpenCV Haar Cascade (NO dlib, NO face_recognition needed)
# How it works:
#   1. First run: captures and saves a face photo for each student you register
#   2. After registration: detects and matches faces using OpenCV LBPH recognizer
#   3. Saves attendance to CSV automatically

import cv2
import numpy as np
import os
import csv
import pickle
from datetime import datetime, date
from utils.helpers import CONFIG


class AttendanceSystem:
    """
    Face-based attendance using only OpenCV (no dlib, no face_recognition).
    Uses Haar Cascade for detection + LBPH for recognition.
    """

    def __init__(self):
        self.today_str   = date.today().strftime("%Y-%m-%d")
        self.csv_path    = os.path.join(CONFIG["attendance_dir"], f"attendance_{self.today_str}.csv")
        self.model_path  = os.path.join("models", "face_model.yml")
        self.labels_path = os.path.join("models", "face_labels.pkl")

        os.makedirs(CONFIG["attendance_dir"], exist_ok=True)
        os.makedirs(CONFIG["known_faces_dir"], exist_ok=True)
        os.makedirs("models", exist_ok=True)

        # Haar cascade for face detection (built into OpenCV — no download needed)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # LBPH face recognizer (built into OpenCV)
        self.recognizer   = cv2.face.LBPHFaceRecognizer_create()
        self.label_to_name = {}   # int label → student name
        self.name_to_label = {}   # student name → int label
        self.model_trained = False

        self.attendance_today = {}
        self._load_existing_attendance()
        self._load_model()

    # ── Model loading ────────────────────────────────────────────────────

    def _load_model(self):
        """Load a previously trained recognizer model if it exists."""
        if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
            self.recognizer.read(self.model_path)
            with open(self.labels_path, "rb") as f:
                data = pickle.load(f)
                self.label_to_name = data["label_to_name"]
                self.name_to_label = data["name_to_label"]
            self.model_trained = True
            print(f"[INFO] Face model loaded. Registered students: {list(self.label_to_name.values())}")
        else:
            print("[INFO] No face model found. Use register_student() to add students.")

    def _save_model(self):
        self.recognizer.save(self.model_path)
        with open(self.labels_path, "wb") as f:
            pickle.dump({
                "label_to_name": self.label_to_name,
                "name_to_label": self.name_to_label,
            }, f)
        print(f"[INFO] Model saved with {len(self.label_to_name)} student(s).")

    # ── Student registration ─────────────────────────────────────────────

    def register_student(self, name: str, num_samples: int = 30):
        """
        Capture face samples from webcam and train the recognizer.
        Call this once per student before running the main system.
        """
        print(f"\n[REGISTER] Starting registration for: {name}")
        print(f"[REGISTER] Will capture {num_samples} face samples. Look at the camera.")

        cap = cv2.VideoCapture(CONFIG["camera_index"])
        samples = []
        count   = 0

        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces  = self.face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (200, 200))
                samples.append(face_roi)
                count += 1

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 100), 2)
                cv2.putText(frame, f"Capturing {count}/{num_samples}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,100), 2)

            cv2.imshow(f"Registering: {name}  (Press Q to cancel)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if len(samples) < 5:
            print(f"[ERROR] Not enough samples captured ({len(samples)}). Try again.")
            return False

        # Assign a numeric label for this student
        if name not in self.name_to_label:
            label = len(self.name_to_label)
            self.name_to_label[name]  = label
            self.label_to_name[label] = name

        label = self.name_to_label[name]

        # Retrain on ALL existing face images + new samples
        all_faces, all_labels = self._load_all_training_data()

        # Save new samples to disk
        student_dir = os.path.join(CONFIG["known_faces_dir"], name.replace(" ", "_"))
        os.makedirs(student_dir, exist_ok=True)
        for i, sample in enumerate(samples):
            cv2.imwrite(os.path.join(student_dir, f"{i}.jpg"), sample)

        for s in samples:
            all_faces.append(s)
            all_labels.append(label)

        if all_faces:
            self.recognizer.train(all_faces, np.array(all_labels))
            self.model_trained = True
            self._save_model()
            print(f"[REGISTER] ✓ {name} registered successfully with {len(samples)} samples.")
            return True

        return False

    def _load_all_training_data(self):
        """Load all previously saved face samples for retraining."""
        faces, labels = [], []
        base = CONFIG["known_faces_dir"]
        for student_name, label in self.name_to_label.items():
            student_dir = os.path.join(base, student_name.replace(" ", "_"))
            if not os.path.exists(student_dir):
                continue
            for img_file in os.listdir(student_dir):
                if img_file.endswith(".jpg"):
                    img = cv2.imread(os.path.join(student_dir, img_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        faces.append(cv2.resize(img, (200, 200)))
                        labels.append(label)
        return faces, labels

    # ── Process a live frame ─────────────────────────────────────────────

    def process_frame(self, frame):
        """
        Detect faces in frame. If model is trained, recognize and mark attendance.
        Returns annotated frame and list of recognized names.
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        recognized = []

        for (x, y, w, h) in faces:
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            name     = "Unknown"
            color    = (100, 100, 100)

            if self.model_trained and self.label_to_name:
                label, confidence = self.recognizer.predict(face_roi)
                # Lower confidence = better match (LBPH distance metric)
                if confidence < 80:
                    name  = self.label_to_name.get(label, "Unknown")
                    color = (0, 255, 100)
                    self._mark_attendance(name)
                    recognized.append(name)
                elif confidence < 110:
                    name  = f"{self.label_to_name.get(label, '?')}?"
                    color = (0, 200, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y+h), (x+w, y+h+26), color, -1)
            cv2.putText(frame, name, (x+4, y+h+18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        return frame, recognized

    # ── Attendance helpers ───────────────────────────────────────────────

    def _mark_attendance(self, name: str):
        if name not in self.attendance_today:
            t = datetime.now().strftime("%H:%M:%S")
            self.attendance_today[name] = {"time": t, "status": "Present"}
            print(f"[ATTENDANCE] ✓ {name} — Present at {t}")
            self._save_attendance()

    def _save_attendance(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["Name", "Date", "Time", "Status"])
            writer.writeheader()
            for name, info in self.attendance_today.items():
                writer.writerow({"Name": name, "Date": self.today_str,
                                  "Time": info["time"], "Status": info["status"]})

    def _load_existing_attendance(self):
        if os.path.exists(self.csv_path):
            with open(self.csv_path, "r") as f:
                for row in csv.DictReader(f):
                    self.attendance_today[row["Name"]] = {
                        "time": row["Time"], "status": row["Status"]
                    }

    def get_summary(self) -> dict:
        total   = len(self.label_to_name)
        present = len(self.attendance_today)
        return {
            "total": total, "present": present, "absent": total - present,
            "attendance_pct": int(present / total * 100) if total > 0 else 0,
            "records": self.attendance_today,
            "csv_path": self.csv_path,
            "face_recognition_active": self.model_trained,
        }

    def get_absent_students(self) -> list:
        return [n for n in self.label_to_name.values() if n not in self.attendance_today]
