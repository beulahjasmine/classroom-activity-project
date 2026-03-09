# Classroom Activity Monitoring — Setup Guide

## Step 1: Install Dependencies

Open PyCharm Terminal and run:

```
pip install ultralytics opencv-python opencv-contrib-python numpy pandas Flask Pillow matplotlib
```

That's it! No dlib, no face_recognition needed.

---

## Step 2: Register Student Faces (First Time Only)

Run this once to teach the system each student's face:

```
python register_students.py
```

- Type a student's name and press Enter
- The webcam opens — look at the camera for a few seconds
- Repeat for each student
- Type "done" when finished

---

## Step 3: Run the Project

### Option A — Webcam window:
```
python main.py
```

### Option B — Web dashboard (open browser at http://127.0.0.1:5000):
```
python dashboard/app.py
```

---

## Controls (while running)
| Key | Action |
|-----|--------|
| Q   | Quit |
| S   | Save snapshot |
| R   | Print session report |

---

## Project Structure
```
classroom_monitor/
├── main.py                  ← Run for live detection
├── register_students.py     ← Run ONCE to register students
├── detector.py              ← YOLOv8 detection
├── attendance.py            ← OpenCV face recognition
├── analytics.py             ← Session logging & stats
├── dashboard/
│   ├── app.py               ← Flask web dashboard
│   └── templates/index.html ← Dashboard UI
├── utils/helpers.py         ← Config & utilities
├── data/
│   ├── known_faces/         ← Auto-populated by register_students.py
│   ├── attendance/          ← Auto-generated CSV attendance files
│   └── logs/                ← Session log files
└── models/                  ← Trained face model saved here
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not found | Change `camera_index` to 1 in `utils/helpers.py` |
| `cv2.face` not found | Run: `pip install opencv-contrib-python` |
| Low FPS | Change `skip_frames` to 3 or 4 in `utils/helpers.py` |
| Face not recognized | Re-run `register_students.py` in better lighting |
