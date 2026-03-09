# register_students.py
# ─────────────────────────────────────────────────────────────
# Run this ONCE before main.py to register your students' faces.
# The webcam will open — look at the camera for a few seconds.
# Run this separately for each student.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from attendance import AttendanceSystem

def main():
    print("=" * 50)
    print("  STUDENT FACE REGISTRATION")
    print("=" * 50)
    print("This will open your webcam and capture face samples.")
    print("Run this once per student, then run main.py\n")

    system = AttendanceSystem()

    while True:
        name = input("Enter student name (or 'done' to finish): ").strip()
        if name.lower() == "done" or name == "":
            break

        success = system.register_student(name, num_samples=30)
        if success:
            print(f"✓ {name} registered!\n")
        else:
            print(f"✗ Registration failed for {name}. Try again.\n")

    print("\nRegistered students:", list(system.label_to_name.values()))
    print("Now run main.py to start monitoring!")

if __name__ == "__main__":
    main()
