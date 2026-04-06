import cv2
import numpy as np
import face_recognition
from pathlib import Path
from attendance_db import init_db, get_student_by_name, add_student, mark_attendance
from liveness import BlinkLiveness

EMBEDDING_FILE = Path(__file__).parent / "embeddings" / "known_faces.npz"
THRESHOLD = 0.40

def load_known_faces():
    if not EMBEDDING_FILE.exists():
        print("No embeddings found!")
        return [], []
    data = np.load(str(EMBEDDING_FILE), allow_pickle=True)
    return data["encodings"], data["names"]

def test_live_camera():
    init_db()
    liveness = BlinkLiveness(min_blinks=1)
    
    known_encodings, known_names = load_known_faces()
    if not len(known_encodings):
        print("No trained faces in the database. Cannot recognize.")
        return

    print(f"Loaded {len(known_encodings)} face encodings.")
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    print("Press 'q' to quit.")
    
    from concurrent.futures import ThreadPoolExecutor
    executor = ThreadPoolExecutor(max_workers=1)
    future = None
    
    # Store global states for drawing safely
    last_boxes = []
    last_names = []
    last_colors = []
    last_dists = []

    def heavy_logic(frame_copy, boxes, live):
        # Dlib pybind11 requires a memory-contiguous array
        rgb_c = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
        try:
            encodings = face_recognition.face_encodings(rgb_c, boxes)
        except Exception:
            encodings = []
            
        out_n = []
        out_c = []
        out_d = []
        
        for enc in encodings:
            dists = face_recognition.face_distance(known_encodings, enc)
            if len(dists) == 0:
                continue
            idx = int(np.argmin(dists))
            dist = float(dists[idx])
            out_d.append(dist)
            
            if dist < THRESHOLD:
                name = str(known_names[idx])
                if live:
                    student = get_student_by_name(name)
                    if student is None:
                        add_student(name)
                        student = get_student_by_name(name)
                    accepted = mark_attendance(student["id"])
                    
                    if accepted:
                        out_c.append((0, 255, 0))
                        out_n.append(f"MARKED: {name}")
                    else:
                        out_c.append((255, 200, 0))
                        out_n.append(f"PRESENT: {name}")
                else:
                    out_c.append((0, 165, 255))
                    out_n.append(f"BLINK TO VERIFY: {name}")
            else:
                out_n.append("Unknown")
                out_c.append((0, 0, 255))
        
        return boxes, out_n, out_c, out_d
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Liveness Detection
        live_passed, frame = liveness.process_frame(frame)
        
        # 1. Detect faces with Haar Cascade (fast & matches our training data bounds)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        
        full_locs = []
        for (x, y, w, h) in faces:
            # face_recognition takes (top, right, bottom, left)
            full_locs.append((int(y), int(x + w), int(y + h), int(x)))
            
        
        if full_locs:
            if future is None:
                future = executor.submit(heavy_logic, frame.copy(), full_locs, live_passed)
            elif future.done():
                try:
                    last_boxes, last_names, last_colors, last_dists = future.result()
                except Exception:
                    pass
                future = executor.submit(heavy_logic, frame.copy(), full_locs, live_passed)
                
            for i, (top, right, bottom, left) in enumerate(last_boxes):
                if i < len(last_names):
                    color = last_colors[i]
                    label = f"{last_names[i]} ({last_dists[i]:.2f})"
                else:
                    color = (200, 200, 200)
                    label = "Calculating..."
                    
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
        else:
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            last_boxes, last_names, last_colors, last_dists = [], [], [], []
            
        cv2.imshow("Test Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_live_camera()
