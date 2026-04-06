import cv2
import time
import threading
import numpy as np
import face_recognition
from pathlib import Path
from attendance_db import init_db, get_student_by_name, add_student, mark_attendance

EMBEDDING_FILE = Path(__file__).parent / "embeddings" / "known_faces.npz"
THRESHOLD = 0.40


def load_known_faces():
    if not EMBEDDING_FILE.exists():
        return [], []
    data = np.load(str(EMBEDDING_FILE), allow_pickle=True)
    return data["encodings"], data["names"]


def _encode_frame(frame, quality=80):
    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ret:
        return buffer.tobytes()
    return None


class Camera:
    """Singleton camera that runs in a background thread with subscriber counting."""
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.frame = None
        self.running = False
        self._thread = None
        self.subscribers = 0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        for _ in range(30):
            if self.frame is not None:
                break
            time.sleep(0.1)

    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with Camera._lock:
                    self.frame = frame
            else:
                time.sleep(0.05)

    def get_frame(self):
        with Camera._lock:
            return self.frame.copy() if self.frame is not None else None

    def add_subscriber(self):
        with Camera._lock:
            self.subscribers += 1

    def remove_subscriber(self):
        with Camera._lock:
            self.subscribers -= 1
            if self.subscribers <= 0:
                self.running = False
                if self.cap:
                    self.cap.release()
                Camera._instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None or not getattr(cls._instance, 'running', False):
            cls._instance = Camera()
            cls._instance.start()
        return cls._instance


def recognize_generator():
    init_db()
    known_encodings, known_names = load_known_faces()

    cam = Camera.get_instance()
    cam.add_subscriber()

    try:
        # Check camera actually works
        test = cam.get_frame()
        if test is None:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, "Cannot open camera.", (160, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            buf = _encode_frame(img)
            if buf:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf + b'\r\n')
            return

        start_time = time.time()

        from liveness import BlinkLiveness
        liveness = BlinkLiveness(min_blinks=1)

        last_boxes = []       # (top, right, bottom, left)
        last_labels = []      # strings
        last_colors = []      # BGR tuples

        from concurrent.futures import ThreadPoolExecutor
        import copy

        # Shared processing target function
        def process_frame_logic(work_frame, live_passed):
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                gray = cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
                
                full_locs = []
                for (x, y, w, h) in faces:
                    full_locs.append((int(y), int(x + w), int(y + h), int(x)))

                rgb_full = cv2.cvtColor(work_frame, cv2.COLOR_BGR2RGB)
                encs = face_recognition.face_encodings(rgb_full, full_locs)
            except Exception:
                return [], [], []

            out_boxes = full_locs
            out_labels = []
            out_colors = []

            # We use global liveness state or pass live_passed explicitly

            for enc in encs:
                dists = face_recognition.face_distance(known_encodings, enc)
                if len(dists) == 0:
                    out_labels.append("No trained faces")
                    out_colors.append((0, 165, 255))
                    continue
                idx = int(np.argmin(dists))
                dist = float(dists[idx])
                
                if dist < THRESHOLD:
                    name = str(known_names[idx])
                    if live_passed:
                        # Only mark if they blinked
                        student = get_student_by_name(name)
                        if student is None:
                            add_student(name)
                            student = get_student_by_name(name)
                        accepted = mark_attendance(student["id"])
                        label = f"{name}  {'✓ MARKED' if accepted else '● Present'}"
                        out_labels.append(label)
                        out_colors.append((0, 200, 80) if accepted else (0, 140, 255))
                    else:
                        label = f"{name} (Blink to verify!)"
                        out_labels.append(label)
                        out_colors.append((0, 140, 255))
                else:
                    out_labels.append("Unknown")
                    out_colors.append((0, 0, 220))
                    
            return out_boxes, out_labels, out_colors

        executor = ThreadPoolExecutor(max_workers=1)
        future = None

        while True:
            frame = cam.get_frame()
            if frame is None:
                continue

            # Run Liveness Detection synchronously on EVERY frame at 30 fps
            live_passed, frame = liveness.process_frame(frame)

            # Non-blocking executor launch for buttery smooth video feed
            if len(known_encodings) > 0:
                if future is None:
                    future = executor.submit(process_frame_logic, frame.copy(), live_passed)
                elif future.done():
                    try:
                        last_boxes, last_labels, last_colors = future.result()
                    except Exception:
                        pass
                    future = executor.submit(process_frame_logic, frame.copy(), live_passed)

            # Draw boxes
            for i, (top, right, bottom, left) in enumerate(last_boxes):
                color = last_colors[i] if i < len(last_colors) else (200, 200, 0)
                label = last_labels[i] if i < len(last_labels) else "..."
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.rectangle(frame, (left, top - th - 12), (left + tw + 8, top), color, -1)
                cv2.putText(frame, label, (left + 4, top - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

            if not last_boxes:
                if len(known_encodings) == 0:
                    cv2.putText(frame, "No students registered. Register first.",
                                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)
                else:
                    cv2.putText(frame, "Looking for face...",
                                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 2)

            # Removed progress bar since it is continuous monitoring now

            buf = _encode_frame(frame)
            if buf:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf + b'\r\n')

            # Bumped streaming cap to ~60 FPS so there's absolutely zero input lag
            time.sleep(0.015)
    finally:
        cam.remove_subscriber()


def recognize_loop():
    """For running from command line."""
    from liveness import BlinkLiveness
    init_db()
    known_encodings, known_names = load_known_faces()
    liveness = BlinkLiveness(min_blinks=1)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = frame[:, :, ::-1]
        face_locations = face_recognition.face_locations(rgb, model="hog")
        face_encodings = face_recognition.face_encodings(rgb, face_locations)
        live_passed, frame = liveness.process_frame(frame)
        if face_encodings and live_passed:
            for enc, loc in zip(face_encodings, face_locations):
                dists = face_recognition.face_distance(known_encodings, enc)
                idx = np.argmin(dists)
                if dists[idx] < THRESHOLD:
                    name = known_names[idx]
                    student = get_student_by_name(name)
                    if not student:
                        add_student(name)
                        student = get_student_by_name(name)
                    accepted = mark_attendance(student["id"])
                    label = f"{name} ({'marked' if accepted else 'present'})"
                else:
                    label = "Unknown"
                top, right, bottom, left = loc
                cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)
                cv2.putText(frame, label, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize_loop()
