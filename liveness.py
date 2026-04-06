import cv2
import mediapipe as mp

FACE_MESH = mp.solutions.face_mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def euclidean(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def eye_aspect_ratio(landmarks, eye_indices):
    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]
    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)


class BlinkLiveness:
    def __init__(self, min_blinks: int = 1):
        self.min_blinks = min_blinks
        self.blink_count = 0
        self.closed = False
        self.face_mesh = FACE_MESH.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return False, frame

        mesh = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        landmarks = [(int(p.x * w), int(p.y * h)) for p in mesh.landmark]

        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
        ear = (left_ear + right_ear) / 2.0

        if ear < 0.20 and not self.closed:
            self.closed = True
        elif ear >= 0.23 and self.closed:
            self.closed = False
            self.blink_count += 1

        status = f"Blinks: {self.blink_count} | EAR: {ear:.2f}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return self.blink_count >= self.min_blinks, frame

    def reset(self):
        self.blink_count = 0
        self.closed = False
