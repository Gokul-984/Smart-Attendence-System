import argparse
import cv2
from pathlib import Path
from attendance_db import init_db, add_student


def capture_images(name: str, count: int, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    saved = 0

    print(f"Starting capture for '{name}' and saving {count} images...")
    while saved < count:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))

        for (x, y, w, h) in faces[:1]:
            face = frame[y : y + h, x : x + w]
            img_path = output_dir / f"{name}_{saved + 1:03d}.jpg"
            cv2.imwrite(str(img_path), face)
            saved += 1
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Saved {saved}/{count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            break

        cv2.imshow("Capture Dataset", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Capture complete: {saved} images saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture face images for one student.")
    parser.add_argument("--name", required=True, help="Student name or ID")
    parser.add_argument("--count", type=int, default=40, help="Number of images to capture")
    parser.add_argument("--output", default="dataset", help="Dataset root folder")
    args = parser.parse_args()

    init_db()
    add_student(args.name)
    student_dir = Path(args.output) / args.name
    capture_images(args.name, args.count, student_dir)


def capture_generator(name: str, count: int, output_dir: Path):
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=True)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    saved = 0

    import time

    try:
        last_saved_time = 0
        while saved < count:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))

            current_time = time.time()
            if current_time - last_saved_time > 0.5:
                for (x, y, w, h) in faces[:1]:
                    face = frame[y : y + h, x : x + w]
                    img_path = output_dir / f"{name}_{saved + 1:03d}.jpg"
                    cv2.imwrite(str(img_path), face)
                    saved += 1
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    last_saved_time = current_time
                    break
            else:
                for (x, y, w, h) in faces[:1]:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 160, 200), 2)
                    break 

            cv2.putText(frame, f"Saved {saved}/{count} (Move Head!)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            ret_encode, buffer = cv2.imencode('.jpg', frame)
            if ret_encode:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
    finally:
        cap.release()

    # Once capture complete, show training status
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Capture Complete! Creating embeddings...", (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ret_encode, buffer = cv2.imencode('.jpg', img)
    if ret_encode:
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    
    from train_embeddings import build_embeddings
    build_embeddings()

    # Final frame
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Training Complete! You may return to Dashboard.", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    ret_encode, buffer = cv2.imencode('.jpg', img)
    if ret_encode:
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
