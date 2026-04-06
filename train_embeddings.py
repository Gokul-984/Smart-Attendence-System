import os
import numpy as np
import face_recognition
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"
OUTPUT_FILE = Path(__file__).parent / "embeddings" / "known_faces.npz"


def build_embeddings():
    known_encodings = []
    known_names = []

    if not DATASET_DIR.exists():
        raise FileNotFoundError("Dataset directory not found. Run dataset_capture.py first.")

    for student_dir in sorted(DATASET_DIR.iterdir()):
        if not student_dir.is_dir():
            continue
        name = student_dir.name
        for image_path in sorted(student_dir.glob("*.jpg")):
            image = face_recognition.load_image_file(str(image_path))
            face_locations = face_recognition.face_locations(image, model="hog")
            # Use num_jitters=10 to heavily augment the training data and improve accuracy bounds
            encodings = face_recognition.face_encodings(image, face_locations, num_jitters=10)
            if len(encodings) != 1:
                print(f"Skipping {image_path.name}: found {len(encodings)} faces")
                continue
            known_encodings.append(encodings[0])
            known_names.append(name)
            print(f"Embedded {name}/{image_path.name}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(OUTPUT_FILE), encodings=known_encodings, names=known_names)
    print(f"Saved embeddings: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_embeddings()
