# Smart Attendance Management System

A local prototype for face-based attendance with basic anti-spoofing and SQLite storage.

## Project Structure

- `dataset/` - captured student images
- `embeddings/` - stored face embeddings
- `models/` - optional trained models
- `attendance_db.py` - SQLite attendance utilities
- `dataset_capture.py` - collect student face images
- `train_embeddings.py` - build face embeddings from dataset
- `liveness.py` - blink-based liveness detector
- `recognize_attendance.py` - live recognition + attendance logger
- `app.py` - Flask dashboard for attendance review

## Setup

1. Create a Python virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Workflow

1. Collect dataset:

```powershell
python dataset_capture.py --name student_name --count 40
```

2. Train embeddings:

```powershell
python train_embeddings.py
```

3. Start recognition and attendance logging:

```powershell
python recognize_attendance.py
```

4. Open dashboard:

```powershell
python app.py
```

## Training Notes

- Capture 30–50 images per student with varied poses, lighting, and glasses/no glasses.
- Use `train_embeddings.py` after capturing dataset to create the embeddings file.
- For prototype anti-spoofing, the system uses blink detection. In production, replace with a dedicated anti-spoof CNN.
- Local SQLite is enough for a semester-level project.
