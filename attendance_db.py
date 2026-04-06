import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "attendance.db"

CREATE_STUDENTS = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    department TEXT,
    created_at TEXT NOT NULL
)
"""

CREATE_ATTENDANCE = """
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY(student_id) REFERENCES students(id)
)
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute(CREATE_STUDENTS)
    conn.execute(CREATE_ATTENDANCE)
    conn.commit()
    conn.close()


def add_student(name: str, department: str = "Unknown"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT OR IGNORE INTO students (name, department, created_at) VALUES (?, ?, ?)",
        (name, department, datetime.now().isoformat()),
    )
    conn.commit()
    student_id = cur.lastrowid
    conn.close()
    return student_id


def get_student_by_name(name: str):
    conn = get_connection()
    student = conn.execute("SELECT * FROM students WHERE name = ?", (name,)).fetchone()
    conn.close()
    return student


def get_students():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    conn.close()
    return rows


def mark_attendance(student_id: int, status: str = "present"):
    today = datetime.now().date().isoformat()
    conn = get_connection()
    exists = conn.execute(
        "SELECT 1 FROM attendance WHERE student_id = ? AND date = ?", (student_id, today)
    ).fetchone()
    if exists:
        conn.close()
        return False

    now = datetime.now()
    conn.execute(
        "INSERT INTO attendance (student_id, date, time, status) VALUES (?, ?, ?, ?)",
        (student_id, today, now.strftime("%H:%M:%S"), status),
    )
    conn.commit()
    conn.close()
    return True


def get_attendance(date: str = None):
    conn = get_connection()
    if date is None:
        date = datetime.now().date().isoformat()
    rows = conn.execute(
        "SELECT a.id, s.name, s.department, a.date, a.time, a.status"
        " FROM attendance a JOIN students s ON a.student_id = s.id"
        " WHERE a.date = ? ORDER BY a.time",
        (date,),
    ).fetchall()
    conn.close()
    conn.close()
    return rows

def delete_attendance(attendance_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized at", DB_PATH)
