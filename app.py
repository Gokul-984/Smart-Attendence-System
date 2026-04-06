from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
from attendance_db import init_db, get_students, get_attendance, add_student
from pathlib import Path
import shutil

app = Flask(__name__)

@app.route("/")
def index():
    init_db()
    students = get_students()
    attendance = get_attendance()
    return render_template("index.html", students=students, attendance=attendance)

@app.route("/refresh")
def refresh():
    return redirect(url_for("index"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name")
        if name:
            # We don't add student to DB yet, dataset logic creates it if needed
            # Wait, our previous logic added it here. Let's keep it.
            add_student(name)
            return redirect(url_for("capture", name=name))
    return render_template("register.html")

@app.route("/capture/<name>")
def capture(name):
    return render_template("capture.html", name=name)

@app.route("/video_feed/capture/<name>")
def video_feed_capture(name):
    from dataset_capture import capture_generator
    output_dir = Path("dataset") / name
    return Response(capture_generator(name, 40, output_dir), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/capture_progress/<name>")
def capture_progress(name):
    target = Path("dataset") / name
    count = 0
    if target.exists():
        count = len(list(target.glob("*.jpg")))
    return jsonify({"progress": count, "total": 40})

@app.route("/delete/<int:student_id>", methods=["POST"])
def delete_student(student_id):
    from attendance_db import get_connection
    conn = get_connection()
    student = conn.execute("SELECT name FROM students WHERE id = ?", (student_id,)).fetchone()
    if student:
        name = student["name"]
        conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
        conn.commit()
        
        target = Path("dataset") / name
        if target.exists():
            shutil.rmtree(target)
            
        try:
            from train_embeddings import build_embeddings
            build_embeddings()
        except:
            pass # ignore if it fails due to no folders remaining
    conn.close()
    return redirect(url_for("index"))

@app.route("/mark")
def mark():
    return render_template("mark.html")

@app.route("/video_feed/recognize")
def video_feed_recognize():
    def gen_with_errors():
        try:
            from recognize_attendance import recognize_generator
            yield from recognize_generator()
        except Exception as e:
            import traceback
            print("[VIDEO FEED ERROR]", traceback.format_exc())
    return Response(gen_with_errors(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/attendance_today")
def api_attendance_today():
    from attendance_db import get_attendance
    from datetime import datetime
    rows = get_attendance()
    result = []
    for r in rows:
        d = datetime.strptime(r["date"], "%Y-%m-%d")
        day_name = d.strftime("%A")
        result.append({
            "id": r["id"],
            "name": r["name"],
            "department": r["department"],
            "date": f"{r['date']} ({day_name})",
            "time": r["time"],
            "status": r["status"],
        })
    return jsonify(result)

@app.route("/api/delete_attendance/<int:entry_id>", methods=["DELETE", "POST"])
def api_delete_attendance(entry_id):
    from attendance_db import delete_attendance
    delete_attendance(entry_id)
    return jsonify({"success": True})

if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
