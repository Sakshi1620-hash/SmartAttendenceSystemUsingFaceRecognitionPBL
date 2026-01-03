import cv2
import numpy as np
import face_recognition
from datetime import datetime
from backend.db_config import get_connection
from backend.utils import deserialize_embedding
from backend.alarm import speak_message

def ensure_rgb_uint8(img):
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected HxWx3 array")
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img * 255, 0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    return np.ascontiguousarray(img, dtype=np.uint8)

def load_known_faces(log_callback=None):
    try:
        db = get_connection()
        cursor = db.cursor()
        cursor.execute("SELECT id, name, roll_no, face_embedding FROM students")
        students = cursor.fetchall()
        db.close()
    except Exception as e:
        if log_callback: log_callback(f"DB load error: {e}")
        else: print(f"DB load error: {e}")
        return [], [], [], []
    ids, names, rolls, embeddings = [], [], [], []
    for sid, name, roll_no, emb in students:
        try:
            dec = deserialize_embedding(emb)
            if dec.size == 0: continue
            ids.append(sid)
            names.append(name)
            rolls.append(roll_no)
            embeddings.append(dec)
        except Exception:
            continue
    return ids, names, rolls, embeddings

def mark_attendance(student_id, log_callback=None):
    """Mark attendance in DB if not already taken today"""
    db = get_connection()
    cursor = db.cursor()
    today = datetime.now().date()
    cursor.execute("SELECT * FROM attendance WHERE student_id=%s AND date=%s", (student_id, today))
    if cursor.fetchone() is not None:
        db.close()
        if log_callback: log_callback(f"Attendance already marked for ID {student_id}")
        return False  # already marked
    cursor.execute(
        "INSERT INTO attendance (student_id, date, time, status) VALUES (%s,%s,%s,%s)",
        (student_id, today, datetime.now().strftime("%H:%M:%S"), "Present")
    )
    db.commit()
    db.close()
    speak_message(f"Attendance marked for ID {student_id}")
    if log_callback: log_callback(f"Attendance marked for ID {student_id}")
    return True

def recognize(frame, from_gui=False, log_callback=None, session_marked=None, update_ui_callback=None):
    if session_marked is None:
        session_marked = set()

    try:
        rgb = ensure_rgb_uint8(frame) if from_gui else ensure_rgb_uint8(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except Exception as e:
        if log_callback: log_callback(f"Invalid frame: {e}")
        return []

    ids, names, rolls, embeddings = load_known_faces(log_callback=log_callback)
    if len(embeddings) == 0:
        if log_callback: log_callback("No known faces loaded.")
        return []

    face_data = []

    try:
        face_locs = face_recognition.face_locations(rgb)
        face_encs = face_recognition.face_encodings(rgb, face_locs)
    except Exception as e:
        if log_callback: log_callback(f"Face recognition error: {e}")
        return []

    for (top, right, bottom, left), enc in zip(face_locs, face_encs):
        name = "Unknown"
        color = (0, 0, 255)  # RED for unknown

        if embeddings:
            distances = face_recognition.face_distance(embeddings, enc)
            best_idx = np.argmin(distances)
            if distances[best_idx] < 0.45:
                name = names[best_idx]
                sid = ids[best_idx]

                if name not in session_marked:
                    marked = mark_attendance(sid, log_callback=log_callback)
                    session_marked.add(name)  # mark in session no matter what
                    color = (0, 255, 0)  # green for known face
                    if marked:
                        if log_callback:
                            log_callback(f"Attendance marked: {name}")
                    else:
                        if log_callback:
                            log_callback(f"Attendance already marked for {name}")
                    if update_ui_callback:
                        update_ui_callback()
                else:
                    # Already in session, just draw green rectangle
                    color = (0, 255, 0)

        face_data.append((top, right, bottom, left, name, color))

    return face_data
