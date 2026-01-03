import os
import re
import cv2
import numpy as np
import face_recognition
from PIL import Image

from backend.db_config import get_connection
from backend.utils import serialize_embedding
from backend.alarm import speak_message

def normalize_image_for_face_recognition(img):
    """
    Accept PIL.Image or numpy array. Returns HxWx3 uint8 contiguous RGB array.
    Converts grayscale or BGR to RGB automatically.
    """
    if isinstance(img, Image.Image):
        img = img.convert("RGB")
        img = np.array(img)

    img = np.asarray(img)

    # Handle grayscale
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    # Remove alpha channel if present
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Image must be HxWx3 RGB. Got shape={getattr(img, 'shape', None)}")

    # Convert floats to uint8
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img * 255, 0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    # Convert BGR->RGB if needed
    mean_diff = float(img[..., 0].mean()) - float(img[..., 2].mean())
    if mean_diff > 0:  # likely BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return np.ascontiguousarray(img, dtype=np.uint8)

def ensure_rgb_uint8(img):
    """Ensure numpy HxWx3 uint8 RGB contiguous array"""
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected HxWx3 array")
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img * 255, 0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    return np.ascontiguousarray(img, dtype=np.uint8)

def is_face_already_registered(new_face_encoding, tolerance=0.45, log_callback=None):
    try:
        db = get_connection()
        cursor = db.cursor()
        cursor.execute("SELECT id, name, roll_no, face_embedding FROM students")
        rows = cursor.fetchall()
        db.close()
    except Exception as e:
        if log_callback: log_callback(f"DB error: {e}")
        else: print(f"DB error: {e}")
        return False

    for sid, name, roll_no, emb in rows:
        try:
            if emb is None:
                continue
            if isinstance(emb, (bytes, bytearray)):
                known = np.frombuffer(emb, dtype=np.float64)
            elif isinstance(emb, str):
                known = np.array(eval(emb))
            else:
                known = np.array(emb)
            if known.size == 0:
                continue
            dist = np.linalg.norm(known - new_face_encoding)
            if dist < tolerance:
                if log_callback: log_callback(f"Duplicate: {name} ({roll_no}), dist={dist:.3f}")
                else: print(f"Duplicate: {name} ({roll_no}), dist={dist:.3f}")
                speak_message(f"This face is already registered as {name}.")
                return True
        except Exception:
            continue
    return False

def register_student(name, roll_no, email, frame, from_gui=False, log_callback=None):
    # Normalize frame
    try:
        img = ensure_rgb_uint8(frame) if from_gui else normalize_image_for_face_recognition(frame)
    except Exception as e:
        if log_callback: log_callback(f"Invalid frame: {e}")
        else: print(f"Invalid frame: {e}")
        speak_message("Camera error. Try again.")
        return "error"

    # Detect faces
    try:
        face_locations = face_recognition.face_locations(img)
        encodings = face_recognition.face_encodings(img, face_locations)
    except Exception as e:
        if log_callback: log_callback(f"Face recognition error: {e}")
        else: print(f"Face recognition error: {e}")
        speak_message("Face recognition error. Try again.")
        return "error"

    if not encodings:
        speak_message("No face detected. Please align your face.")
        return "no_face"

    encoding = encodings[0]

    # Check duplicates
    if is_face_already_registered(encoding, log_callback=log_callback):
        return "duplicate"

    # Save face image
    try:
        save_dir = os.path.join(os.getcwd(), "faces")
        os.makedirs(save_dir, exist_ok=True)
        name_sanitized = re.sub(r'[^\w\s-]', '', name).replace(" ", "_")
        filename = f"{name_sanitized}_{roll_no}.jpg"

        img_path = os.path.join(save_dir, filename)
        cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if log_callback: log_callback(f"Saved: {img_path}")
    except Exception as e:
        if log_callback: log_callback(f"Save error: {e}")
        else: print(f"Save error: {e}")
        speak_message("Failed to save face image.")
        return "save_error"

    # Save embedding to DB
    try:
        db = get_connection()
        cursor = db.cursor()
        cursor.execute(
            "INSERT INTO students (name, roll_no, email, face_embedding) VALUES (%s, %s, %s, %s)",
            (name, roll_no, email, serialize_embedding(encoding))
        )
        db.commit()
        db.close()
        speak_message(f"Student {name} registered successfully.")
        if log_callback: log_callback(f"Registered: {name} ({roll_no})")
        return "success"
    except Exception as e:
        if log_callback: log_callback(f"DB error: {e}")
        speak_message("Database error. Registration failed.")
        return "db_error"
