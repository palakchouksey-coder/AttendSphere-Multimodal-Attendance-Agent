"""
Computer Vision Module for AttendSphere
Provides OpenCV Haar Cascade face detection, face ROI extraction,
and an optional, consent-based local biometric verification workflow.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Optional

import cv2
import numpy as np

from attendsphere.database import db_session, init_db

DEFAULT_FACES_DIR = os.path.join("data", "faces")

# Initialize OpenCV Haar Cascade Classifier
_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE = None


def get_face_cascade() -> cv2.CascadeClassifier:
    """Lazy loader for Haar cascade classifier."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None or _FACE_CASCADE.empty():
        if not os.path.exists(_CASCADE_PATH):
            raise FileNotFoundError(f"OpenCV Haar cascade file not found at: {_CASCADE_PATH}")
        _FACE_CASCADE = cv2.CascadeClassifier(_CASCADE_PATH)
    return _FACE_CASCADE


def detect_faces(
    image_bgr: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (30, 30),
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Detect frontal faces in an image using OpenCV Haar Cascades.
    Returns:
      annotated_image: BGR image with drawn bounding boxes and detection counts.
      boxes: List of (x, y, w, h) bounding coordinates.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr, []

    cascade = get_face_cascade()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    annotated = image_bgr.copy()
    boxes: list[tuple[int, int, int, int]] = []

    for i, (x, y, w, h) in enumerate(faces):
        boxes.append((int(x), int(y), int(w), int(h)))

        # Draw primary box (Electric Blue / Azure #2563EB -> BGR: (235, 99, 37))
        color = (235, 99, 37)
        thickness = 2
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

        # Draw aesthetic corner accents
        corner_len = int(min(w, h) * 0.2)
        accent_color = (255, 200, 50)
        accent_thick = 3
        # Top-left
        cv2.line(annotated, (x, y), (x + corner_len, y), accent_color, accent_thick)
        cv2.line(annotated, (x, y), (x, y + corner_len), accent_color, accent_thick)
        # Top-right
        cv2.line(annotated, (x + w, y), (x + w - corner_len, y), accent_color, accent_thick)
        cv2.line(annotated, (x + w, y), (x + w, y + corner_len), accent_color, accent_thick)
        # Bottom-left
        cv2.line(annotated, (x, y + h), (x + corner_len, y + h), accent_color, accent_thick)
        cv2.line(annotated, (x, y + h), (x, y + h - corner_len), accent_color, accent_thick)
        # Bottom-right
        cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), accent_color, accent_thick)
        cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), accent_color, accent_thick)

        # Face label tag
        label = f"Face #{i+1}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thick = 1
        (txt_w, txt_h), _ = cv2.getTextSize(label, font, font_scale, font_thick)

        label_y = max(y - 8, txt_h + 8)
        cv2.rectangle(
            annotated,
            (x, label_y - txt_h - 4),
            (x + txt_w + 8, label_y + 4),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x + 4, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    return annotated, boxes


def extract_face_chip(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    target_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """
    Extract, crop with boundary padding, and normalize a face ROI.
    Returns normalized grayscale image chip.
    """
    img_h, img_w = image_bgr.shape[:2]
    x, y, w, h = bbox

    # Add 10% padding
    pad_x = int(w * 0.1)
    pad_y = int(h * 0.1)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    chip = image_bgr[y1:y2, x1:x2]
    if chip.size == 0:
        return np.zeros((target_size[1], target_size[0]), dtype=np.uint8)

    # Grayscale conversion
    if len(chip.shape) == 3:
        gray_chip = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    else:
        gray_chip = chip

    resized = cv2.resize(gray_chip, target_size, interpolation=cv2.INTER_AREA)

    # Histogram equalization for illumination normalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    normalized = clahe.apply(resized)
    return normalized


def compute_face_descriptor(face_chip_gray: np.ndarray) -> np.ndarray:
    """
    Compute a multi-cell spatial histogram & gradient descriptor for face comparison.
    Yields an L2-normalized 1D feature vector.
    """
    if face_chip_gray is None or face_chip_gray.size == 0:
        return np.zeros(256, dtype=np.float32)

    # Ensure fixed 128x128
    if face_chip_gray.shape != (128, 128):
        face_chip_gray = cv2.resize(face_chip_gray, (128, 128))

    # Divide into 8x8 blocks (each 16x16)
    cells_y, cells_x = 8, 8
    cell_h, cell_w = 16, 16
    descriptor_parts = []

    for cy in range(cells_y):
        for cx in range(cells_x):
            cell = face_chip_gray[cy * cell_h : (cy + 1) * cell_h, cx * cell_w : (cx + 1) * cell_w]
            # 8-bin intensity histogram per cell
            hist, _ = np.histogram(cell, bins=8, range=(0, 256))
            descriptor_parts.extend(hist.astype(np.float32))

    vector = np.array(descriptor_parts, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm > 1e-6:
        vector = vector / norm
    return vector


def enroll_student_face(
    student_id: str,
    face_chip: np.ndarray,
    consent_given: bool = True,
    db_path: Optional[str] = None,
    face_dir: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Enroll a student's face sample locally after explicit consent.
    Saves image chip to local disk and records entry in database.
    """
    if not consent_given:
        return False, "Biometric enrollment requires explicit student/instructor consent."

    init_db(db_path)
    clean_id = student_id.strip().upper()
    storage_dir = face_dir or DEFAULT_FACES_DIR
    os.makedirs(storage_dir, exist_ok=True)

    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT full_name FROM students WHERE student_id = ?;", (clean_id,))
        stu_row = cursor.fetchone()
        if not stu_row:
            return False, f"Student ID '{clean_id}' does not exist."
        student_name = stu_row["full_name"]

        # Ensure normalized chip
        if len(face_chip.shape) == 3:
            face_chip = cv2.cvtColor(face_chip, cv2.COLOR_BGR2GRAY)
        if face_chip.shape != (128, 128):
            face_chip = cv2.resize(face_chip, (128, 128))

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{clean_id}_{timestamp_str}.png"
        filepath = os.path.join(storage_dir, filename)

        # Write to disk
        success = cv2.imwrite(filepath, face_chip)
        if not success:
            return False, f"Failed to save face sample to disk at {filepath}."

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO face_enrollments (student_id, sample_filename, enrolled_at, consent_given)
            VALUES (?, ?, ?, 1);
            """,
            (clean_id, filename, now_str),
        )

    return True, f"Face sample successfully enrolled for {student_name} ({clean_id})."


def predict_face_identity(
    query_face_chip: np.ndarray,
    db_path: Optional[str] = None,
    face_dir: Optional[str] = None,
    similarity_threshold: float = 75.0,
) -> dict[str, Any]:
    """
    Compare query face against all locally enrolled student samples.
    Calculates cosine similarity in normalized feature space.

    Returns candidate identification dictionary with confidence score,
    sample reference path, and human verification requirement notice.
    """
    init_db(db_path)
    storage_dir = face_dir or DEFAULT_FACES_DIR

    query_descriptor = compute_face_descriptor(query_face_chip)

    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT fe.id, fe.student_id, fe.sample_filename, fe.enrolled_at, s.full_name, s.department
            FROM face_enrollments fe
            JOIN students s ON fe.student_id = s.student_id
            WHERE s.status = 'Active';
            """
        )
        enrolled_records = cursor.fetchall()

    if not enrolled_records:
        return {
            "matched": False,
            "student_id": None,
            "student_name": None,
            "confidence": 0.0,
            "similarity": 0.0,
            "distance": 1.0,
            "threshold": similarity_threshold,
            "sample_path": None,
            "total_candidates_evaluated": 0,
            "message": "No enrolled face samples found in database. Please enroll students first.",
        }

    best_match_id = None
    best_match_name = None
    best_similarity = -1.0
    best_sample_path = None

    for rec in enrolled_records:
        filename = rec["sample_filename"]
        sample_path = os.path.join(storage_dir, filename)

        if not os.path.exists(sample_path):
            continue

        sample_img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
        if sample_img is None:
            continue

        sample_descriptor = compute_face_descriptor(sample_img)
        # Cosine similarity for unit vectors: dot product
        cos_sim = float(np.dot(query_descriptor, sample_descriptor))
        # Clamp to [0.0, 1.0]
        cos_sim = max(0.0, min(1.0, cos_sim))

        if cos_sim > best_similarity:
            best_similarity = cos_sim
            best_match_id = rec["student_id"]
            best_match_name = rec["full_name"]
            best_sample_path = sample_path

    confidence_pct = round(best_similarity * 100, 1)
    distance = round(1.0 - best_similarity, 3)

    is_match = (confidence_pct >= similarity_threshold) and (best_match_id is not None)

    if is_match:
        msg = f"Candidate match identified as {best_match_name} ({best_match_id}) with {confidence_pct}% confidence. Instructor confirmation required."
    else:
        msg = f"Biometric confidence ({confidence_pct}%) is below verification threshold ({similarity_threshold}%). Identity uncertain; manual selection required."

    return {
        "matched": is_match,
        "student_id": best_match_id if is_match else None,
        "student_name": best_match_name if is_match else None,
        "confidence": confidence_pct,
        "similarity": round(best_similarity, 4),
        "distance": distance,
        "threshold": similarity_threshold,
        "sample_path": best_sample_path,
        "total_candidates_evaluated": len(enrolled_records),
        "message": msg,
    }


def delete_student_enrollments(
    student_id: str,
    db_path: Optional[str] = None,
    face_dir: Optional[str] = None,
) -> tuple[bool, str]:
    """Delete all biometric samples and database records for a student."""
    init_db(db_path)
    clean_id = student_id.strip().upper()
    storage_dir = face_dir or DEFAULT_FACES_DIR

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT sample_filename FROM face_enrollments WHERE student_id = ?;", (clean_id,))
            rows = cursor.fetchall()

            deleted_files = 0
            for row in rows:
                filepath = os.path.join(storage_dir, row["sample_filename"])
                if os.path.exists(filepath):
                    try:
                        os.remove(filepath)
                        deleted_files += 1
                    except OSError:
                        pass

            cursor.execute("DELETE FROM face_enrollments WHERE student_id = ?;", (clean_id,))

        return True, f"Deleted {len(rows)} biometric record(s) and {deleted_files} sample file(s) for student {clean_id}."
    except Exception as exc:
        return False, f"Error deleting face enrollment data: {str(exc)}"


def get_enrolled_roster(
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve list of all students with biometric samples enrolled."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT fe.id,
                   fe.student_id,
                   s.full_name,
                   s.department,
                   fe.sample_filename,
                   fe.enrolled_at,
                   fe.consent_given
            FROM face_enrollments fe
            JOIN students s ON fe.student_id = s.student_id
            ORDER BY fe.enrolled_at DESC;
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
