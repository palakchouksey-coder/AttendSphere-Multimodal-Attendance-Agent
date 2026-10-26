"""
Unit tests for Computer Vision module: face detection, ROI extraction, and biometric enrollment.
"""

import os
import tempfile
import cv2
import numpy as np
import pytest

from attendsphere.database import init_db
from attendsphere.students import register_student
from attendsphere.vision import (
    compute_face_descriptor,
    delete_student_enrollments,
    detect_faces,
    enroll_student_face,
    extract_face_chip,
    get_enrolled_roster,
    predict_face_identity,
)


@pytest.fixture
def vision_env():
    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    faces_dir = tempfile.mkdtemp()
    init_db(db_path)
    register_student("STU-VIS", "Vision Tester", "AI Dept", db_path=db_path)
    yield db_path, faces_dir

    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except OSError:
            pass


def test_detect_faces_blank_image():
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    annotated, boxes = detect_faces(blank)
    assert len(boxes) == 0
    assert annotated.shape == blank.shape


def test_extract_face_chip_and_descriptor():
    dummy = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    chip = extract_face_chip(dummy, (20, 20, 80, 80))
    assert chip.shape == (128, 128)

    desc = compute_face_descriptor(chip)
    assert desc.shape == (512,)
    # Verify L2 unit norm
    assert np.isclose(np.linalg.norm(desc), 1.0, atol=1e-3)


def test_face_enrollment_and_prediction(vision_env):
    db_path, faces_dir = vision_env
    dummy_face = np.ones((128, 128), dtype=np.uint8) * 120

    # Enroll without consent fails
    ok_no_consent, _ = enroll_student_face("STU-VIS", dummy_face, consent_given=False, db_path=db_path, face_dir=faces_dir)
    assert ok_no_consent is False

    # Enroll with consent succeeds
    ok, msg = enroll_student_face("STU-VIS", dummy_face, consent_given=True, db_path=db_path, face_dir=faces_dir)
    assert ok is True

    roster = get_enrolled_roster(db_path=db_path)
    assert len(roster) == 1
    assert roster[0]["student_id"] == "STU-VIS"

    # Match identical face chip -> High confidence prediction
    pred = predict_face_identity(dummy_face, db_path=db_path, face_dir=faces_dir, similarity_threshold=70.0)
    assert pred["matched"] is True
    assert pred["student_id"] == "STU-VIS"
    assert pred["confidence"] >= 95.0

    # Clean up deletion
    ok_del, _ = delete_student_enrollments("STU-VIS", db_path=db_path, face_dir=faces_dir)
    assert ok_del is True
    assert len(get_enrolled_roster(db_path=db_path)) == 0
