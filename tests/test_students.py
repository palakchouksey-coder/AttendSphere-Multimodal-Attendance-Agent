"""
Unit tests for student management: registration, validation, search, update, deactivation.
"""

import os
import tempfile
import pytest

from attendsphere.database import init_db
from attendsphere.students import (
    activate_student,
    deactivate_student,
    get_all_students,
    get_student_by_id,
    register_student,
    search_students,
    update_student,
    validate_student_input,
)


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def test_register_student_success(temp_db):
    ok, msg = register_student(
        student_id="STU-001",
        full_name="Alice Smith",
        department="Computer Science",
        email="alice@univ.edu",
        db_path=temp_db,
    )
    assert ok is True
    assert "registered successfully" in msg

    student = get_student_by_id("STU-001", db_path=temp_db)
    assert student is not None
    assert student["full_name"] == "Alice Smith"
    assert student["department"] == "Computer Science"
    assert student["status"] == "Active"


def test_register_duplicate_student_id_fails(temp_db):
    ok1, _ = register_student("STU-002", "Bob Jones", "IT", db_path=temp_db)
    assert ok1 is True

    ok2, err = register_student("STU-002", "Robert Jones", "IT", db_path=temp_db)
    assert ok2 is False
    assert "already exists" in err.lower()


def test_student_input_validation():
    ok, msg = validate_student_input("", "John Doe", "Physics")
    assert ok is False
    assert "Student ID is required" in msg

    ok, msg = validate_student_input("STU-1", "", "Physics")
    assert ok is False
    assert "Full Name is required" in msg

    ok, msg = validate_student_input("STU-1", "John", "")
    assert ok is False
    assert "Department or Class is required" in msg

    ok, msg = validate_student_input("STU-1", "John", "CS", email="notanemail")
    assert ok is False
    assert "Invalid email format" in msg


def test_search_and_filter_students(temp_db):
    register_student("CS-101", "Priya Sharma", "Computer Science", db_path=temp_db)
    register_student("IT-201", "Rahul Kumar", "Information Technology", db_path=temp_db)
    register_student("CS-102", "Sneha Patel", "Computer Science", db_path=temp_db)

    results = search_students("priya", db_path=temp_db)
    assert len(results) == 1
    assert results[0]["student_id"] == "CS-101"

    results_cs = search_students("Computer Science", db_path=temp_db)
    assert len(results_cs) == 2


def test_update_and_deactivate_student(temp_db):
    register_student("STU-999", "Mark Wood", "Robotics", db_path=temp_db)

    ok, _ = update_student(
        student_id="STU-999",
        full_name="Mark A. Wood",
        department="Robotics & AI",
        email="mark@lab.edu",
        status="Active",
        db_path=temp_db,
    )
    assert ok is True

    updated = get_student_by_id("STU-999", db_path=temp_db)
    assert updated["full_name"] == "Mark A. Wood"
    assert updated["department"] == "Robotics & AI"

    # Deactivate
    ok_deact, _ = deactivate_student("STU-999", db_path=temp_db)
    assert ok_deact is True

    deact_student = get_student_by_id("STU-999", db_path=temp_db)
    assert deact_student["status"] == "Inactive"

    # Reactivate
    ok_act, _ = activate_student("STU-999", db_path=temp_db)
    assert ok_act is True
    assert get_student_by_id("STU-999", db_path=temp_db)["status"] == "Active"
