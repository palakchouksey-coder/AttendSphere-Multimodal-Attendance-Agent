"""
Unit tests for attendance operations: marking, duplicates prevention, updating, batch marking.
"""

import os
import tempfile
import pytest

from attendsphere.attendance import (
    batch_upsert_attendance,
    get_all_attendance_records,
    get_session_attendance,
    get_student_attendance_history,
    mark_attendance,
    update_attendance_record,
)
from attendsphere.database import init_db
from attendsphere.sessions import create_session
from attendsphere.students import register_student


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    register_student("STU-01", "Emma Watson", "Drama", db_path=path)
    register_student("STU-02", "Daniel Radcliffe", "Film", db_path=path)
    create_session("SES-10", "Acting 101", "2026-10-26", "10:00", "Director", db_path=path)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def test_mark_attendance_success(temp_db):
    ok, msg = mark_attendance("SES-10", "STU-01", "Present", note="On time", db_path=temp_db)
    assert ok is True
    assert "Attendance marked as 'Present'" in msg

    history = get_student_attendance_history("STU-01", db_path=temp_db)
    assert len(history) == 1
    assert history[0]["status"] == "Present"
    assert history[0]["session_id"] == "SES-10"


def test_duplicate_attendance_prevented(temp_db):
    ok1, _ = mark_attendance("SES-10", "STU-01", "Present", db_path=temp_db)
    assert ok1 is True

    # Attempt to mark same student in same session again
    ok2, err = mark_attendance("SES-10", "STU-01", "Absent", db_path=temp_db)
    assert ok2 is False
    assert "duplicate entry" in err.lower()


def test_update_attendance_record(temp_db):
    mark_attendance("SES-10", "STU-01", "Absent", note="Original note", db_path=temp_db)

    # Correct record to Present
    ok, msg = update_attendance_record("SES-10", "STU-01", "Present", note="Arrived with pass", db_path=temp_db)
    assert ok is True

    history = get_student_attendance_history("STU-01", db_path=temp_db)
    assert history[0]["status"] == "Present"
    assert history[0]["note"] == "Arrived with pass"


def test_session_attendance_roster(temp_db):
    mark_attendance("SES-10", "STU-01", "Present", db_path=temp_db)
    # STU-02 not marked yet

    roster = get_session_attendance("SES-10", db_path=temp_db)
    assert len(roster) == 2

    stu1_rec = next(r for r in roster if r["student_id"] == "STU-01")
    stu2_rec = next(r for r in roster if r["student_id"] == "STU-02")

    assert stu1_rec["attendance_status"] == "Present"
    assert stu2_rec["attendance_status"] == "Unmarked"


def test_batch_upsert_attendance(temp_db):
    records = [
        {"student_id": "STU-01", "status": "Late", "note": "Transit delay"},
        {"student_id": "STU-02", "status": "Present", "note": "Attended lab"},
    ]
    created, updated, errors = batch_upsert_attendance("SES-10", records, db_path=temp_db)
    assert len(errors) == 0
    assert created + updated == 2

    history_stu2 = get_student_attendance_history("STU-02", db_path=temp_db)
    assert len(history_stu2) == 1
    assert history_stu2[0]["status"] == "Present"
