"""
Unit tests for session management: creation, validation, updates, deletion.
"""

import os
import tempfile
import pytest

from attendsphere.database import init_db
from attendsphere.sessions import (
    create_session,
    delete_session,
    get_all_sessions,
    get_session_by_id,
    update_session,
    validate_session_input,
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


def test_create_session_success(temp_db):
    ok, msg = create_session(
        session_id="SES-001",
        subject="Computer Vision",
        session_date="2026-10-26",
        start_time="10:00",
        instructor_name="Dr. Smith",
        end_time="11:30",
        description="Intro to CNNs",
        db_path=temp_db,
    )
    assert ok is True
    assert "created successfully" in msg

    sess = get_session_by_id("SES-001", db_path=temp_db)
    assert sess is not None
    assert sess["subject"] == "Computer Vision"
    assert sess["instructor_name"] == "Dr. Smith"


def test_duplicate_session_id_fails(temp_db):
    ok1, _ = create_session(
        session_id="SES-002",
        subject="AI Ethics",
        session_date="2026-10-26",
        start_time="14:00",
        instructor_name="Prof. Brown",
        db_path=temp_db,
    )
    assert ok1 is True

    ok2, err = create_session(
        session_id="SES-002",
        subject="AI Ethics 2",
        session_date="2026-10-27",
        start_time="14:00",
        instructor_name="Prof. Brown",
        db_path=temp_db,
    )
    assert ok2 is False
    assert "already exists" in err.lower()


def test_session_validation():
    ok, msg = validate_session_input("", "Subject", "2026-10-26", "10:00", "Dr. A")
    assert ok is False
    assert "Session ID is required" in msg

    ok, msg = validate_session_input("S1", "", "2026-10-26", "10:00", "Dr. A")
    assert ok is False
    assert "Subject or Class Name is required" in msg


def test_update_and_delete_session(temp_db):
    create_session("SES-003", "Math", "2026-10-28", "09:00", "Dr. Euler", db_path=temp_db)

    ok_upd, _ = update_session(
        session_id="SES-003",
        subject="Discrete Mathematics",
        session_date="2026-10-29",
        start_time="09:30",
        end_time="11:00",
        instructor_name="Dr. Euler",
        description="Graph theory",
        db_path=temp_db,
    )
    assert ok_upd is True

    sess = get_session_by_id("SES-003", db_path=temp_db)
    assert sess["subject"] == "Discrete Mathematics"
    assert sess["start_time"] == "09:30"

    ok_del, _ = delete_session("SES-003", db_path=temp_db)
    assert ok_del is True
    assert get_session_by_id("SES-003", db_path=temp_db) is None
