"""
Unit tests for AttendSphere database initialization, schema integrity, and seeding.
"""

import os
import tempfile
import pytest

from attendsphere.database import db_session, get_connection, init_db, reset_db, seed_demo_data


@pytest.fixture
def temp_db():
    """Create a clean isolated temporary SQLite database for testing."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def test_init_db_creates_expected_tables(temp_db):
    """Verify that all core AttendSphere tables are created successfully."""
    with db_session(temp_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row["name"] for row in cursor.fetchall()]

    expected = {"students", "sessions", "attendance", "face_enrollments", "participation_events", "audio_logs"}
    assert expected.issubset(set(tables))


def test_seed_demo_data(temp_db):
    """Verify that demo seeding creates sample records without error."""
    stats = seed_demo_data(temp_db)
    assert stats["students"] > 0
    assert stats["sessions"] > 0
    assert stats["attendance"] > 0
    assert stats["events"] > 0

    with db_session(temp_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM students;")
        count = cursor.fetchone()[0]
        assert count == stats["students"]


def test_reset_db(temp_db):
    """Verify that resetting clears tables and restores schema."""
    seed_demo_data(temp_db)
    reset_db(temp_db)

    with db_session(temp_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM students;")
        assert cursor.fetchone()[0] == 0
        cursor.execute("SELECT COUNT(*) FROM sessions;")
        assert cursor.fetchone()[0] == 0
