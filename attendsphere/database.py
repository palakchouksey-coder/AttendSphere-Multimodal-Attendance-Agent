"""
Database Layer for AttendSphere
Provides SQLite database connection management, schema migrations,
and utility functions using parameterized queries.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Generator, Optional

DEFAULT_DB_PATH = os.path.join("data", "attendsphere.db")


def get_db_path(custom_path: Optional[str] = None) -> str:
    """Return the database path, ensuring the parent directory exists."""
    path = custom_path or os.getenv("ATTENDSPHERE_DB_PATH", DEFAULT_DB_PATH)
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    return path


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Establish and return a new SQLite connection.
    Configures Row factory and enables foreign key constraints.
    """
    path = get_db_path(db_path)
    conn = sqlite3.connect(path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[str] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for safe database transactions with auto-commit/rollback."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initialize all required database tables for AttendSphere.
    Idempotent: Uses CREATE TABLE IF NOT EXISTS.
    """
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        # Students Table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL,
                email TEXT,
                registration_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Active',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        # Class Sessions Table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                subject TEXT NOT NULL,
                session_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                instructor_name TEXT NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        # Attendance Records Table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('Present', 'Absent', 'Late')),
                marked_at TEXT NOT NULL,
                method TEXT NOT NULL DEFAULT 'Manual',
                note TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
                UNIQUE (session_id, student_id)
            );
            """
        )

        # Face Enrollments Table (Consent-Based Biometrics)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS face_enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                sample_filename TEXT NOT NULL,
                enrolled_at TEXT NOT NULL,
                consent_given INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            );
            """
        )

        # Participation Events Table (Engagement Insights)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS participation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                recorded_at TEXT NOT NULL,
                notes TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            );
            """
        )

        # Audio Session Logs Table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                speaking_ratio REAL NOT NULL,
                avg_energy REAL NOT NULL,
                analyzed_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            );
            """
        )

        # Indexes for frequent lookups
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_students_status ON students(status);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_session ON attendance(session_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance(student_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_date ON sessions(session_date);")


def reset_db(db_path: Optional[str] = None) -> None:
    """Drop all tables and recreate the database schema."""
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS audio_logs;")
        cursor.execute("DROP TABLE IF EXISTS participation_events;")
        cursor.execute("DROP TABLE IF EXISTS face_enrollments;")
        cursor.execute("DROP TABLE IF EXISTS attendance;")
        cursor.execute("DROP TABLE IF EXISTS sessions;")
        cursor.execute("DROP TABLE IF EXISTS students;")
    init_db(db_path)


def seed_demo_data(db_path: Optional[str] = None) -> dict[str, int]:
    """
    Populate the database with realistic sample records for demonstration,
    testing, and capstone presentations.
    """
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        # Check if already seeded
        cursor.execute("SELECT COUNT(*) FROM students;")
        if cursor.fetchone()[0] > 0:
            return {"students": 0, "sessions": 0, "attendance": 0}

        sample_students = [
            ("STU-1001", "Aarav Sharma", "Computer Science", "aarav.sharma@example.edu", "2026-08-15", "Active"),
            ("STU-1002", "Diya Patel", "Computer Science", "diya.patel@example.edu", "2026-08-15", "Active"),
            ("STU-1003", "Rohan Mehta", "Information Technology", "rohan.mehta@example.edu", "2026-08-16", "Active"),
            ("STU-1004", "Ananya Verma", "Information Technology", "ananya.verma@example.edu", "2026-08-16", "Active"),
            ("STU-1005", "Kabir Singh", "Data Science", "kabir.singh@example.edu", "2026-08-17", "Active"),
            ("STU-1006", "Ishaan Roy", "Data Science", "ishaan.roy@example.edu", "2026-08-17", "Active"),
            ("STU-1007", "Mira Nair", "Computer Science", "mira.nair@example.edu", "2026-08-18", "Active"),
            ("STU-1008", "Vikram Joshi", "Information Technology", "vikram.joshi@example.edu", "2026-08-18", "Inactive"),
        ]

        cursor.executemany(
            """
            INSERT INTO students (student_id, full_name, department, email, registration_date, status)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            sample_students,
        )

        sample_sessions = [
            ("SES-01", "CS301: Computer Vision & AI", "2026-10-20", "09:00", "10:30", "Dr. H. Vance", "Lecture on Image Feature Extraction & Face Detection"),
            ("SES-02", "CS301: Computer Vision & AI", "2026-10-22", "09:00", "10:30", "Dr. H. Vance", "Hands-on Lab on Haar Cascades and Real-time Processing"),
            ("SES-03", "IT204: Database Engineering", "2026-10-23", "11:00", "12:30", "Prof. R. Davis", "Relational Modeling, Normalization and Indexing"),
            ("SES-04", "DS401: Multimodal Learning", "2026-10-25", "14:00", "15:30", "Dr. S. Chen", "Audio Signal Processing & Feature Engineering"),
        ]

        cursor.executemany(
            """
            INSERT INTO sessions (session_id, subject, session_date, start_time, end_time, instructor_name, description)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            sample_sessions,
        )

        sample_attendance = [
            # SES-01
            ("SES-01", "STU-1001", "Present", "2026-10-20 09:02:00", "Manual", "On time"),
            ("SES-01", "STU-1002", "Present", "2026-10-20 09:01:00", "Manual", "On time"),
            ("SES-01", "STU-1003", "Late", "2026-10-20 09:16:00", "Manual", "Joined 16m late"),
            ("SES-01", "STU-1004", "Present", "2026-10-20 09:04:00", "Manual", "On time"),
            ("SES-01", "STU-1005", "Absent", "2026-10-20 09:30:00", "Manual", "Unexcused absence"),
            ("SES-01", "STU-1006", "Present", "2026-10-20 09:00:00", "Manual", "On time"),
            ("SES-01", "STU-1007", "Present", "2026-10-20 09:05:00", "Manual", "On time"),

            # SES-02
            ("SES-02", "STU-1001", "Present", "2026-10-22 09:01:00", "Face Recognition Verified", "Verified by Instructor"),
            ("SES-02", "STU-1002", "Present", "2026-10-22 09:03:00", "Face Recognition Verified", "Verified by Instructor"),
            ("SES-02", "STU-1003", "Present", "2026-10-22 09:00:00", "Manual", "On time"),
            ("SES-02", "STU-1004", "Absent", "2026-10-22 09:30:00", "Manual", "Medical reason cited"),
            ("SES-02", "STU-1005", "Present", "2026-10-22 09:02:00", "Manual", "On time"),
            ("SES-02", "STU-1006", "Late", "2026-10-22 09:12:00", "Manual", "Transit delay"),
            ("SES-02", "STU-1007", "Present", "2026-10-22 09:00:00", "Manual", "On time"),

            # SES-03
            ("SES-03", "STU-1001", "Present", "2026-10-23 11:00:00", "Manual", "On time"),
            ("SES-03", "STU-1002", "Late", "2026-10-23 11:10:00", "Manual", "Arrived after quiz start"),
            ("SES-03", "STU-1003", "Present", "2026-10-23 11:02:00", "Manual", "On time"),
            ("SES-03", "STU-1004", "Present", "2026-10-23 11:00:00", "Manual", "On time"),
            ("SES-03", "STU-1005", "Present", "2026-10-23 11:04:00", "Manual", "On time"),
            ("SES-03", "STU-1006", "Absent", "2026-10-23 11:30:00", "Manual", "No show"),
            ("SES-03", "STU-1007", "Present", "2026-10-23 11:01:00", "Manual", "On time"),

            # SES-04
            ("SES-04", "STU-1001", "Present", "2026-10-25 14:02:00", "Manual", "On time"),
            ("SES-04", "STU-1002", "Present", "2026-10-25 14:00:00", "Manual", "On time"),
            ("SES-04", "STU-1003", "Present", "2026-10-25 14:05:00", "Manual", "On time"),
            ("SES-04", "STU-1004", "Present", "2026-10-25 14:01:00", "Manual", "On time"),
            ("SES-04", "STU-1005", "Present", "2026-10-25 14:03:00", "Manual", "On time"),
            ("SES-04", "STU-1006", "Present", "2026-10-25 14:00:00", "Manual", "On time"),
            ("SES-04", "STU-1007", "Late", "2026-10-25 14:15:00", "Manual", "Late arrival"),
        ]

        cursor.executemany(
            """
            INSERT INTO attendance (session_id, student_id, status, marked_at, method, note)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            sample_attendance,
        )

        sample_events = [
            ("SES-01", "STU-1001", "Question Asked", 1.0, "2026-10-20 09:25:00", "Asked about cascade classifier scaling parameters"),
            ("SES-01", "STU-1002", "Answered Query", 1.0, "2026-10-20 09:40:00", "Answered question regarding integral images"),
            ("SES-02", "STU-1001", "Hands-on Lab", 1.5, "2026-10-22 09:50:00", "Completed Haar cascade webcam demo ahead of time"),
            ("SES-02", "STU-1005", "Group Discussion", 1.0, "2026-10-22 10:10:00", "Led discussion on lighting invariance in vision"),
            ("SES-03", "STU-1003", "Answered Query", 1.0, "2026-10-23 11:45:00", "Explained B-Tree indexing advantages"),
            ("SES-04", "STU-1002", "Presentation", 2.0, "2026-10-25 14:40:00", "Presented mini-project on audio VAD filters"),
        ]

        cursor.executemany(
            """
            INSERT INTO participation_events (session_id, student_id, event_type, weight, recorded_at, notes)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            sample_events,
        )

        return {
            "students": len(sample_students),
            "sessions": len(sample_sessions),
            "attendance": len(sample_attendance),
            "events": len(sample_events),
        }
