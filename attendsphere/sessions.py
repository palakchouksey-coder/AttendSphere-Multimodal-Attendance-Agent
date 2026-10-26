"""
Class Session Management Module for AttendSphere
Handles creation, listing, updating, and querying of classroom sessions.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from attendsphere.database import db_session, init_db


def validate_session_input(
    session_id: str,
    subject: str,
    session_date: str,
    start_time: str,
    instructor_name: str,
) -> tuple[bool, str]:
    """Validate session required fields."""
    if not session_id or not session_id.strip():
        return False, "Session ID is required."
    clean_id = session_id.strip()
    if len(clean_id) < 2 or len(clean_id) > 32:
        return False, "Session ID must be between 2 and 32 characters."

    if not subject or not subject.strip():
        return False, "Subject or Class Name is required."

    if not session_date or not session_date.strip():
        return False, "Session Date is required."

    if not start_time or not start_time.strip():
        return False, "Start Time is required."

    if not instructor_name or not instructor_name.strip():
        return False, "Instructor Name is required."

    return True, "Validation successful."


def create_session(
    session_id: str,
    subject: str,
    session_date: str,
    start_time: str,
    instructor_name: str,
    end_time: Optional[str] = None,
    description: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Create a new class session with duplicate ID prevention."""
    init_db(db_path)

    clean_id = session_id.strip().upper()
    clean_subj = subject.strip()
    clean_date = session_date.strip()
    clean_start = start_time.strip()
    clean_end = end_time.strip() if end_time and end_time.strip() else None
    clean_inst = instructor_name.strip()
    clean_desc = description.strip() if description and description.strip() else None

    valid, err_msg = validate_session_input(clean_id, clean_subj, clean_date, clean_start, clean_inst)
    if not valid:
        return False, err_msg

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM sessions WHERE session_id = ?;", (clean_id,))
            if cursor.fetchone():
                return False, f"A session with ID '{clean_id}' already exists."

            cursor.execute(
                """
                INSERT INTO sessions (session_id, subject, session_date, start_time, end_time, instructor_name, description)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (clean_id, clean_subj, clean_date, clean_start, clean_end, clean_inst, clean_desc),
            )
            return True, f"Session '{clean_id}' ({clean_subj}) created successfully."
    except Exception as exc:
        return False, f"Database error creating session: {str(exc)}"


def get_all_sessions(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Retrieve all sessions ordered by date descending and start time."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.*,
                   COUNT(a.id) AS total_marked,
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_count
            FROM sessions s
            LEFT JOIN attendance a ON s.session_id = a.session_id
            GROUP BY s.id
            ORDER BY s.session_date DESC, s.start_time DESC;
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_session_by_id(
    session_id: str,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve a single session by session_id."""
    init_db(db_path)
    clean_id = session_id.strip().upper()
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE session_id = ?;", (clean_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def update_session(
    session_id: str,
    subject: str,
    session_date: str,
    start_time: str,
    instructor_name: str,
    end_time: Optional[str] = None,
    description: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Update details of an existing session."""
    init_db(db_path)
    clean_id = session_id.strip().upper()
    clean_subj = subject.strip()
    clean_date = session_date.strip()
    clean_start = start_time.strip()
    clean_end = end_time.strip() if end_time and end_time.strip() else None
    clean_inst = instructor_name.strip()
    clean_desc = description.strip() if description and description.strip() else None

    valid, err_msg = validate_session_input(clean_id, clean_subj, clean_date, clean_start, clean_inst)
    if not valid:
        return False, err_msg

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM sessions WHERE session_id = ?;", (clean_id,))
            if not cursor.fetchone():
                return False, f"Session ID '{clean_id}' not found."

            cursor.execute(
                """
                UPDATE sessions
                SET subject = ?, session_date = ?, start_time = ?, end_time = ?, instructor_name = ?, description = ?
                WHERE session_id = ?;
                """,
                (clean_subj, clean_date, clean_start, clean_end, clean_inst, clean_desc, clean_id),
            )
            return True, f"Session '{clean_id}' updated successfully."
    except Exception as exc:
        return False, f"Database error updating session: {str(exc)}"


def delete_session(
    session_id: str,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Delete a session and associated records."""
    init_db(db_path)
    clean_id = session_id.strip().upper()
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE session_id = ?;", (clean_id,))
            if cursor.rowcount == 0:
                return False, f"Session '{clean_id}' not found."
            return True, f"Session '{clean_id}' and all associated attendance records deleted."
    except Exception as exc:
        return False, f"Error deleting session: {str(exc)}"
