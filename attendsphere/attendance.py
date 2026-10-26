"""
Attendance Management Module for AttendSphere
Handles recording attendance, updates, duplicate checks, roster views, and history.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from attendsphere.database import db_session, init_db

VALID_STATUSES = ("Present", "Absent", "Late")


def mark_attendance(
    session_id: str,
    student_id: str,
    status: str,
    note: Optional[str] = None,
    method: str = "Manual",
    marked_at: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Record attendance for a student in a session.
    Prevents duplicate entries for the same student in the same session.
    """
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    clean_stu = student_id.strip().upper()
    clean_status = status.strip().capitalize()
    clean_note = note.strip() if note and note.strip() else None
    timestamp = marked_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if clean_status not in VALID_STATUSES:
        return False, f"Invalid status '{clean_status}'. Must be one of: {', '.join(VALID_STATUSES)}."

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()

            # Verify session exists
            cursor.execute("SELECT id FROM sessions WHERE session_id = ?;", (clean_sess,))
            if not cursor.fetchone():
                return False, f"Session ID '{clean_sess}' does not exist."

            # Verify student exists
            cursor.execute("SELECT full_name, status FROM students WHERE student_id = ?;", (clean_stu,))
            student_row = cursor.fetchone()
            if not student_row:
                return False, f"Student ID '{clean_stu}' does not exist."

            student_name = student_row["full_name"]

            # Check for existing record to prevent duplicate
            cursor.execute(
                "SELECT id, status FROM attendance WHERE session_id = ? AND student_id = ?;",
                (clean_sess, clean_stu),
            )
            existing = cursor.fetchone()
            if existing:
                return (
                    False,
                    f"Duplicate entry: Attendance already marked as '{existing['status']}' for {student_name} ({clean_stu}) in session {clean_sess}. Use update instead.",
                )

            cursor.execute(
                """
                INSERT INTO attendance (session_id, student_id, status, marked_at, method, note)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (clean_sess, clean_stu, clean_status, timestamp, method, clean_note),
            )
            return True, f"Attendance marked as '{clean_status}' for {student_name} ({clean_stu})."
    except Exception as exc:
        return False, f"Database error recording attendance: {str(exc)}"


def update_attendance_record(
    session_id: str,
    student_id: str,
    new_status: str,
    note: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Correct or update an existing attendance record."""
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    clean_stu = student_id.strip().upper()
    clean_status = new_status.strip().capitalize()
    clean_note = note.strip() if note and note.strip() else None

    if clean_status not in VALID_STATUSES:
        return False, f"Invalid status '{clean_status}'."

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM attendance WHERE session_id = ? AND student_id = ?;",
                (clean_sess, clean_stu),
            )
            if not cursor.fetchone():
                return False, f"No existing attendance record found for student '{clean_stu}' in session '{clean_sess}'."

            if clean_note is not None:
                cursor.execute(
                    """
                    UPDATE attendance
                    SET status = ?, note = ?
                    WHERE session_id = ? AND student_id = ?;
                    """,
                    (clean_status, clean_note, clean_sess, clean_stu),
                )
            else:
                cursor.execute(
                    """
                    UPDATE attendance
                    SET status = ?
                    WHERE session_id = ? AND student_id = ?;
                    """,
                    (clean_status, clean_sess, clean_stu),
                )

            return True, f"Attendance updated to '{clean_status}' for student '{clean_stu}' in session '{clean_sess}'."
    except Exception as exc:
        return False, f"Database error updating attendance: {str(exc)}"


def get_session_attendance(
    session_id: str,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Get full student roster for a session, including attendance status
    (marked status, or 'Unmarked' if not yet recorded).
    """
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.student_id,
                   s.full_name,
                   s.department,
                   s.status AS student_status,
                   COALESCE(a.status, 'Unmarked') AS attendance_status,
                   a.marked_at,
                   a.method,
                   a.note
            FROM students s
            LEFT JOIN attendance a ON s.student_id = a.student_id AND a.session_id = ?
            WHERE s.status = 'Active'
            ORDER BY s.full_name ASC;
            """,
            (clean_sess,),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_student_attendance_history(
    student_id: str,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve all historical attendance records for a single student."""
    init_db(db_path)
    clean_stu = student_id.strip().upper()
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT a.id,
                   a.session_id,
                   sess.subject,
                   sess.session_date,
                   sess.start_time,
                   a.status,
                   a.marked_at,
                   a.method,
                   a.note
            FROM attendance a
            JOIN sessions sess ON a.session_id = sess.session_id
            WHERE a.student_id = ?
            ORDER BY sess.session_date DESC, sess.start_time DESC;
            """,
            (clean_stu,),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_all_attendance_records(
    session_id: Optional[str] = None,
    student_id: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Query attendance records with flexible filtering options."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        query = """
            SELECT a.id,
                   a.session_id,
                   sess.subject,
                   sess.session_date,
                   a.student_id,
                   s.full_name,
                   s.department,
                   a.status,
                   a.marked_at,
                   a.method,
                   a.note
            FROM attendance a
            JOIN sessions sess ON a.session_id = sess.session_id
            JOIN students s ON a.student_id = s.student_id
            WHERE 1=1
        """
        params: list[Any] = []

        if session_id and session_id.strip():
            query += " AND a.session_id = ?"
            params.append(session_id.strip().upper())

        if student_id and student_id.strip():
            query += " AND a.student_id = ?"
            params.append(student_id.strip().upper())

        if status and status.strip() and status != "All":
            query += " AND a.status = ?"
            params.append(status.strip().capitalize())

        if date_from and date_from.strip():
            query += " AND sess.session_date >= ?"
            params.append(date_from.strip())

        if date_to and date_to.strip():
            query += " AND sess.session_date <= ?"
            params.append(date_to.strip())

        query += " ORDER BY sess.session_date DESC, a.marked_at DESC;"
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def batch_upsert_attendance(
    session_id: str,
    records: list[dict[str, Any]],
    method: str = "Manual",
    db_path: Optional[str] = None,
) -> tuple[int, int, list[str]]:
    """
    Save or update attendance for an entire roster in one transaction.
    Returns (created_count, updated_count, error_messages).
    """
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    created = 0
    updated = 0
    errors: list[str] = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_session(db_path) as conn:
        cursor = conn.cursor()
        for rec in records:
            stu_id = rec.get("student_id", "").strip().upper()
            st_val = rec.get("status", "Present").strip().capitalize()
            note_val = rec.get("note", "").strip() or None

            if st_val not in VALID_STATUSES:
                errors.append(f"Invalid status '{st_val}' for student {stu_id}")
                continue

            cursor.execute(
                "SELECT id FROM attendance WHERE session_id = ? AND student_id = ?;",
                (clean_sess, stu_id),
            )
            existing = cursor.fetchone()
            if existing:
                cursor.execute(
                    """
                    UPDATE attendance
                    SET status = ?, note = ?
                    WHERE session_id = ? AND student_id = ?;
                    """,
                    (st_val, note_val, clean_sess, stu_id),
                )
                updated += 1
            else:
                cursor.execute(
                    """
                    INSERT INTO attendance (session_id, student_id, status, marked_at, method, note)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (clean_sess, stu_id, st_val, timestamp, method, note_val),
                )
                created += 1

    return created, updated, errors
