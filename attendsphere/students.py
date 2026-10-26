"""
Student Management Module for AttendSphere
Handles student registration, lookup, updates, deactivation, and validation.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional

from attendsphere.database import db_session, init_db

EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")


def validate_student_input(
    student_id: str,
    full_name: str,
    department: str,
    email: Optional[str] = None,
    status: str = "Active",
) -> tuple[bool, str]:
    """Validate student fields before creating or updating records."""
    if not student_id or not student_id.strip():
        return False, "Student ID is required and cannot be blank."

    clean_id = student_id.strip()
    if len(clean_id) < 2 or len(clean_id) > 32:
        return False, "Student ID must be between 2 and 32 characters."

    if not full_name or not full_name.strip():
        return False, "Full Name is required and cannot be blank."

    clean_name = full_name.strip()
    if len(clean_name) < 2 or len(clean_name) > 100:
        return False, "Full Name must be between 2 and 100 characters."

    if not department or not department.strip():
        return False, "Department or Class is required."

    if email and email.strip():
        clean_email = email.strip()
        if not EMAIL_REGEX.match(clean_email):
            return False, f"Invalid email format: '{clean_email}'."

    valid_statuses = ("Active", "Inactive")
    if status not in valid_statuses:
        return False, f"Status must be one of: {', '.join(valid_statuses)}."

    return True, "Validation successful."


def register_student(
    student_id: str,
    full_name: str,
    department: str,
    email: Optional[str] = None,
    registration_date: Optional[str] = None,
    status: str = "Active",
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Register a new student in the database.
    Prevents duplicate student IDs and validates input fields.
    """
    init_db(db_path)

    clean_id = student_id.strip().upper() if student_id else ""
    clean_name = full_name.strip() if full_name else ""
    clean_dept = department.strip() if department else ""
    clean_email = email.strip() if email and email.strip() else None
    clean_date = registration_date.strip() if registration_date else date.today().isoformat()

    valid, err_msg = validate_student_input(clean_id, clean_name, clean_dept, clean_email, status)
    if not valid:
        return False, err_msg

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            # Explicit uniqueness check for user-friendly error message
            cursor.execute("SELECT id FROM students WHERE student_id = ?;", (clean_id,))
            if cursor.fetchone():
                return False, f"A student with ID '{clean_id}' already exists."

            cursor.execute(
                """
                INSERT INTO students (student_id, full_name, department, email, registration_date, status)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (clean_id, clean_name, clean_dept, clean_email, clean_date, status),
            )
            return True, f"Student '{clean_name}' ({clean_id}) registered successfully."
    except Exception as exc:
        return False, f"Database error during registration: {str(exc)}"


def get_all_students(
    include_inactive: bool = True,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve all students sorted by name."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        if include_inactive:
            cursor.execute("SELECT * FROM students ORDER BY full_name ASC;")
        else:
            cursor.execute("SELECT * FROM students WHERE status = 'Active' ORDER BY full_name ASC;")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_student_by_id(
    student_id: str,
    db_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve a single student record by student_id."""
    init_db(db_path)
    clean_id = student_id.strip().upper()
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM students WHERE student_id = ?;", (clean_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def search_students(
    query: str,
    status_filter: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Search students by ID, Name, or Department (case-insensitive substring match).
    Optionally filter by Active / Inactive status.
    """
    init_db(db_path)
    clean_query = f"%{query.strip().lower()}%" if query else "%"

    with db_session(db_path) as conn:
        cursor = conn.cursor()
        sql = """
            SELECT * FROM students
            WHERE (LOWER(student_id) LIKE ? OR LOWER(full_name) LIKE ? OR LOWER(department) LIKE ?)
        """
        params: list[Any] = [clean_query, clean_query, clean_query]

        if status_filter and status_filter in ("Active", "Inactive"):
            sql += " AND status = ?"
            params.append(status_filter)

        sql += " ORDER BY full_name ASC;"
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def update_student(
    student_id: str,
    full_name: str,
    department: str,
    email: Optional[str] = None,
    status: str = "Active",
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Update details of an existing student."""
    init_db(db_path)
    clean_id = student_id.strip().upper()
    clean_name = full_name.strip() if full_name else ""
    clean_dept = department.strip() if department else ""
    clean_email = email.strip() if email and email.strip() else None

    valid, err_msg = validate_student_input(clean_id, clean_name, clean_dept, clean_email, status)
    if not valid:
        return False, err_msg

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM students WHERE student_id = ?;", (clean_id,))
            if not cursor.fetchone():
                return False, f"Student ID '{clean_id}' not found."

            cursor.execute(
                """
                UPDATE students
                SET full_name = ?, department = ?, email = ?, status = ?
                WHERE student_id = ?;
                """,
                (clean_name, clean_dept, clean_email, status, clean_id),
            )
            return True, f"Student '{clean_name}' ({clean_id}) details updated successfully."
    except Exception as exc:
        return False, f"Database error during update: {str(exc)}"


def deactivate_student(
    student_id: str,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Set student status to Inactive."""
    init_db(db_path)
    clean_id = student_id.strip().upper()
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE students SET status = 'Inactive' WHERE student_id = ?;", (clean_id,))
            if cursor.rowcount == 0:
                return False, f"Student ID '{clean_id}' not found."
            return True, f"Student '{clean_id}' has been deactivated."
    except Exception as exc:
        return False, f"Error deactivating student: {str(exc)}"


def activate_student(
    student_id: str,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Set student status to Active."""
    init_db(db_path)
    clean_id = student_id.strip().upper()
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE students SET status = 'Active' WHERE student_id = ?;", (clean_id,))
            if cursor.rowcount == 0:
                return False, f"Student ID '{clean_id}' not found."
            return True, f"Student '{clean_id}' has been activated."
    except Exception as exc:
        return False, f"Error activating student: {str(exc)}"
