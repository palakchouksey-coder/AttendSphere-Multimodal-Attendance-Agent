"""
Analytics Engine for AttendSphere
Computes descriptive statistics, attendance rates, trends, and summary KPIs.
"""

from __future__ import annotations

from typing import Any, Optional

from attendsphere.database import db_session, init_db


def get_dashboard_summary_metrics(db_path: Optional[str] = None) -> dict[str, Any]:
    """
    Calculate high-level KPIs for the main dashboard cards.
    Formula:
      Weighted Attendance % = ((Present + 0.5 * Late) / Total Marked) * 100
    """
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        # Total registered students
        cursor.execute("SELECT COUNT(*) FROM students;")
        total_students = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM students WHERE status = 'Active';")
        active_students = cursor.fetchone()[0]

        # Total sessions
        cursor.execute("SELECT COUNT(*) FROM sessions;")
        total_sessions = cursor.fetchone()[0]

        # Attendance breakdown
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_marked,
                SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_count,
                SUM(CASE WHEN status = 'Late' THEN 1 ELSE 0 END) AS late_count,
                SUM(CASE WHEN status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
            FROM attendance;
            """
        )
        att_row = cursor.fetchone()
        total_marked = att_row["total_marked"] or 0
        present_count = att_row["present_count"] or 0
        late_count = att_row["late_count"] or 0
        absent_count = att_row["absent_count"] or 0

        # Face biometric verified count
        cursor.execute("SELECT COUNT(*) FROM attendance WHERE method LIKE '%Face%';")
        cv_verified_count = cursor.fetchone()[0]

        if total_marked > 0:
            weighted_rate = round(((present_count + (0.5 * late_count)) / total_marked) * 100, 1)
            raw_present_rate = round((present_count / total_marked) * 100, 1)
        else:
            weighted_rate = 0.0
            raw_present_rate = 0.0

        return {
            "total_students": total_students,
            "active_students": active_students,
            "total_sessions": total_sessions,
            "total_marked": total_marked,
            "present_count": present_count,
            "late_count": late_count,
            "absent_count": absent_count,
            "weighted_rate": weighted_rate,
            "raw_present_rate": raw_present_rate,
            "cv_verified_count": cv_verified_count,
        }


def calculate_student_attendance_summary(
    student_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Calculate attendance rates per student.
    Returns list of dicts with counts and calculated percentages.
    """
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        sql = """
            SELECT s.student_id,
                   s.full_name,
                   s.department,
                   s.status,
                   COUNT(a.id) AS sessions_recorded,
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_count,
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS late_count,
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
            FROM students s
            LEFT JOIN attendance a ON s.student_id = a.student_id
        """
        params: list[Any] = []

        if student_id and student_id.strip():
            sql += " WHERE s.student_id = ?"
            params.append(student_id.strip().upper())

        sql += " GROUP BY s.student_id, s.full_name, s.department, s.status ORDER BY s.full_name ASC;"
        cursor.execute(sql, params)
        rows = cursor.fetchall()

        results = []
        for row in rows:
            rec = dict(row)
            recorded = rec["sessions_recorded"] or 0
            p = rec["present_count"] or 0
            late = rec["late_count"] or 0
            ab = rec["absent_count"] or 0

            if recorded > 0:
                weighted_pct = round(((p + 0.5 * late) / recorded) * 100, 1)
                raw_pct = round((p / recorded) * 100, 1)
            else:
                weighted_pct = 0.0
                raw_pct = 0.0

            rec["weighted_percentage"] = weighted_pct
            rec["raw_percentage"] = raw_pct
            results.append(rec)

        return results


def calculate_session_attendance_summary(
    session_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Calculate session-wise attendance statistics.
    """
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM students WHERE status = 'Active';")
        total_active_students = cursor.fetchone()[0]

        sql = """
            SELECT s.session_id,
                   s.subject,
                   s.session_date,
                   s.start_time,
                   s.instructor_name,
                   COUNT(a.id) AS marked_count,
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_count,
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS late_count,
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
            FROM sessions s
            LEFT JOIN attendance a ON s.session_id = a.session_id
        """
        params: list[Any] = []

        if session_id and session_id.strip():
            sql += " WHERE s.session_id = ?"
            params.append(session_id.strip().upper())

        sql += " GROUP BY s.id ORDER BY s.session_date DESC, s.start_time DESC;"
        cursor.execute(sql, params)
        rows = cursor.fetchall()

        results = []
        for row in rows:
            rec = dict(row)
            marked = rec["marked_count"] or 0
            p = rec["present_count"] or 0
            late = rec["late_count"] or 0
            ab = rec["absent_count"] or 0

            denominator = marked if marked > 0 else total_active_students
            if denominator > 0:
                rate = round(((p + 0.5 * late) / denominator) * 100, 1)
            else:
                rate = 0.0

            rec["attendance_rate"] = rate
            rec["total_enrolled"] = total_active_students
            results.append(rec)

        return results


def get_attendance_trends(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Get aggregated attendance counts grouped by session date."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.session_date,
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present,
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS late,
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS absent
            FROM sessions s
            JOIN attendance a ON s.session_id = a.session_id
            GROUP BY s.session_date
            ORDER BY s.session_date ASC;
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_department_breakdown(db_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Calculate attendance rates aggregated by department."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT s.department,
                   COUNT(DISTINCT s.student_id) AS student_count,
                   COUNT(a.id) AS total_records,
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_count,
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS late_count,
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
            FROM students s
            LEFT JOIN attendance a ON s.student_id = a.student_id
            GROUP BY s.department
            ORDER BY s.department ASC;
            """
        )
        rows = cursor.fetchall()
        results = []
        for row in rows:
            rec = dict(row)
            tot = rec["total_records"] or 0
            p = rec["present_count"] or 0
            late = rec["late_count"] or 0
            rec["rate"] = round(((p + 0.5 * late) / tot) * 100, 1) if tot > 0 else 0.0
            results.append(rec)
        return results
