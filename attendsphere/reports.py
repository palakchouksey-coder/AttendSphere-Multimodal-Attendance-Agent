"""
Reporting Module for AttendSphere
Generates filtered attendance tabular reports, summaries, and downloadable CSVs.
"""

from __future__ import annotations

import io
from typing import Any, Optional

import pandas as pd

from attendsphere.analytics import (
    calculate_session_attendance_summary,
    calculate_student_attendance_summary,
)
from attendsphere.attendance import get_all_attendance_records
from attendsphere.database import init_db


def generate_attendance_log_df(
    session_id: Optional[str] = None,
    student_id: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a Pandas DataFrame of filtered attendance logs with user-friendly headers.
    """
    init_db(db_path)
    records = get_all_attendance_records(
        session_id=session_id,
        student_id=student_id,
        status=status,
        date_from=date_from,
        date_to=date_to,
        db_path=db_path,
    )
    if not records:
        return pd.DataFrame(
            columns=[
                "Session ID",
                "Subject",
                "Session Date",
                "Student ID",
                "Student Name",
                "Department",
                "Status",
                "Timestamp",
                "Method",
                "Notes",
            ]
        )

    df = pd.DataFrame(records)
    # Rename for professional report presentation
    column_mapping = {
        "session_id": "Session ID",
        "subject": "Subject",
        "session_date": "Session Date",
        "student_id": "Student ID",
        "full_name": "Student Name",
        "department": "Department",
        "status": "Status",
        "marked_at": "Timestamp",
        "method": "Method",
        "note": "Notes",
    }
    df = df[[col for col in column_mapping.keys() if col in df.columns]]
    df = df.rename(columns=column_mapping)
    return df


def generate_student_summary_df(
    student_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate student-wise aggregated attendance summary DataFrame."""
    init_db(db_path)
    records = calculate_student_attendance_summary(student_id=student_id, db_path=db_path)
    if not records:
        return pd.DataFrame(
            columns=[
                "Student ID",
                "Full Name",
                "Department",
                "Status",
                "Sessions Recorded",
                "Present",
                "Late",
                "Absent",
                "Attendance Rate (%)",
            ]
        )

    df = pd.DataFrame(records)
    column_mapping = {
        "student_id": "Student ID",
        "full_name": "Full Name",
        "department": "Department",
        "status": "Status",
        "sessions_recorded": "Sessions Recorded",
        "present_count": "Present",
        "late_count": "Late",
        "absent_count": "Absent",
        "weighted_percentage": "Attendance Rate (%)",
    }
    df = df[[col for col in column_mapping.keys() if col in df.columns]]
    df = df.rename(columns=column_mapping)
    return df


def generate_session_summary_df(
    session_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate session-wise aggregated attendance summary DataFrame."""
    init_db(db_path)
    records = calculate_session_attendance_summary(session_id=session_id, db_path=db_path)
    if not records:
        return pd.DataFrame(
            columns=[
                "Session ID",
                "Subject",
                "Date",
                "Time",
                "Instructor",
                "Marked Roster",
                "Present",
                "Late",
                "Absent",
                "Session Rate (%)",
            ]
        )

    df = pd.DataFrame(records)
    column_mapping = {
        "session_id": "Session ID",
        "subject": "Subject",
        "session_date": "Date",
        "start_time": "Time",
        "instructor_name": "Instructor",
        "marked_count": "Marked Roster",
        "present_count": "Present",
        "late_count": "Late",
        "absent_count": "Absent",
        "attendance_rate": "Session Rate (%)",
    }
    df = df[[col for col in column_mapping.keys() if col in df.columns]]
    df = df.rename(columns=column_mapping)
    return df


def convert_df_to_csv(df: pd.DataFrame) -> str:
    """Convert DataFrame to CSV string encoded for download."""
    return df.to_csv(index=False)
