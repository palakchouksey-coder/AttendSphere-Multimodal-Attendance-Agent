"""
Unit tests for analytics, metrics calculations, CSV report generation, and engagement formulas.
"""

import os
import tempfile
import pytest

from attendsphere.analytics import (
    calculate_session_attendance_summary,
    calculate_student_attendance_summary,
    get_dashboard_summary_metrics,
)
from attendsphere.attendance import mark_attendance
from attendsphere.database import init_db
from attendsphere.engagement import calculate_student_engagement_scores, record_participation_event
from attendsphere.reports import (
    convert_df_to_csv,
    generate_attendance_log_df,
    generate_session_summary_df,
    generate_student_summary_df,
)
from attendsphere.sessions import create_session
from attendsphere.students import register_student


@pytest.fixture
def analytics_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)

    # Register 3 students
    register_student("S-1", "Student One", "CS", db_path=path)
    register_student("S-2", "Student Two", "CS", db_path=path)
    register_student("S-3", "Student Three", "IT", db_path=path)

    # Create 2 sessions
    create_session("SES-A", "AI Basics", "2026-10-20", "10:00", "Prof. X", db_path=path)
    create_session("SES-B", "Data Mining", "2026-10-22", "10:00", "Prof. X", db_path=path)

    # Session A: S-1 Present, S-2 Late, S-3 Absent
    mark_attendance("SES-A", "S-1", "Present", db_path=path)
    mark_attendance("SES-A", "S-2", "Late", db_path=path)
    mark_attendance("SES-A", "S-3", "Absent", db_path=path)

    # Session B: S-1 Present, S-2 Present, S-3 Late
    mark_attendance("SES-B", "S-1", "Present", db_path=path)
    mark_attendance("SES-B", "S-2", "Present", db_path=path)
    mark_attendance("SES-B", "S-3", "Late", db_path=path)

    # Log participation event for S-1
    record_participation_event("SES-A", "S-1", "Question Asked", weight=1.0, db_path=path)

    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def test_dashboard_summary_metrics(analytics_db):
    metrics = get_dashboard_summary_metrics(analytics_db)
    assert metrics["total_students"] == 3
    assert metrics["total_sessions"] == 2
    assert metrics["total_marked"] == 6
    assert metrics["present_count"] == 3
    assert metrics["late_count"] == 2
    assert metrics["absent_count"] == 1

    # Weighted calculation: (3 + 0.5 * 2) / 6 = 4 / 6 = 66.7%
    assert metrics["weighted_rate"] == 66.7


def test_student_attendance_summary_calculation(analytics_db):
    summaries = calculate_student_attendance_summary(db_path=analytics_db)
    assert len(summaries) == 3

    s1 = next(s for s in summaries if s["student_id"] == "S-1")
    # S-1: 2 present out of 2 = 100%
    assert s1["present_count"] == 2
    assert s1["weighted_percentage"] == 100.0

    s2 = next(s for s in summaries if s["student_id"] == "S-2")
    # S-2: 1 present, 1 late out of 2 = (1 + 0.5) / 2 = 75.0%
    assert s2["present_count"] == 1
    assert s2["late_count"] == 1
    assert s2["weighted_percentage"] == 75.0

    s3 = next(s for s in summaries if s["student_id"] == "S-3")
    # S-3: 0 present, 1 late, 1 absent = 0.5 / 2 = 25.0%
    assert s3["absent_count"] == 1
    assert s3["late_count"] == 1
    assert s3["weighted_percentage"] == 25.0


def test_session_attendance_summary(analytics_db):
    summaries = calculate_session_attendance_summary(db_path=analytics_db)
    assert len(summaries) == 2

    ses_a = next(s for s in summaries if s["session_id"] == "SES-A")
    # SES-A: 1 Present, 1 Late, 1 Absent = (1 + 0.5) / 3 = 50.0%
    assert ses_a["attendance_rate"] == 50.0


def test_engagement_scores(analytics_db):
    scores = calculate_student_engagement_scores(db_path=analytics_db)
    assert len(scores) == 3

    s1 = next(s for s in scores if s["student_id"] == "S-1")
    assert s1["attendance_rate"] == 100.0
    assert s1["event_count"] == 1
    # Check composite score is positive and bounded [0, 100]
    assert 0 <= s1["composite_score"] <= 100


def test_reports_df_and_csv_generation(analytics_db):
    log_df = generate_attendance_log_df(db_path=analytics_db)
    assert len(log_df) == 6
    assert "Student ID" in log_df.columns
    assert "Status" in log_df.columns

    csv_text = convert_df_to_csv(log_df)
    assert "Student One" in csv_text
    assert "SES-A" in csv_text

    stu_df = generate_student_summary_df(db_path=analytics_db)
    assert len(stu_df) == 3

    sess_df = generate_session_summary_df(db_path=analytics_db)
    assert len(sess_df) == 2
