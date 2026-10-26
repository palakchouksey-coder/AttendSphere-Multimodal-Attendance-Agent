"""
Engagement & Participation Insights Module for AttendSphere
Provides transparent, rule-based participation metrics, event logging,
session dynamics analysis, and assistive pedagogical recommendations.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from attendsphere.analytics import calculate_student_attendance_summary
from attendsphere.database import db_session, init_db

# Standard participation event types with pedagogical weights
PARTICIPATION_EVENT_TYPES: dict[str, float] = {
    "Question Asked": 1.0,
    "Answered Query": 1.0,
    "Group Discussion Leader": 1.5,
    "Presentation / Demo": 2.0,
    "Hands-on Lab Exercise": 1.5,
    "Peer Assistance": 1.0,
}


def record_participation_event(
    session_id: str,
    student_id: str,
    event_type: str,
    weight: Optional[float] = None,
    notes: Optional[str] = None,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Log an instructor-observed participation event for a student in a session.
    """
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    clean_stu = student_id.strip().upper()
    clean_type = event_type.strip()
    clean_notes = notes.strip() if notes and notes.strip() else None

    event_weight = weight if weight is not None else PARTICIPATION_EVENT_TYPES.get(clean_type, 1.0)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            # Verify session and student
            cursor.execute("SELECT id FROM sessions WHERE session_id = ?;", (clean_sess,))
            if not cursor.fetchone():
                return False, f"Session '{clean_sess}' does not exist."

            cursor.execute("SELECT full_name FROM students WHERE student_id = ?;", (clean_stu,))
            stu_row = cursor.fetchone()
            if not stu_row:
                return False, f"Student '{clean_stu}' does not exist."
            student_name = stu_row["full_name"]

            cursor.execute(
                """
                INSERT INTO participation_events (session_id, student_id, event_type, weight, recorded_at, notes)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (clean_sess, clean_stu, clean_type, event_weight, now_str, clean_notes),
            )
            return True, f"Logged '{clean_type}' (weight: {event_weight}) for {student_name} ({clean_stu})."
    except Exception as exc:
        return False, f"Database error logging event: {str(exc)}"


def get_participation_events(
    session_id: Optional[str] = None,
    student_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve logged participation events with student and session details."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        query = """
            SELECT pe.id,
                   pe.session_id,
                   sess.subject,
                   sess.session_date,
                   pe.student_id,
                   s.full_name,
                   s.department,
                   pe.event_type,
                   pe.weight,
                   pe.recorded_at,
                   pe.notes
            FROM participation_events pe
            JOIN sessions sess ON pe.session_id = sess.session_id
            JOIN students s ON pe.student_id = s.student_id
            WHERE 1=1
        """
        params: list[Any] = []

        if session_id and session_id.strip():
            query += " AND pe.session_id = ?"
            params.append(session_id.strip().upper())

        if student_id and student_id.strip():
            query += " AND pe.student_id = ?"
            params.append(student_id.strip().upper())

        query += " ORDER BY pe.recorded_at DESC;"
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def calculate_student_engagement_scores(
    db_path: Optional[str] = None,
    weight_attendance: float = 0.60,
    weight_participation: float = 0.40,
    target_events_per_student: float = 4.0,
) -> list[dict[str, Any]]:
    """
    Calculate transparent, explainable approximate participation indicators.

    FORMULA:
      Attendance Component (60%):
        Weighted Attendance Rate % = ((Present + 0.5 * Late) / Total Sessions) * 100
      Participation Component (40%):
        Observation Score % = min(100, (Cumulative Event Weights / Target Expected) * 100)
      Composite Indicator:
        Composite Score = (weight_attendance * AttendanceRate) + (weight_participation * ObservationScore)

    FAIRNESS GUARANTEE:
      Missing audio or camera data does NOT penalize individual students.
      This metric reflects documented attendance consistency and instructor observations only.
    """
    init_db(db_path)
    attendance_summaries = calculate_student_attendance_summary(db_path=db_path)

    # Fetch total participation event weights per student
    with db_session(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT student_id,
                   COUNT(id) AS event_count,
                   SUM(weight) AS total_weight
            FROM participation_events
            GROUP BY student_id;
            """
        )
        event_map = {row["student_id"]: (row["event_count"], row["total_weight"] or 0.0) for row in cursor.fetchall()}

    results = []
    for stu in attendance_summaries:
        s_id = stu["student_id"]
        ev_count, ev_weight = event_map.get(s_id, (0, 0.0))

        att_score = stu["weighted_percentage"]
        part_score = min(100.0, (ev_weight / target_events_per_student) * 100.0) if target_events_per_student > 0 else 0.0

        composite_score = round((weight_attendance * att_score) + (weight_participation * part_score), 1)

        # Categorize into descriptive qualitative band
        if composite_score >= 80.0:
            level = "High"
            badge = "🟢 High"
        elif composite_score >= 60.0:
            level = "Moderate"
            badge = "🟡 Moderate"
        else:
            level = "Needs Attention"
            badge = "🔴 Needs Attention"

        results.append(
            {
                "student_id": s_id,
                "full_name": stu["full_name"],
                "department": stu["department"],
                "status": stu["status"],
                "attendance_rate": att_score,
                "event_count": ev_count,
                "event_weights": round(ev_weight, 1),
                "participation_subscore": round(part_score, 1),
                "composite_score": composite_score,
                "engagement_level": level,
                "badge": badge,
            }
        )

    # Sort descending by composite score
    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return results


def generate_pedagogical_suggestions(
    session_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, str]]:
    """
    AI Pedagogical Decision-Support Engine.
    Generates rule-based, context-aware teaching suggestions based on:
    - Session attendance rates
    - Audio activity level (if logged)
    - Participation event distribution
    - Punctuality patterns
    """
    init_db(db_path)
    suggestions: list[dict[str, str]] = []

    with db_session(db_path) as conn:
        cursor = conn.cursor()

        # Check latest or specified session
        if session_id:
            cursor.execute("SELECT * FROM sessions WHERE session_id = ?;", (session_id.strip().upper(),))
        else:
            cursor.execute("SELECT * FROM sessions ORDER BY session_date DESC, start_time DESC LIMIT 1;")
        session = cursor.fetchone()

        if not session:
            return [
                {
                    "category": "Getting Started",
                    "priority": "Info",
                    "observation": "No class sessions recorded yet.",
                    "suggestion": "Create your first class session and record attendance to activate personalized pedagogical recommendations.",
                }
            ]

        sess_id = session["session_id"]
        sess_subj = session["subject"]

        # 1. Attendance Analysis for this session
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_marked,
                SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_count,
                SUM(CASE WHEN status = 'Late' THEN 1 ELSE 0 END) AS late_count,
                SUM(CASE WHEN status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
            FROM attendance
            WHERE session_id = ?;
            """,
            (sess_id,),
        )
        att = cursor.fetchone()
        total_m = att["total_marked"] or 0
        pres_c = att["present_count"] or 0
        late_c = att["late_count"] or 0
        abs_c = att["absent_count"] or 0

        if total_m > 0:
            att_rate = ((pres_c + 0.5 * late_c) / total_m) * 100.0
            late_rate = (late_c / total_m) * 100.0

            if att_rate < 70.0:
                suggestions.append(
                    {
                        "category": "Attendance Alert",
                        "priority": "High",
                        "observation": f"Attendance for '{sess_subj}' ({sess_id}) was {att_rate:.1f}%, which is below the 70% threshold ({abs_c} absent).",
                        "suggestion": "Send automated class notes or follow up with absent learners to review difficult topics. Consider surveying learners about scheduling or transport constraints.",
                    }
                )

            if late_rate >= 20.0:
                suggestions.append(
                    {
                        "category": "Punctuality & Pacing",
                        "priority": "Medium",
                        "observation": f"{late_rate:.1f}% of attendees joined late ({late_c} students).",
                        "suggestion": "Implement a 5-minute low-stakes 'bell ringer' warm-up question or recap quiz at the beginning of the class to incentivize punctual arrival.",
                    }
                )

        # 2. Audio Activity Analysis (if available for session)
        cursor.execute("SELECT * FROM audio_logs WHERE session_id = ? ORDER BY id DESC LIMIT 1;", (sess_id,))
        audio_log = cursor.fetchone()
        if audio_log:
            spk_ratio = audio_log["speaking_ratio"]
            if spk_ratio < 15.0:
                suggestions.append(
                    {
                        "category": "Classroom Dynamics & Interaction",
                        "priority": "High",
                        "observation": f"Measured acoustic speaking activity ratio was low ({spk_ratio:.1f}% of session duration).",
                        "suggestion": "Incorporate structured interactive techniques such as Think-Pair-Share, active polling, or 2-minute peer breakout discussions to foster verbal participation.",
                    }
                )
            elif spk_ratio > 75.0:
                suggestions.append(
                    {
                        "category": "Curriculum Pacing",
                        "priority": "Medium",
                        "observation": f"High acoustic vocal density observed ({spk_ratio:.1f}% speaking ratio).",
                        "suggestion": "Excellent verbal interaction! Ensure students have quiet reflective time to synthesize notes and confirm that all required syllabus objectives were met.",
                    }
                )
        else:
            suggestions.append(
                {
                    "category": "Multimodal Acoustic Telemetry",
                    "priority": "Low",
                    "observation": f"No audio session log associated with '{sess_id}'.",
                    "suggestion": "Upload a lecture audio recording in the 'Audio Analysis' tab to evaluate speaking versus quiet pacing dynamics.",
                }
            )

        # 3. Participation Event Distribution
        cursor.execute(
            """
            SELECT student_id, COUNT(id) AS events
            FROM participation_events
            WHERE session_id = ?
            GROUP BY student_id;
            """,
            (sess_id,),
        )
        part_rows = cursor.fetchall()
        if total_m > 0 and len(part_rows) < max(1, int(total_m * 0.25)):
            suggestions.append(
                {
                    "category": "Participation Equity",
                    "priority": "Medium",
                    "observation": f"Observations were recorded for only {len(part_rows)} out of {total_m} attendees.",
                    "suggestion": "Use structured round-robin cold-calling or anonymous digital questions to encourage participation from quieter students.",
                }
            )

    return suggestions
