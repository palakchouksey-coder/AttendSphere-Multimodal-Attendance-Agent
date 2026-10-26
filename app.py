"""
AttendSphere — Multimodal Attendance & Engagement System
Main Streamlit Application
Tagline: "Smarter Attendance. Deeper Insights."
"""

from __future__ import annotations

import io
import os
from datetime import date, datetime
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Import AttendSphere Core Modules
from attendsphere.analytics import (
    calculate_session_attendance_summary,
    calculate_student_attendance_summary,
    get_attendance_trends,
    get_dashboard_summary_metrics,
    get_department_breakdown,
)
from attendsphere.attendance import (
    batch_upsert_attendance,
    get_all_attendance_records,
    get_session_attendance,
    get_student_attendance_history,
    mark_attendance,
    update_attendance_record,
)
from attendsphere.audio_analysis import (
    analyze_voice_activity,
    create_audio_analysis_chart,
    generate_synthetic_classroom_wav,
    log_audio_session_analysis,
    read_wav_audio,
)
from attendsphere.database import (
    DEFAULT_DB_PATH,
    get_connection,
    init_db,
    reset_db,
    seed_demo_data,
)
from attendsphere.engagement import (
    PARTICIPATION_EVENT_TYPES,
    calculate_student_engagement_scores,
    generate_pedagogical_suggestions,
    get_participation_events,
    record_participation_event,
)
from attendsphere.reports import (
    convert_df_to_csv,
    generate_attendance_log_df,
    generate_session_summary_df,
    generate_student_summary_df,
)
from attendsphere.sessions import (
    create_session,
    delete_session,
    get_all_sessions,
    get_session_by_id,
    update_session,
)
from attendsphere.students import (
    activate_student,
    deactivate_student,
    get_all_students,
    get_student_by_id,
    register_student,
    search_students,
    update_student,
)
from attendsphere.vision import (
    delete_student_enrollments,
    detect_faces,
    enroll_student_face,
    extract_face_chip,
    get_enrolled_roster,
    predict_face_identity,
)

# -----------------------------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION & CUSTOM THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AttendSphere — Attendance & Engagement System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply Professional Blue, White & Light-Grey Theme Styling
st.markdown(
    """
    <style>
        /* Base typography & colors */
        :root {
            --primary-blue: #1E40AF;
            --accent-blue: #2563EB;
            --light-blue: #EFF6FF;
            --border-blue: #DBEAFE;
            --text-dark: #0F172A;
            --text-muted: #64748B;
            --bg-light: #F8FAFC;
        }

        /* Metric cards */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .metric-title {
            color: #64748B;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .metric-value {
            color: #0F172A;
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .metric-subtitle {
            color: #2563EB;
            font-size: 0.8rem;
            font-weight: 500;
            margin-top: 4px;
        }

        /* Section Headings */
        .section-header {
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 8px;
            margin-bottom: 20px;
        }
        .section-title {
            color: #1E3A8A;
            font-size: 1.5rem;
            font-weight: 700;
            margin: 0;
        }
        .section-subtitle {
            color: #64748B;
            font-size: 0.95rem;
            margin-top: 2px;
        }

        /* Info & Alert Callouts */
        .callout-box {
            background-color: #EFF6FF;
            border-left: 4px solid #3B82F6;
            padding: 12px 16px;
            border-radius: 4px;
            margin: 12px 0;
            font-size: 0.9rem;
            color: #1E3A8A;
        }

        /* Status Badges */
        .badge-present {
            background-color: #DCFCE7;
            color: #15803D;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge-late {
            background-color: #FEF9C3;
            color: #854D0E;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge-absent {
            background-color: #FEE2E2;
            color: #B91C1C;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Ensure database is initialized
init_db()


# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def render_header(title: str, subtitle: str) -> None:
    """Render unified page header."""
    st.markdown(
        f"""
        <div class="section-header">
            <h1 class="section-title">{title}</h1>
            <p class="section-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(col, title: str, value: Any, subtitle: str = "") -> None:
    """Render a styled metric container inside a Streamlit column."""
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-subtitle">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION & SYSTEM BRANDING
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 **AttendSphere**")
    st.markdown(
        "<p style='color:#3B82F6; font-size:0.85rem; font-weight:600; margin-top:-10px;'>"
        "Smarter Attendance. Deeper Insights."
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    nav_selection = st.radio(
        "Navigation",
        options=[
            "1. Dashboard",
            "2. Students",
            "3. Class Sessions",
            "4. Attendance",
            "5. Face Detection",
            "6. Audio Analysis",
            "7. Engagement Insights",
            "8. Reports",
            "9. Settings and About",
        ],
        index=0,
    )

    st.divider()
    st.markdown(
        """
        <div style="font-size: 0.78rem; color: #64748B;">
            <b>System Status:</b> Operational<br>
            <b>Storage:</b> Local SQLite<br>
            <b>Vision:</b> OpenCV 4.x<br>
            <b>Audio:</b> Native Wave/VAD<br>
            <b>Privacy:</b> Consent-Enforced
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 1. DASHBOARD
# =============================================================================
if nav_selection == "1. Dashboard":
    render_header(
        "Executive Dashboard",
        "Comprehensive attendance metrics, session status, and multimodal overview.",
    )

    # Fetch live summary metrics
    metrics = get_dashboard_summary_metrics()

    # KPI Top Metric Row
    c1, c2, c3, c4 = st.columns(4)
    render_metric_card(
        c1,
        "Total Students",
        metrics["total_students"],
        f"{metrics['active_students']} Active Students",
    )
    render_metric_card(
        c2,
        "Class Sessions",
        metrics["total_sessions"],
        "Recorded in System",
    )
    render_metric_card(
        c3,
        "Attendance Rate",
        f"{metrics['weighted_rate']}%",
        f"Present: {metrics['present_count']} | Late: {metrics['late_count']}",
    )
    render_metric_card(
        c4,
        "CV Verifications",
        metrics["cv_verified_count"],
        "Biometrically Verified",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Visual Analytics & Overview Row
    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        st.subheader("📊 Attendance Trends Across Sessions")
        trends = get_attendance_trends()
        if trends:
            trend_df = pd.DataFrame(trends)
            trend_df = trend_df.rename(
                columns={
                    "session_date": "Date",
                    "present": "Present",
                    "late": "Late",
                    "absent": "Absent",
                }
            )
            trend_df = trend_df.set_index("Date")
            st.bar_chart(trend_df, color=["#10B981", "#F59E0B", "#EF4444"])
        else:
            st.info("No session attendance records available yet. Seed sample data in Settings or take attendance.")

    with col_right:
        st.subheader("🎯 Attendance Status Breakdown")
        total_m = metrics["total_marked"]
        if total_m > 0:
            pie_data = pd.DataFrame(
                {
                    "Status": ["Present", "Late", "Absent"],
                    "Count": [metrics["present_count"], metrics["late_count"], metrics["absent_count"]],
                }
            )
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            colors = ["#10B981", "#F59E0B", "#EF4444"]
            wedges, texts, autotexts = ax.pie(
                pie_data["Count"],
                labels=pie_data["Status"],
                autopct="%1.1f%%",
                startangle=140,
                colors=colors,
                wedgeprops=dict(width=0.45, edgecolor="w", linewidth=2),
            )
            for at in autotexts:
                at.set_fontsize(9)
                at.set_weight("bold")
            ax.axis("equal")
            st.pyplot(fig)
        else:
            st.info("Record attendance to view live distribution charts.")

    st.divider()

    # Department Breakdown & Recent Sessions
    c_dept, c_sess = st.columns(2)
    with c_dept:
        st.subheader("🏢 Department Participation")
        dept_data = get_department_breakdown()
        if dept_data:
            dept_df = pd.DataFrame(dept_data)[["department", "student_count", "rate"]]
            dept_df.columns = ["Department", "Students Enrolled", "Avg Attendance Rate (%)"]
            st.dataframe(dept_df, use_container_width=True, hide_index=True)
        else:
            st.write("No department data available.")

    with c_sess:
        st.subheader("📅 Recent Class Sessions")
        recent_sessions = get_all_sessions()[:5]
        if recent_sessions:
            r_df = pd.DataFrame(recent_sessions)[["session_id", "subject", "session_date", "total_marked"]]
            r_df.columns = ["Session ID", "Subject", "Date", "Roster Marked"]
            st.dataframe(r_df, use_container_width=True, hide_index=True)
        else:
            st.write("No class sessions recorded yet.")


# =============================================================================
# 2. STUDENTS
# =============================================================================
elif nav_selection == "2. Students":
    render_header(
        "Student Management",
        "Register, search, view, edit, and deactivate student records persistently.",
    )

    tab_view, tab_register, tab_edit = st.tabs(["📋 View & Search Students", "➕ Register New Student", "✏️ Edit Student"])

    # TAB 1: VIEW & SEARCH
    with tab_view:
        s_col1, s_col2 = st.columns([2, 1])
        with s_col1:
            search_query = st.text_input("🔍 Search by Student ID, Name, or Department", placeholder="e.g. STU-1001 or Diya")
        with s_col2:
            status_filter = st.selectbox("Status Filter", ["All", "Active", "Inactive"])

        filter_arg = None if status_filter == "All" else status_filter
        students = search_students(search_query, status_filter=filter_arg)

        st.caption(f"Showing **{len(students)}** student record(s)")

        if students:
            disp_df = pd.DataFrame(students)[
                ["student_id", "full_name", "department", "email", "registration_date", "status"]
            ]
            disp_df.columns = ["Student ID", "Full Name", "Department / Class", "Email", "Registered Date", "Status"]
            st.dataframe(disp_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No students match the search criteria.")

    # TAB 2: REGISTER
    with tab_register:
        st.subheader("Register a New Student")
        with st.form("register_student_form", clear_on_submit=True):
            r1, r2 = st.columns(2)
            with r1:
                new_id = st.text_input("Student ID *", placeholder="e.g. STU-1009", help="Unique identifier").strip()
                new_name = st.text_input("Full Name *", placeholder="e.g. Maya Lin").strip()
                new_dept = st.text_input("Department or Class *", placeholder="e.g. Computer Science").strip()
            with r2:
                new_email = st.text_input("Email Address (Optional)", placeholder="e.g. maya.lin@example.edu").strip()
                new_date = st.date_input("Registration Date", value=date.today())
                new_status = st.selectbox("Initial Status", ["Active", "Inactive"])

            submit_reg = st.form_submit_button("✅ Register Student", use_container_width=True)

            if submit_reg:
                ok, msg = register_student(
                    student_id=new_id,
                    full_name=new_name,
                    department=new_dept,
                    email=new_email if new_email else None,
                    registration_date=new_date.isoformat(),
                    status=new_status,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    # TAB 3: EDIT & DEACTIVATE
    with tab_edit:
        st.subheader("Edit or Deactivate Existing Student")
        all_students = get_all_students(include_inactive=True)

        if not all_students:
            st.info("No students registered yet.")
        else:
            student_options = {f"{s['student_id']} — {s['full_name']}": s["student_id"] for s in all_students}
            selected_label = st.selectbox("Select Student to Edit", list(student_options.keys()))
            selected_stu_id = student_options[selected_label]
            target_student = get_student_by_id(selected_stu_id)

            if target_student:
                with st.form("edit_student_form"):
                    e1, e2 = st.columns(2)
                    with e1:
                        st.text_input("Student ID (Read-only)", value=target_student["student_id"], disabled=True)
                        edit_name = st.text_input("Full Name *", value=target_student["full_name"])
                        edit_dept = st.text_input("Department / Class *", value=target_student["department"])
                    with e2:
                        edit_email = st.text_input("Email Address", value=target_student["email"] or "")
                        edit_status = st.selectbox(
                            "Status",
                            ["Active", "Inactive"],
                            index=0 if target_student["status"] == "Active" else 1,
                        )

                    save_changes = st.form_submit_button("💾 Save Changes", use_container_width=True)
                    if save_changes:
                        ok, msg = update_student(
                            student_id=target_student["student_id"],
                            full_name=edit_name,
                            department=edit_dept,
                            email=edit_email if edit_email else None,
                            status=edit_status,
                        )
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


# =============================================================================
# 3. CLASS SESSIONS
# =============================================================================
elif nav_selection == "3. Class Sessions":
    render_header(
        "Class Session Management",
        "Create, schedule, and review academic sessions before recording attendance.",
    )

    s_tab1, s_tab2 = st.tabs(["📅 Existing Sessions", "➕ Create New Session"])

    with s_tab1:
        sessions = get_all_sessions()
        st.caption(f"Total **{len(sessions)}** session(s) scheduled")

        if sessions:
            s_disp = pd.DataFrame(sessions)[
                ["session_id", "subject", "session_date", "start_time", "end_time", "instructor_name", "total_marked"]
            ]
            s_disp.columns = ["Session ID", "Subject", "Date", "Start Time", "End Time", "Instructor", "Roster Marked"]
            st.dataframe(s_disp, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("Manage Session Details")
            sess_select = st.selectbox(
                "Select Session to Edit or Delete",
                options=[s["session_id"] for s in sessions],
                format_func=lambda x: f"{x} - {next((s['subject'] for s in sessions if s['session_id'] == x), '')}",
            )
            curr_sess = get_session_by_id(sess_select)
            if curr_sess:
                with st.expander(f"✏️ Edit Details for {curr_sess['session_id']}"):
                    with st.form("edit_session_form"):
                        es1, es2 = st.columns(2)
                        with es1:
                            u_subj = st.text_input("Subject *", value=curr_sess["subject"])
                            u_date = st.text_input("Date (YYYY-MM-DD) *", value=curr_sess["session_date"])
                            u_start = st.text_input("Start Time *", value=curr_sess["start_time"])
                        with es2:
                            u_end = st.text_input("End Time", value=curr_sess["end_time"] or "")
                            u_inst = st.text_input("Instructor *", value=curr_sess["instructor_name"])
                            u_desc = st.text_area("Description", value=curr_sess["description"] or "")

                        if st.form_submit_button("Update Session"):
                            ok, msg = update_session(
                                session_id=curr_sess["session_id"],
                                subject=u_subj,
                                session_date=u_date,
                                start_time=u_start,
                                end_time=u_end,
                                instructor_name=u_inst,
                                description=u_desc,
                            )
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

                del_col1, del_col2 = st.columns([1, 4])
                with del_col1:
                    if st.button("🗑️ Delete Session", key="del_sess_btn", type="secondary"):
                        ok_del, del_msg = delete_session(curr_sess["session_id"])
                        if ok_del:
                            st.success(del_msg)
                            st.rerun()
                        else:
                            st.error(del_msg)
        else:
            st.info("No class sessions found. Create a new session in the tab above.")

    with s_tab2:
        st.subheader("Create a Class Session")
        with st.form("create_session_form", clear_on_submit=True):
            cs1, cs2 = st.columns(2)
            with cs1:
                sess_id_in = st.text_input("Session ID *", placeholder="e.g. SES-05").strip()
                sess_subj_in = st.text_input("Subject / Class Name *", placeholder="e.g. CS402: Deep Learning").strip()
                sess_inst_in = st.text_input("Instructor Name *", placeholder="e.g. Dr. H. Vance").strip()
            with cs2:
                sess_date_in = st.date_input("Session Date", value=date.today())
                sess_start_in = st.time_input("Start Time", value=datetime.strptime("09:00", "%H:%M").time())
                sess_end_in = st.time_input("End Time (Optional)", value=datetime.strptime("10:30", "%H:%M").time())

            sess_desc_in = st.text_area("Session Description (Optional)", placeholder="Key syllabus topics covered...")

            if st.form_submit_button("🚀 Create Session", use_container_width=True):
                ok, msg = create_session(
                    session_id=sess_id_in,
                    subject=sess_subj_in,
                    session_date=sess_date_in.isoformat(),
                    start_time=sess_start_in.strftime("%H:%M"),
                    end_time=sess_end_in.strftime("%H:%M"),
                    instructor_name=sess_inst_in,
                    description=sess_desc_in,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)


# =============================================================================
# 4. ATTENDANCE
# =============================================================================
elif nav_selection == "4. Attendance":
    render_header(
        "Attendance Management",
        "Record, verify, and correct student attendance per class session.",
    )

    sessions = get_all_sessions()
    if not sessions:
        st.warning("⚠️ No class sessions found. Please create a class session first in the 'Class Sessions' tab.")
    else:
        # Session Selector Header
        sess_map = {f"{s['session_id']} — {s['subject']} ({s['session_date']})": s["session_id"] for s in sessions}
        selected_sess_label = st.selectbox("Select Active Session", list(sess_map.keys()))
        selected_session_id = sess_map[selected_sess_label]
        sess_obj = get_session_by_id(selected_session_id)

        # Show Session Summary Metrics
        roster = get_session_attendance(selected_session_id)
        marked_records = [r for r in roster if r["attendance_status"] != "Unmarked"]
        present_cnt = sum(1 for r in marked_records if r["attendance_status"] == "Present")
        late_cnt = sum(1 for r in marked_records if r["attendance_status"] == "Late")
        absent_cnt = sum(1 for r in marked_records if r["attendance_status"] == "Absent")
        total_active_enrolled = len(roster)

        if len(marked_records) > 0:
            sess_rate = round(((present_cnt + 0.5 * late_cnt) / len(marked_records)) * 100, 1)
        else:
            sess_rate = 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        render_metric_card(m1, "Enrolled Active", total_active_enrolled, "Total Students")
        render_metric_card(m2, "Present", present_cnt, "Confirmed")
        render_metric_card(m3, "Late", late_cnt, "Half Weight")
        render_metric_card(m4, "Absent", absent_cnt, "Unexcused")
        render_metric_card(m5, "Session Rate", f"{sess_rate}%", f"{len(marked_records)} Marked")

        st.markdown("<br>", unsafe_allow_html=True)

        att_tab1, att_tab2 = st.tabs(["📝 Class Roster Attendance", "🔍 Individual Entry & Correction"])

        # TAB 1: QUICK CLASS ROSTER ATTENDANCE
        with att_tab1:
            st.subheader(f"Class Roster for Session: {selected_session_id}")
            st.caption("Review each student and select status. Use 'Save Roster Attendance' to commit all records.")

            if not roster:
                st.info("No active students found in the database. Please register students first.")
            else:
                roster_updates = []
                with st.form("roster_attendance_form"):
                    for student in roster:
                        r_col1, r_col2, r_col3 = st.columns([3, 2, 3])
                        with r_col1:
                            curr_badge = student["attendance_status"]
                            st.markdown(f"**{student['full_name']}** (`{student['student_id']}`) — *{student['department']}*")
                        with r_col2:
                            # Preselect existing status if already marked, else default Present
                            default_idx = 0
                            if curr_badge == "Late":
                                default_idx = 1
                            elif curr_badge == "Absent":
                                default_idx = 2

                            st_choice = st.radio(
                                f"Status for {student['student_id']}",
                                options=["Present", "Late", "Absent"],
                                index=default_idx,
                                horizontal=True,
                                key=f"status_{student['student_id']}",
                                label_visibility="collapsed",
                            )
                        with r_col3:
                            note_text = st.text_input(
                                f"Note for {student['student_id']}",
                                value=student["note"] or "",
                                placeholder="Optional note...",
                                key=f"note_{student['student_id']}",
                                label_visibility="collapsed",
                            )

                        roster_updates.append(
                            {
                                "student_id": student["student_id"],
                                "status": st_choice,
                                "note": note_text,
                            }
                        )
                        st.markdown("<hr style='margin:4px 0; border-color:#F1F5F9;'>", unsafe_allow_html=True)

                    save_roster = st.form_submit_button("💾 Save Entire Roster Attendance", use_container_width=True)
                    if save_roster:
                        created, updated, errors = batch_upsert_attendance(
                            session_id=selected_session_id,
                            records=roster_updates,
                            method="Manual",
                        )
                        if errors:
                            st.warning(f"Saved {created + updated} records with warnings: {'; '.join(errors)}")
                        else:
                            st.success(f"Successfully recorded attendance for {created + updated} student(s) in session {selected_session_id}!")
                        st.rerun()

        # TAB 2: INDIVIDUAL ENTRY & CORRECTION
        with att_tab2:
            st.subheader("Single Student Record Entry or Correction")
            active_students = get_all_students(include_inactive=False)
            if active_students:
                stu_choices = {f"{s['student_id']} - {s['full_name']}": s["student_id"] for s in active_students}
                target_stu_label = st.selectbox("Select Student", list(stu_choices.keys()))
                target_stu_id = stu_choices[target_stu_label]

                with st.form("single_attendance_form"):
                    f_col1, f_col2 = st.columns(2)
                    with f_col1:
                        single_status = st.selectbox("Attendance Status", ["Present", "Late", "Absent"])
                    with f_col2:
                        single_note = st.text_input("Instructor Note / Reason", placeholder="e.g. Authorized medical absence")

                    sub_btn = st.form_submit_button("Record / Update Attendance", use_container_width=True)
                    if sub_btn:
                        # Attempt mark first, if duplicate, update
                        ok, msg = mark_attendance(
                            session_id=selected_session_id,
                            student_id=target_stu_id,
                            status=single_status,
                            note=single_note,
                        )
                        if not ok and "Duplicate entry" in msg:
                            # Update existing record
                            ok_upd, msg_upd = update_attendance_record(
                                session_id=selected_session_id,
                                student_id=target_stu_id,
                                new_status=single_status,
                                note=single_note,
                            )
                            if ok_upd:
                                st.success(f"Existing record updated: {msg_upd}")
                                st.rerun()
                            else:
                                st.error(msg_upd)
                        elif ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


# =============================================================================
# 5. FACE DETECTION & OPTIONAL RECOGNITION
# =============================================================================
elif nav_selection == "5. Face Detection":
    render_header(
        "Computer Vision & Face Detection",
        "OpenCV-powered face detection with optional, consent-based biometric verification.",
    )

    cv_tab1, cv_tab2, cv_tab3, cv_tab4 = st.tabs(
        [
            "📷 Real-Time Face Detection",
            "🛡️ Consent-Based Enrollment",
            "🤖 Biometric Verification & Attendance",
            "🔒 Privacy & Biometrics Manager",
        ]
    )

    # SUB-TAB 1: DETECTION
    with cv_tab1:
        st.subheader("Face Detection with OpenCV Haar Cascades")
        st.markdown(
            """
            <div class="callout-box">
                <b>Computer Vision Pipeline:</b> Upload an image or capture from webcam. OpenCV scans the frame
                using multi-scale cascade classifiers to detect human frontal faces, drawing bounding boxes and computing detections.
            </div>
            """,
            unsafe_allow_html=True,
        )

        input_mode = st.radio("Choose Image Input Source", ["Upload Image File", "Use Webcam Camera"], horizontal=True)
        img_buffer = None

        if input_mode == "Upload Image File":
            img_buffer = st.file_uploader("Upload classroom or portrait photo (JPG, PNG)", type=["jpg", "jpeg", "png"])
        else:
            img_buffer = st.camera_input("Capture live photo from webcam")

        if img_buffer is not None:
            file_bytes = np.asarray(bytearray(img_buffer.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is not None:
                # Run OpenCV Detection
                annotated_bgr, boxes = detect_faces(image_bgr)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                d1, d2 = st.columns([3, 1])
                with d1:
                    st.image(annotated_rgb, caption=f"Detection Result: {len(boxes)} face(s) identified", use_container_width=True)
                with d2:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Faces Detected</div>
                            <div class="metric-value">{len(boxes)}</div>
                            <div class="metric-subtitle">{'Target(s) located' if boxes else 'No face detected'}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if not boxes:
                        st.warning("No frontal faces detected. Ensure adequate lighting, frontal orientation, and no occlusions.")
                    else:
                        st.success(f"Located {len(boxes)} bounding box(es) successfully.")
                        for idx, (bx, by, bw, bh) in enumerate(boxes):
                            st.text(f"Face #{idx+1}: x={bx}, y={by}, w={bw}, h={bh}")

    # SUB-TAB 2: CONSENT-BASED ENROLLMENT
    with cv_tab2:
        st.subheader("Enroll Student Face Biometric Sample")
        st.markdown(
            """
            <div class="callout-box">
                <b>Ethical & Legal Safeguards:</b> Biometric enrollment stores a local reference face sample.
                Per institutional privacy guidelines, explicit student consent is mandatory before enrolling facial data.
                Samples are stored locally in <code>data/faces/</code> and are excluded from version control.
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_students = get_all_students(include_inactive=False)
        if not active_students:
            st.info("No active students found. Register students first.")
        else:
            stu_enroll_map = {f"{s['student_id']} - {s['full_name']}": s["student_id"] for s in active_students}
            en_stu_label = st.selectbox("Select Student to Enroll", list(stu_enroll_map.keys()))
            en_stu_id = stu_enroll_map[en_stu_label]

            consent_check = st.checkbox(
                f"I confirm that student {en_stu_id} has provided explicit informed consent for local biometric verification.",
                value=False,
            )

            en_img_file = st.file_uploader("Upload Student Reference Portrait (JPG, PNG)", type=["jpg", "jpeg", "png"], key="enroll_upload")

            if st.button("Enroll Biometric Sample", disabled=not consent_check, type="primary"):
                if en_img_file is None:
                    st.error("Please select or upload an image file first.")
                else:
                    en_bytes = np.asarray(bytearray(en_img_file.read()), dtype=np.uint8)
                    en_bgr = cv2.imdecode(en_bytes, cv2.IMREAD_COLOR)

                    # Detect face in portrait
                    _, en_boxes = detect_faces(en_bgr)
                    if not en_boxes:
                        st.error("Could not detect any face in the uploaded image. Please provide a clear frontal portrait.")
                    elif len(en_boxes) > 1:
                        st.warning(f"Multiple faces ({len(en_boxes)}) detected. Enrolling the primary central face.")
                        # Pick largest bounding box
                        best_box = max(en_boxes, key=lambda b: b[2] * b[3])
                        face_chip = extract_face_chip(en_bgr, best_box)
                        ok, msg = enroll_student_face(en_stu_id, face_chip, consent_given=True)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                    else:
                        face_chip = extract_face_chip(en_bgr, en_boxes[0])
                        ok, msg = enroll_student_face(en_stu_id, face_chip, consent_given=True)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

    # SUB-TAB 3: BIOMETRIC VERIFICATION & ATTENDANCE
    with cv_tab3:
        st.subheader("Biometric Verification with Human Confirmation")
        st.markdown(
            """
            <div class="callout-box">
                <b>Human-in-the-Loop Principle:</b> Computer vision algorithms produce probabilistic candidate matches.
                AttendSphere requires an instructor to visually confirm the match before marking attendance.
            </div>
            """,
            unsafe_allow_html=True,
        )

        all_sessions = get_all_sessions()
        if not all_sessions:
            st.warning("Please create a class session first.")
        else:
            ver_sess_map = {f"{s['session_id']} - {s['subject']}": s["session_id"] for s in all_sessions}
            ver_sess_id = st.selectbox("Select Session for Biometric Attendance", list(ver_sess_map.keys()))
            target_sess = ver_sess_map[ver_sess_id]

            rec_mode = st.radio("Verification Photo Source", ["Webcam Snapshot", "Upload Photo"], horizontal=True)
            rec_buffer = None
            if rec_mode == "Webcam Snapshot":
                rec_buffer = st.camera_input("Capture student face for verification")
            else:
                rec_buffer = st.file_uploader("Upload verification photo", type=["jpg", "png", "jpeg"], key="rec_up")

            if rec_buffer is not None:
                r_bytes = np.asarray(bytearray(rec_buffer.read()), dtype=np.uint8)
                r_bgr = cv2.imdecode(r_bytes, cv2.IMREAD_COLOR)

                if r_bgr is not None:
                    _, r_boxes = detect_faces(r_bgr)
                    if not r_boxes:
                        st.error("No face detected in the verification capture. Please try again.")
                    else:
                        # Extract query face chip
                        query_chip = extract_face_chip(r_bgr, r_boxes[0])

                        # Run biometric prediction
                        prediction = predict_face_identity(query_chip, similarity_threshold=70.0)

                        vp1, vp2 = st.columns([1, 1])
                        with vp1:
                            st.image(cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB), caption="Live Verification Query", use_container_width=True)
                        with vp2:
                            if prediction["matched"]:
                                st.markdown("#### ✅ Candidate Match Found")
                                st.markdown(f"**Candidate Student:** {prediction['student_name']} (`{prediction['student_id']}`)")
                                st.markdown(f"**Biometric Confidence:** `{prediction['confidence']}%`")
                                st.markdown(f"**Normalized Distance:** `{prediction['distance']}`")

                                if prediction["sample_path"] and os.path.exists(prediction["sample_path"]):
                                    sample_img = Image.open(prediction["sample_path"])
                                    st.image(sample_img, caption="Enrolled Reference Portrait", width=140)

                                st.markdown(
                                    "<p style='color:#1E40AF; font-size:0.85rem;'>"
                                    "⚠️ Does the query face match the enrolled reference? Confirm below to mark attendance."
                                    "</p>",
                                    unsafe_allow_html=True,
                                )

                                col_c1, col_c2 = st.columns(2)
                                with col_c1:
                                    if st.button("✅ Confirm & Mark Present", type="primary", use_container_width=True):
                                        ok_m, msg_m = mark_attendance(
                                            session_id=target_sess,
                                            student_id=prediction["student_id"],
                                            status="Present",
                                            method="Face Recognition Verified",
                                            note="Biometrically verified and confirmed by instructor.",
                                        )
                                        if not ok_m and "Duplicate entry" in msg_m:
                                            # Update record
                                            ok_u, msg_u = update_attendance_record(
                                                session_id=target_sess,
                                                student_id=prediction["student_id"],
                                                new_status="Present",
                                                note="Biometrically verified and confirmed by instructor.",
                                            )
                                            st.success(f"Updated attendance: {msg_u}")
                                        elif ok_m:
                                            st.success(msg_m)
                                        else:
                                            st.error(msg_m)
                                with col_c2:
                                    if st.button("❌ Reject Match", use_container_width=True):
                                        st.warning("Match rejected by instructor. Please use manual attendance entry.")
                            else:
                                st.markdown("#### ⚠️ Identity Uncertain")
                                st.warning(prediction["message"])
                                st.info("Fallback: Use the 'Attendance' tab to manually mark the student's status.")

    # SUB-TAB 4: PRIVACY & BIOMETRIC MANAGER
    with cv_tab4:
        st.subheader("Biometric Registry & Data Subject Rights")
        st.markdown(
            """
            In compliance with student privacy rights, instructors or students can review all enrolled biometric
            samples and delete stored samples at any time.
            """
        )

        roster = get_enrolled_roster()
        if roster:
            e_df = pd.DataFrame(roster)[["student_id", "full_name", "department", "sample_filename", "enrolled_at"]]
            e_df.columns = ["Student ID", "Full Name", "Department", "Stored Sample File", "Enrollment Date"]
            st.dataframe(e_df, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("Delete Stored Biometric Data")
            del_id = st.selectbox("Select Student to Erase Biometrics", [r["student_id"] for r in roster])
            if st.button(f"🗑️ Delete All Biometric Data for {del_id}", type="secondary"):
                ok_del, del_msg = delete_student_enrollments(del_id)
                if ok_del:
                    st.success(del_msg)
                    st.rerun()
                else:
                    st.error(del_msg)
        else:
            st.info("No biometric samples currently stored in the registry.")


# =============================================================================
# 6. AUDIO ANALYSIS
# =============================================================================
elif nav_selection == "6. Audio Analysis":
    render_header(
        "Audio Activity Analysis",
        "Local acoustic signal processing to measure speaking activity ratios and classroom interaction.",
    )

    st.markdown(
        """
        <div class="callout-box">
            <b>Acoustic Telemetry Principles:</b> This module uses Short-Time Energy (STE) and Root Mean Square (RMS)
            amplitude thresholding to calculate vocal activity segments and speaking activity ratios.
            <br><b>Ethical Disclaimer:</b> This calculates physical signal characteristics only. It does NOT transcribe speech,
            does NOT identify individual speakers, and does NOT infer intelligence, emotion, or attentiveness.
        </div>
        """,
        unsafe_allow_html=True,
    )

    a_col1, a_col2 = st.columns([2, 1])
    with a_col1:
        audio_file = st.file_uploader("Upload Lecture Audio Recording (WAV format)", type=["wav"])
    with a_col2:
        st.markdown("<p style='font-size:0.85rem; font-weight:600; color:#475569;'>Need test data?</p>", unsafe_allow_html=True)
        load_synthetic = st.button("🎵 Load Sample Classroom Lecture Audio", use_container_width=True)

    wav_bytes = None
    audio_source_label = ""

    if audio_file is not None:
        wav_bytes = audio_file.read()
        audio_source_label = audio_file.name
    elif load_synthetic or "synthetic_wav" in st.session_state:
        if load_synthetic:
            st.session_state["synthetic_wav"] = generate_synthetic_classroom_wav(duration_sec=6.0)
        wav_bytes = st.session_state.get("synthetic_wav")
        audio_source_label = "Synthesized Classroom Lecture Audio (6.0s)"

    if wav_bytes is not None:
        st.audio(wav_bytes, format="audio/wav")

        try:
            samples, sr, duration, meta = read_wav_audio(wav_bytes)

            sensitivity = st.slider("VAD Threshold Sensitivity", min_value=0.10, max_value=0.60, value=0.25, step=0.05)
            results = analyze_voice_activity(samples, sr, sensitivity=sensitivity)

            # Metric Display Cards
            m1, m2, m3, m4, m5 = st.columns(5)
            render_metric_card(m1, "Duration", f"{results['duration']}s", f"{sr} Hz")
            render_metric_card(m2, "Speaking Ratio", f"{results['speaking_ratio_pct']}%", f"{results['active_speech_sec']}s active")
            render_metric_card(m3, "Quiet Ratio", f"{results['quiet_ratio_pct']}%", "Lecture / Pauses")
            render_metric_card(m4, "Speech Bursts", results["segments_count"], "Acoustic segments")
            render_metric_card(m5, "Peak Amplitude", f"{results['peak_amplitude']:.3f}", f"RMS: {results['avg_rms_energy']:.3f}")

            st.markdown("<br>", unsafe_allow_html=True)

            # Two-panel waveform and energy chart
            fig = create_audio_analysis_chart(samples, sr, results)
            st.pyplot(fig)

            # Associate with a class session
            st.divider()
            st.subheader("Log Audio Analysis to a Class Session")
            all_sess = get_all_sessions()
            if all_sess:
                log_col1, log_col2 = st.columns([3, 1])
                with log_col1:
                    sess_choices = {f"{s['session_id']} - {s['subject']}": s["session_id"] for s in all_sess}
                    chosen_sess_lbl = st.selectbox("Select Session to link audio telemetry", list(sess_choices.keys()))
                    chosen_sess_id = sess_choices[chosen_sess_lbl]
                with log_col2:
                    st.write("")
                    st.write("")
                    if st.button("💾 Save to Session Logs", use_container_width=True, type="primary"):
                        ok_log, msg_log = log_audio_session_analysis(
                            session_id=chosen_sess_id,
                            filename=audio_source_label,
                            duration=results["duration"],
                            speaking_ratio=results["speaking_ratio_pct"],
                            avg_energy=results["avg_rms_energy"],
                        )
                        if ok_log:
                            st.success(msg_log)
                        else:
                            st.error(msg_log)
            else:
                st.info("Create a session to associate this audio analysis with class records.")

        except Exception as exc:
            st.error(f"Error processing audio file: {str(exc)}")


# =============================================================================
# 7. ENGAGEMENT INSIGHTS
# =============================================================================
elif nav_selection == "7. Engagement Insights":
    render_header(
        "Engagement & Participation Insights",
        "Transparent participation indicators and AI pedagogical teaching suggestions.",
    )

    eng_tab1, eng_tab2, eng_tab3 = st.tabs(
        ["📈 Student Participation Index", "✍️ Record Participation Event", "💡 AI Teaching Suggestions"]
    )

    # TAB 1: SCORES & FORMULA
    with eng_tab1:
        st.subheader("Student Participation Composite Scores")

        st.markdown(
            """
            <div class="callout-box">
                <b>Formula Transparency & Weight Breakdown:</b>
                <br>• <b>Attendance Consistency (60%):</b> Weighted attendance percentage across all scheduled sessions.
                <br>• <b>Instructor Observations (40%):</b> Documented participation events (questions, discussion, presentations).
                <br>• <b>Fairness Guarantee:</b> Individual students are NEVER penalized for missing camera or microphone signals.
            </div>
            """,
            unsafe_allow_html=True,
        )

        scores = calculate_student_engagement_scores()
        if scores:
            s_df = pd.DataFrame(scores)[
                [
                    "student_id",
                    "full_name",
                    "department",
                    "attendance_rate",
                    "event_count",
                    "event_weights",
                    "composite_score",
                    "badge",
                ]
            ]
            s_df.columns = [
                "Student ID",
                "Full Name",
                "Department",
                "Attendance Rate (%)",
                "Events Logged",
                "Event Weights",
                "Composite Score (0-100)",
                "Participation Tier",
            ]
            st.dataframe(s_df, use_container_width=True, hide_index=True)
        else:
            st.info("No student scores available yet. Record attendance and participation events to populate scores.")

    # TAB 2: RECORD EVENT
    with eng_tab2:
        st.subheader("Log Classroom Participation Observation")
        all_sess = get_all_sessions()
        all_stu = get_all_students(include_inactive=False)

        if not all_sess or not all_stu:
            st.warning("Please ensure both class sessions and active students are registered.")
        else:
            with st.form("participation_event_form", clear_on_submit=True):
                p_c1, p_c2 = st.columns(2)
                with p_c1:
                    ev_sess_map = {f"{s['session_id']} - {s['subject']}": s["session_id"] for s in all_sess}
                    ev_sess_lbl = st.selectbox("Class Session *", list(ev_sess_map.keys()))
                    ev_sess_id = ev_sess_map[ev_sess_lbl]

                    ev_stu_map = {f"{s['student_id']} - {s['full_name']}": s["student_id"] for s in all_stu}
                    ev_stu_lbl = st.selectbox("Student *", list(ev_stu_map.keys()))
                    ev_stu_id = ev_stu_map[ev_stu_lbl]

                with p_c2:
                    ev_type = st.selectbox("Event Type *", list(PARTICIPATION_EVENT_TYPES.keys()))
                    default_weight = PARTICIPATION_EVENT_TYPES[ev_type]
                    ev_weight = st.number_input("Event Weight", min_value=0.5, max_value=5.0, value=default_weight, step=0.5)

                ev_notes = st.text_input("Observation Notes (Optional)", placeholder="e.g. Led group discussion on backpropagation")

                if st.form_submit_button("Log Participation Event", use_container_width=True, type="primary"):
                    ok_ev, msg_ev = record_participation_event(
                        session_id=ev_sess_id,
                        student_id=ev_stu_id,
                        event_type=ev_type,
                        weight=ev_weight,
                        notes=ev_notes,
                    )
                    if ok_ev:
                        st.success(msg_ev)
                        st.rerun()
                    else:
                        st.error(msg_ev)

            st.divider()
            st.subheader("Recent Participation Event Logs")
            events = get_participation_events()
            if events:
                ev_df = pd.DataFrame(events)[
                    ["session_id", "subject", "student_id", "full_name", "event_type", "weight", "recorded_at", "notes"]
                ]
                ev_df.columns = ["Session ID", "Subject", "Student ID", "Full Name", "Event Type", "Weight", "Recorded At", "Notes"]
                st.dataframe(ev_df, use_container_width=True, hide_index=True)

    # TAB 3: AI TEACHING SUGGESTIONS
    with eng_tab3:
        st.subheader("AI-Driven Assistive Teaching Suggestions")
        st.markdown(
            """
            <div class="callout-box">
                <b>Scenario 3: Assistive Pedagogical Recommendations:</b> Context-aware insights generated from
                session attendance patterns, acoustic speaking ratios, and participation equity to support instructor decision-making.
            </div>
            """,
            unsafe_allow_html=True,
        )

        all_sess = get_all_sessions()
        if all_sess:
            sess_eval_map = {f"{s['session_id']} - {s['subject']}": s["session_id"] for s in all_sess}
            eval_lbl = st.selectbox("Select Session to Analyze", list(sess_eval_map.keys()))
            eval_sess_id = sess_eval_map[eval_lbl]

            suggestions = generate_pedagogical_suggestions(eval_sess_id)
            if suggestions:
                for idx, sug in enumerate(suggestions):
                    prio_color = "#DC2626" if sug.get("priority") == "High" else "#D97706" if sug.get("priority") == "Medium" else "#2563EB"
                    st.markdown(
                        f"""
                        <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid {prio_color}; border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span style="font-weight:700; color:#0F172A; font-size:1.05rem;">{sug.get('category')}</span>
                                <span style="background-color:{prio_color}15; color:{prio_color}; font-size:0.75rem; font-weight:700; padding:2px 8px; border-radius:10px;">{sug.get('priority', 'Info')} Priority</span>
                            </div>
                            <p style="color:#475569; font-size:0.9rem; margin:8px 0 6px 0;"><b>Observation:</b> {sug.get('observation')}</p>
                            <p style="color:#1E3A8A; font-size:0.92rem; margin:0;"><b>💡 Recommended Pedagogical Action:</b> {sug.get('suggestion')}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Class dynamics are balanced. No urgent pedagogical adjustments indicated.")
        else:
            st.info("Create class sessions and record attendance to view pedagogical insights.")


# =============================================================================
# 8. REPORTS
# =============================================================================
elif nav_selection == "8. Reports":
    render_header(
        "Reports & Visual Analytics",
        "Generate student and session attendance summaries, apply multi-field filters, and export verified CSVs.",
    )

    r_tab1, r_tab2, r_tab3 = st.tabs(["📄 Detailed Attendance Log", "👤 Student-wise Summary", "🏛️ Session-wise Summary"])

    # TAB 1: DETAILED LOGS
    with r_tab1:
        st.subheader("Filtered Attendance Records")

        # Multi-field Filters
        f1, f2, f3, f4 = st.columns(4)
        sessions = get_all_sessions()
        students = get_all_students()

        with f1:
            sess_opts = ["All"] + [s["session_id"] for s in sessions]
            f_sess = st.selectbox("Filter by Session", sess_opts)
        with f2:
            stu_opts = ["All"] + [s["student_id"] for s in students]
            f_stu = st.selectbox("Filter by Student", stu_opts)
        with f3:
            f_status = st.selectbox("Filter by Status", ["All", "Present", "Late", "Absent"])
        with f4:
            f_date_from = st.date_input("Date From", value=date(2026, 1, 1))

        # Query DataFrame with filters
        log_df = generate_attendance_log_df(
            session_id=None if f_sess == "All" else f_sess,
            student_id=None if f_stu == "All" else f_stu,
            status=None if f_status == "All" else f_status,
            date_from=f_date_from.isoformat(),
        )

        st.caption(f"Showing **{len(log_df)}** matching record(s)")
        st.dataframe(log_df, use_container_width=True, hide_index=True)

        if not log_df.empty:
            csv_data = convert_df_to_csv(log_df)
            st.download_button(
                label="📥 Download Filtered Log (CSV)",
                data=csv_data,
                file_name=f"attendsphere_attendance_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
            )

    # TAB 2: STUDENT SUMMARY
    with r_tab2:
        st.subheader("Student Attendance Summary & Rates")
        stu_summary_df = generate_student_summary_df()
        st.dataframe(stu_summary_df, use_container_width=True, hide_index=True)

        if not stu_summary_df.empty:
            csv_stu = convert_df_to_csv(stu_summary_df)
            st.download_button(
                label="📥 Download Student Summary Report (CSV)",
                data=csv_stu,
                file_name=f"attendsphere_student_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
            )

    # TAB 3: SESSION SUMMARY
    with r_tab3:
        st.subheader("Session Attendance Summary & Roster Statistics")
        sess_summary_df = generate_session_summary_df()
        st.dataframe(sess_summary_df, use_container_width=True, hide_index=True)

        if not sess_summary_df.empty:
            csv_sess = convert_df_to_csv(sess_summary_df)
            st.download_button(
                label="📥 Download Session Summary Report (CSV)",
                data=csv_sess,
                file_name=f"attendsphere_session_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
            )


# =============================================================================
# 9. SETTINGS AND ABOUT
# =============================================================================
elif nav_selection == "9. Settings and About":
    render_header(
        "Settings, Diagnostics & Project Presentation",
        "System health, sample academic seed data, viva briefing notes, and privacy policies.",
    )

    set_tab1, set_tab2, set_tab3 = st.tabs(["⚙️ Database & Seed Data", "🎓 Capstone Viva & Architecture", "🔒 Privacy & Ethics"])

    # TAB 1: SEED & RESET
    with set_tab1:
        st.subheader("Demo Data & Database Management")
        st.markdown(
            """
            <div class="callout-box">
                <b>Academic Presentation Shortcut:</b> Need realistic data for a demo or viva?
                Click <b>Seed Realistic Academic Demo Data</b> to populate sample students, sessions,
                attendance, and participation events instantly!
            </div>
            """,
            unsafe_allow_html=True,
        )

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("🌱 Seed Realistic Academic Demo Data", use_container_width=True, type="primary"):
                stats = seed_demo_data()
                if stats["students"] > 0:
                    st.success(
                        f"Populated {stats['students']} students, {stats['sessions']} sessions, "
                        f"{stats['attendance']} attendance records, and {stats['events']} participation events!"
                    )
                else:
                    st.info("Database already contains records. Reset first if you want fresh demo records.")
                st.rerun()

        with b_col2:
            if st.button("⚠️ Reset Entire Database (Clear All)", use_container_width=True):
                reset_db()
                st.warning("Database has been reset to empty schema.")
                st.rerun()

        st.divider()
        st.subheader("Environment Diagnostics")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.write(f"**Database Path:** `{os.path.abspath(DEFAULT_DB_PATH)}`")
            st.write(f"**OpenCV Version:** `{cv2.__version__}`")
            st.write(f"**Pandas Version:** `{pd.__version__}`")
        with d_col2:
            st.write(f"**NumPy Version:** `{np.__version__}`")
            st.write(f"**Python Runtime:** `{os.sys.version.split()[0]}`")
            st.write(f"**Current Server Time:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")

    # TAB 2: CAPSTONE VIVA BRIEFING
    with set_tab2:
        st.subheader("Capstone Viva Presentation & Defense Guide")
        st.markdown(
            """
            ### 📌 Project Synopsis for Viva Examination
            - **Project Title:** AttendSphere — Multimodal Attendance & Engagement System
            - **Tagline:** *"Smarter Attendance. Deeper Insights."*
            - **Domain:** Educational Technology, Computer Vision, Acoustic Telemetry & Classroom Analytics.

            #### 1. Core Problem Statement
            Traditional roll-call and basic biometric punch clocks are slow, prone to buddy punching, and provide zero contextual insight into classroom pacing or learner engagement.

            #### 2. Key Architecture Pillars
            1. **Offline & Edge-First:** Zero reliance on paid cloud APIs. Uses local SQLite, OpenCV Haar cascade, and native NumPy/Wave signal processing.
            2. **Human-in-the-Loop AI:** Biometric face matching provides probabilistic candidate predictions with confidence percentages, but requires explicit human instructor confirmation.
            3. **Acoustic Interaction Telemetry:** Short-Time RMS energy thresholding measures classroom vocal activity ratios without transcribing private conversations.
            4. **Explainable Participation Metrics:** Attendance (60%) and instructor-observed events (40%) form a transparent, reproducible participation indicator.

            #### 3. Typical Viva Q&A
            - **Q: Why not mark attendance automatically from facial detection alone?**
              *A: Single-frame face detection only detects bounding boxes, not identity. Even face recognition has false positive risks under varying lighting. Requiring instructor verification preserves accuracy and accountability.*
            - **Q: How is student privacy protected?**
              *A: Biometric enrollment requires explicit student consent. Samples are saved locally in `data/faces/`, excluded from Git, and can be erased via the Privacy Manager at any time.*
            """
        )

    # TAB 3: PRIVACY & ETHICS
    with set_tab3:
        st.subheader("Institutional Ethics & Privacy Guidelines")
        st.markdown(
            """
            AttendSphere is engineered around ethical AI principles:
            1. **Informed Consent:** Biometric enrollment requires explicit confirmation.
            2. **Right to Erasure:** Students or instructors can permanently delete face samples at any time.
            3. **Fairness Guarantee:** Lack of camera or microphone access is NEVER treated as disengagement. Individual scores depend solely on attendance and instructor-entered participation observations.
            4. **Data Isolation:** All image samples, database records, and audio recordings are stored on the local filesystem and strictly excluded from Git repositories.
            """
        )
