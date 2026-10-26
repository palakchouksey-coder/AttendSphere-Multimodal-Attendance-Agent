# AttendSphere — Multimodal Attendance & Engagement System

> **Tagline:** *Smarter Attendance. Deeper Insights.*  
> **Domain:** Educational Technology, Computer Vision, Acoustic Telemetry & Classroom Analytics  
> **License:** MIT License  
> **Repository:** [https://github.com/palakchouksey-coder/AttendSphere-Multimodal-Attendance-Agent.git](https://github.com/palakchouksey-coder/AttendSphere-Multimodal-Attendance-Agent.git)

---

## 1. Executive Summary & Capstone Presentation Viva Guide

### 1.1 Project Overview
**AttendSphere** is an original, offline-first, multimodal classroom intelligence and attendance management platform. It combines persistent relational student and session tracking with computer vision (OpenCV face detection and consent-based biometric verification), local acoustic telemetry (Short-Time RMS energy thresholding for classroom vocal dynamics), and transparent, explainable participation analytics.

### 1.2 Problem Statement
Traditional classroom management approaches face several critical shortcomings:
1. **Manual Roll Calls:** Consume 10–15% of instructional lecture time and are vulnerable to proxy attendance ("buddy punching").
2. **Black-Box Biometric Systems:** Often violate student privacy by silently uploading unencrypted facial data to proprietary third-party clouds.
3. **Absence of Pedagogical Context:** Mere physical presence provides zero insight into learner engagement, pacing difficulties, or discussion participation patterns.

### 1.3 Key Architectural Pillars
- **Zero Cloud Dependence:** Operates 100% locally on standard PC hardware. No paid APIs, cloud subscriptions, or external network access required.
- **Human-in-the-Loop Biometrics:** Facial recognition produces candidate predictions with transparent confidence percentages, but strictly requires instructor confirmation before committing an attendance record.
- **Privacy by Design:** Biometric enrollment requires explicit student consent. Facial vectors and audio samples are stored exclusively in local folders, isolated from version control, and support permanent deletion on demand.
- **Acoustic Interaction Telemetry:** Measures vocal activity density without transcribing conversations or recording sensitive student speech.
- **Assistive AI Decision-Support:** Synthesizes attendance punctuality, participation distribution, and acoustic pacing to deliver context-aware pedagogical recommendations.

---

## 2. System Architecture

```
+-------------------------------------------------------------------------+
|                           AttendSphere UI Layer                         |
|      (Streamlit Reactive Dashboard, Responsive Blue/Light-Grey Theme)   |
+--------------------+-------------------+--------------------+-----------+
                     |                   |                    |
        +------------v----+       +------v--------+    +------v--------+
        | Student/Session |       | Computer      |    | Audio Activity|
        | Management      |       | Vision Engine |    | Engine (VAD)  |
        | & Attendance    |       | (OpenCV Haar) |    | (Wave/RMS)    |
        +------------+----+       +------+--------+    +------+--------+
                     |                   |                    |
+--------------------v-------------------v--------------------v-----------+
|                          Analytics & Insights Engine                    |
|  - Attendance Rate Calculation: ((Present + 0.5 * Late) / Total) * 100  |
|  - Participation Composite Index: 60% Attendance + 40% Observations     |
|  - Context-Aware Assistive Pedagogical Recommendations                  |
+------------------------------------+------------------------------------+
                                     |
+------------------------------------v------------------------------------+
|                         Persistence Layer                               |
|        SQLite Relational Database (PRAGMA foreign_keys = ON)            |
|        Local Biometric Sample Store (data/faces/)                       |
|        Local Audio Recording Store (data/audio/)                        |
+-------------------------------------------------------------------------+
```

---

## 3. Technology Stack

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.8+ (tested on Python 3.13) | Standard in Data Science, AI, and Capstone research |
| **Frontend & UI** | Streamlit | Modern, interactive, rapid dashboard development |
| **Database** | SQLite3 | Zero-configuration, ACID compliant, embedded local database |
| **Computer Vision** | OpenCV 4.x (`opencv-python`) | High-performance Haar cascades, CLAHE illumination correction |
| **Signal Processing**| Native `wave` + `numpy` | Deterministic, zero-C++-dependency audio energy analysis |
| **Data Analysis** | Pandas | Tabular data manipulation, aggregation, and CSV export |
| **Visualization** | Matplotlib & Streamlit Charts | High-resolution waveform and distribution plotting |
| **Automated Tests** | Pytest | Isolated unit test suite for business logic verification |
| **Version Control** | Git & GitHub | Professional code lifecycle and repository tracking |

---

## 4. Key Modules & Features

### 4.1 Student Management (`attendsphere/students.py`)
- Register new students with unique alphanumeric IDs, full names, departments, optional emails, and registration dates.
- Input validation prevents blank fields, invalid emails, and duplicate student IDs.
- Search and filter students by partial name, ID substring, or department.
- Edit student records and activate/deactivate student status.

### 4.2 Class Session Management (`attendsphere/sessions.py`)
- Schedule and manage classroom lectures with unique session IDs, subjects, dates, start/end times, and instructor names.
- Tracks session rosters and links attendance records via foreign keys with cascade safety.

### 4.3 Attendance Operations (`attendsphere/attendance.py`)
- Record attendance with 3 standard statuses: `Present`, `Late`, or `Absent`.
- Prevents accidental duplicate entries for the same student in the same session.
- Quick Class Roster mode enables 1-click batch marking of entire classes.
- Historical attendance records with authorization to correct mistakes and add instructor notes.

### 4.4 Computer Vision & Biometric Verification (`attendsphere/vision.py`)
- **Haar Cascade Face Detection:** Automatically identifies frontal faces from image uploads or live webcam capture, rendering bounding boxes and face counts.
- **Illumination Invariance:** Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) on extracted 128x128 face chips.
- **Informed Biometric Consent:** Enrolls reference portraits locally only when consent is checked.
- **Biometric Matching:** Computes spatial feature descriptors and normalized cosine similarity to identify candidates.
- **Human-in-the-Loop:** Displays query face side-by-side with reference portrait and confidence score. Requires instructor confirmation button before marking attendance.
- **Right to Erasure:** Instructor can permanently delete face samples at any time.

### 4.5 Audio Activity Analysis (`attendsphere/audio_analysis.py`)
- Reads standard WAV files (8, 16, 24, 32-bit PCM; mono or downmixed stereo).
- Computes Short-Time RMS energy over 30ms sliding windows with 10ms hops.
- Adaptive Voice Activity Detection (VAD) estimates background noise floor and dynamic energy threshold.
- Calculates total audio duration, peak amplitude, active speech duration, speaking activity ratio (%), and quiet/lecture ratio (%).
- Visualizes 2-panel chart: Normalized Time-Domain Waveform + RMS Energy with shaded speech bursts.
- Built-in synthetic classroom audio generator for immediate testing without external files.

### 4.6 Engagement Insights & Pedagogical Suggestions (`attendsphere/engagement.py`)
- **Transparent Participation Index:**
  $$\text{Composite Score} = (0.60 \times \text{AttendanceRate}) + (0.40 \times \text{ObservationScore})$$
- Missing camera or microphone access is NEVER treated as disengagement. Individual scores depend solely on attendance and instructor-entered participation observations.
- Observation logger supports questions asked, discussion contributions, presentations, and lab work.
- **AI-Driven Teaching Suggestions:** Rule-based decision-support engine recommends pacing tweaks, interactive warm-ups, or cold-calling interventions based on attendance and acoustic data.

### 4.7 Reports & Visual Analytics (`attendsphere/reports.py`)
- Filtered attendance logs by student, session, date range, and status.
- Student-wise attendance summary and rates.
- Session-wise attendance summary and rates.
- One-click CSV download buttons.

---

## 5. Folder Structure

```
AttendSphere-Multimodal-Attendance-Agent/
├── app.py                      # Main Streamlit Dashboard Application
├── requirements.txt            # Python Dependencies
├── README.md                   # Comprehensive System Documentation
├── .gitignore                  # GitHub Exclusion Rules (Private data/cache)
├── .env.example                # Configuration Blueprint
├── .streamlit/
│   └── config.toml             # Headless Streamlit Server Settings
├── attendsphere/               # Modular Application Package
│   ├── __init__.py             # Package Initialization
│   ├── database.py             # SQLite Connection & Schema Management
│   ├── students.py             # Student CRUD & Input Validation
│   ├── sessions.py             # Class Session Scheduling
│   ├── attendance.py           # Attendance Tracking & Roster Operations
│   ├── vision.py               # OpenCV Face Detection & Biometrics
│   ├── audio_analysis.py       # Acoustic Telemetry & VAD Signal Processing
│   ├── engagement.py           # Participation Index & AI Teaching Suggestions
│   ├── analytics.py            # Descriptive KPIs & Attendance Trends
│   └── reports.py              # Filtered Tabular Reports & CSV Exporters
├── tests/                      # Automated Unit Test Suite (28 Tests)
│   ├── test_database.py        # Database Schema & Seed Verification
│   ├── test_students.py        # Student Registration & Validation Tests
│   ├── test_sessions.py        # Session Management Tests
│   ├── test_attendance.py      # Attendance Recording & Duplicate Checks
│   ├── test_analytics.py       # Metrics, Formulas & CSV Exporter Tests
│   ├── test_vision.py          # Vision & Biometric Pipeline Tests
│   └── test_audio.py           # Acoustic Signal Processing & VAD Tests
├── data/                       # Local Storage (Excluded from Git)
│   ├── .gitkeep
│   ├── faces/                  # Enrolled Student Reference Portraits
│   ├── audio/                  # Session Audio Logs
│   └── reports/                # Local Report Exports
└── assets/                     # Static UI Assets
    └── .gitkeep
```

---

## 6. Installation & Quick Start

### 6.1 Prerequisites
- Windows 10/11, macOS, or Linux
- Python 3.8+ (Python 3.10 to 3.13 supported)
- Git (latest version)

### 6.2 Clone Repository
```bash
git clone https://github.com/palakchouksey-coder/AttendSphere-Multimodal-Attendance-Agent.git
cd AttendSphere-Multimodal-Attendance-Agent
```

### 6.3 Set Up Python Virtual Environment (Recommended)
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 6.4 Install Dependencies
```bash
pip install -r requirements.txt
```

### 6.5 Run Automated Tests
Verify all 28 automated test cases across database, computer vision, audio, and analytics:
```bash
pytest tests/
```

### 6.6 Launch AttendSphere Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 7. Step-by-Step Usage Guide

1. **Populate Demo Data (Optional for Evaluation):**
   - Navigate to **"9. Settings and About"** in the sidebar.
   - Click **"Seed Realistic Academic Demo Data"**. This instantly sets up 8 students, 4 sessions, 28 attendance records, and 6 participation events.
2. **Review Dashboard:**
   - Go to **"1. Dashboard"** to see live KPIs, attendance trends, status donuts, and department breakdowns.
3. **Manage Students:**
   - Go to **"2. Students"** to register new students, edit existing information, or toggle active/inactive status.
4. **Create a Class Session:**
   - Go to **"3. Class Sessions"** to add a lecture schedule.
5. **Mark Attendance:**
   - Go to **"4. Attendance"**, choose your active session, and use the **Class Roster** view to toggle Present/Late/Absent with optional notes.
6. **Test Computer Vision:**
   - Go to **"5. Face Detection"**.
   - Under *Real-Time Face Detection*, upload any image or snap a webcam photo to see Haar cascade bounding boxes.
   - Under *Consent-Based Enrollment*, check the informed consent box and enroll a student's photo.
   - Under *Biometric Verification*, upload or snap a photo to verify the student and confirm attendance with one click.
7. **Analyze Classroom Audio:**
   - Go to **"6. Audio Analysis"**.
   - Click **"Load Sample Classroom Lecture Audio"** to synthesize a 6-second classroom audio sample, or upload your own `.wav` file.
   - Review the waveform and RMS energy chart with active speaking burst overlays.
8. **View Engagement Insights & Suggestions:**
   - Go to **"7. Engagement Insights"** to view transparent composite scores and review context-aware AI teaching suggestions.
9. **Export Reports:**
   - Go to **"8. Reports"** to apply multi-field filters and download clean CSV reports.

---

## 8. Ethical & Privacy Protections

| Ethical Dimension | AttendSphere Implementation |
| :--- | :--- |
| **Informed Consent** | Biometric enrollment requires explicit checkbox acknowledgment before saving any facial chip. |
| **Data Locality** | All image samples and audio telemetry remain on the user's local disk; no external cloud transmission. |
| **Right to Erasure** | Dedicated Privacy Manager allows instant, permanent deletion of enrolled facial samples. |
| **Zero Emotion/Behavioral Profiling**| Strictly avoids pseudo-scientific inferences (e.g., emotion detection, lie detection, or attentiveness ranking from facial/voice cues). |
| **Hardware Equality** | Missing webcams or microphones do not penalize a student's attendance or engagement score. |

---

## 9. Limitations & Future Roadmap

### Current Limitations
- **Lighting Sensitivity:** Haar cascades perform best in standard frontal illumination and may have reduced accuracy under extreme backlight or severe tilt angles.
- **Audio Format:** Acoustic module natively parses uncompressed WAV formats; compressed MP3/AAC files require conversion to WAV.

### Future Roadmap
- Integration with institutional Learning Management Systems (LMS) via LTI standard (Canvas, Moodle, Blackboard).
- Mobile responsive progressive web app (PWA) client for on-the-go instructor attendance logging.
- Support for on-device lightweight edge neural models (YuNet and SFace ONNX) for enhanced multi-angle face detection.

---

## 10. Author & Capstone Credits
- **Project Name:** AttendSphere — Multimodal Attendance & Engagement System
- **Developer:** Palak Chouksey
- **Capstone Track:** Generative AI & Multimodal Intelligence
