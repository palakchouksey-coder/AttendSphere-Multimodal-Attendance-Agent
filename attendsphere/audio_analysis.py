"""
Audio Activity Analysis Module for AttendSphere
Analyzes local WAV audio recordings to measure signal amplitude, Short-Time Energy (STE),
and approximate voice activity segments using adaptive thresholding.
"""

from __future__ import annotations

import io
import math
import os
import struct
import wave
from datetime import datetime
from typing import Any, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from attendsphere.database import db_session, init_db

DEFAULT_AUDIO_DIR = os.path.join("data", "audio")


def read_wav_audio(
    file_source: Union[str, bytes, io.BytesIO],
) -> tuple[np.ndarray, int, float, dict[str, Any]]:
    """
    Read WAV audio file or byte buffer.
    Returns:
      samples: Normalized mono audio float32 array in [-1.0, 1.0].
      sample_rate: Audio sampling frequency in Hz.
      duration_sec: Duration in seconds.
      metadata: Technical properties (channels, bit depth, frames).
    """
    if isinstance(file_source, bytes):
        wav_io = io.BytesIO(file_source)
    elif isinstance(file_source, str):
        wav_io = open(file_source, "rb")
    else:
        wav_io = file_source

    with wave.open(wav_io, "rb") as wf:
        num_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        num_frames = wf.getnframes()
        raw_bytes = wf.readframes(num_frames)

    if isinstance(file_source, str):
        wav_io.close()

    duration_sec = num_frames / float(sample_rate) if sample_rate > 0 else 0.0

    # Parse PCM bytes based on bit width
    if sample_width == 1:
        # 8-bit unsigned PCM
        data = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        # 16-bit signed PCM
        data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
        data = data / 32768.0
    elif sample_width == 3:
        # 24-bit signed PCM
        n_samples = len(raw_bytes) // 3
        data = np.zeros(n_samples, dtype=np.float32)
        for i in range(n_samples):
            sub = raw_bytes[i * 3 : (i + 1) * 3]
            # Convert 3 bytes little endian signed int
            val = int.from_bytes(sub, byteorder="little", signed=True)
            data[i] = val / 8388608.0
    elif sample_width == 4:
        # 32-bit signed PCM
        data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32)
        data = data / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes ({sample_width*8} bits)")

    # Downmix stereo/multichannel to mono
    if num_channels > 1:
        data = data.reshape(-1, num_channels)
        data = np.mean(data, axis=1)

    metadata = {
        "channels": num_channels,
        "sample_width_bytes": sample_width,
        "bits_per_sample": sample_width * 8,
        "sample_rate": sample_rate,
        "total_frames": num_frames,
        "duration_seconds": round(duration_sec, 2),
    }

    return data, sample_rate, duration_sec, metadata


def compute_rms_energy_profile(
    samples: np.ndarray,
    sample_rate: int,
    frame_size_ms: float = 30.0,
    hop_size_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate Short-Time RMS energy over sliding analysis windows.
    Returns:
      time_axis: Time centers of each window in seconds.
      rms_profile: RMS energy values per frame.
    """
    if len(samples) == 0:
        return np.array([]), np.array([])

    frame_len = int((frame_size_ms / 1000.0) * sample_rate)
    hop_len = int((hop_size_ms / 1000.0) * sample_rate)
    frame_len = max(frame_len, 16)
    hop_len = max(hop_len, 8)

    num_frames = max(1, (len(samples) - frame_len) // hop_len + 1)
    time_axis = np.zeros(num_frames, dtype=np.float32)
    rms_profile = np.zeros(num_frames, dtype=np.float32)

    for i in range(num_frames):
        start = i * hop_len
        end = start + frame_len
        window = samples[start:end]
        time_axis[i] = (start + frame_len / 2.0) / float(sample_rate)
        rms = math.sqrt(np.mean(window**2)) if len(window) > 0 else 0.0
        rms_profile[i] = rms

    return time_axis, rms_profile


def analyze_voice_activity(
    samples: np.ndarray,
    sample_rate: int,
    sensitivity: float = 0.25,
) -> dict[str, Any]:
    """
    Detect approximate voice activity intervals based on dynamic RMS energy thresholding.
    Distinguishes measurable acoustic energy from background ambient noise.

    Disclaimer: This measures local acoustic energy thresholds, not semantic speech comprehension.
    """
    if len(samples) == 0:
        return {
            "duration": 0.0,
            "peak_amplitude": 0.0,
            "avg_rms_energy": 0.0,
            "threshold": 0.0,
            "active_speech_sec": 0.0,
            "speaking_ratio_pct": 0.0,
            "quiet_ratio_pct": 0.0,
            "segments_count": 0,
            "time_axis": np.array([]),
            "rms_profile": np.array([]),
            "active_mask": np.array([]),
        }

    duration = len(samples) / float(sample_rate)
    peak_amplitude = float(np.max(np.abs(samples)))
    overall_rms = float(math.sqrt(np.mean(samples**2)))

    time_axis, rms_profile = compute_rms_energy_profile(samples, sample_rate)

    if len(rms_profile) == 0:
        threshold = 0.01
        active_mask = np.zeros(0, dtype=bool)
    else:
        noise_floor = float(np.percentile(rms_profile, 15))
        peak_energy = float(np.percentile(rms_profile, 95))
        # Adaptive threshold based on noise floor and dynamic range
        dynamic_range = max(1e-4, peak_energy - noise_floor)
        threshold = noise_floor + sensitivity * dynamic_range
        active_mask = rms_profile > threshold

    active_frames = int(np.sum(active_mask))
    total_frames = max(1, len(rms_profile))
    speaking_ratio = round((active_frames / total_frames) * 100, 1)
    quiet_ratio = round(100.0 - speaking_ratio, 1)

    hop_duration = (time_axis[1] - time_axis[0]) if len(time_axis) > 1 else (duration / total_frames)
    active_speech_sec = round(active_frames * hop_duration, 2)

    # Group continuous active frames into segments
    segments = []
    in_segment = False
    seg_start = 0.0

    for i, is_act in enumerate(active_mask):
        t = time_axis[i]
        if is_act and not in_segment:
            in_segment = True
            seg_start = t
        elif not is_act and in_segment:
            in_segment = False
            seg_dur = t - seg_start
            if seg_dur >= 0.15:  # Filter out instantaneous transient pops
                segments.append({"start": round(seg_start, 2), "end": round(t, 2), "duration": round(seg_dur, 2)})

    if in_segment:
        t = time_axis[-1] if len(time_axis) > 0 else duration
        seg_dur = t - seg_start
        if seg_dur >= 0.15:
            segments.append({"start": round(seg_start, 2), "end": round(t, 2), "duration": round(seg_dur, 2)})

    return {
        "duration": round(duration, 2),
        "peak_amplitude": round(peak_amplitude, 4),
        "avg_rms_energy": round(overall_rms, 4),
        "threshold": round(threshold, 4),
        "active_speech_sec": active_speech_sec,
        "speaking_ratio_pct": speaking_ratio,
        "quiet_ratio_pct": quiet_ratio,
        "segments_count": len(segments),
        "segments": segments,
        "time_axis": time_axis,
        "rms_profile": rms_profile,
        "active_mask": active_mask,
    }


def create_audio_analysis_chart(
    samples: np.ndarray,
    sample_rate: int,
    analysis_results: dict[str, Any],
) -> plt.Figure:
    """
    Generate professional two-panel matplotlib visualization:
    1. Time-Domain Normalized Waveform
    2. Short-Time Energy with VAD Threshold and Active Shading
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, dpi=120)

    # Subsample waveform if too dense for smooth display
    total_samples = len(samples)
    step = max(1, total_samples // 4000)
    waveform_samples = samples[::step]
    waveform_time = np.linspace(0, analysis_results["duration"], len(waveform_samples))

    # Waveform Panel
    ax1.plot(waveform_time, waveform_samples, color="#2563EB", linewidth=0.75, alpha=0.85)
    ax1.set_ylabel("Amplitude", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.set_title("Audio Signal Waveform (Amplitude vs Time)", fontsize=11, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_ylim(-1.05, 1.05)
    ax1.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax1.tick_params(colors="#475569")

    # RMS Energy Panel
    t_axis = analysis_results.get("time_axis", np.array([]))
    rms_prof = analysis_results.get("rms_profile", np.array([]))
    thresh = analysis_results.get("threshold", 0.0)

    if len(t_axis) > 0:
        ax2.plot(t_axis, rms_prof, color="#0284C7", linewidth=1.2, label="Short-Time RMS Energy")
        ax2.axhline(
            thresh,
            color="#EA580C",
            linestyle="--",
            linewidth=1.4,
            label=f"VAD Threshold ({thresh:.3f})",
        )
        ax2.fill_between(
            t_axis,
            0,
            rms_prof,
            where=(rms_prof > thresh),
            color="#38BDF8",
            alpha=0.35,
            label=f"Active Speech ({analysis_results['speaking_ratio_pct']}%)",
        )

    ax2.set_xlabel("Time (seconds)", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("RMS Energy", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_title("Voice Activity Detection (Acoustic Energy & Segments)", fontsize=11, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper right", frameon=True, fontsize=8)
    ax2.tick_params(colors="#475569")

    plt.tight_layout()
    return fig


def generate_synthetic_classroom_wav(duration_sec: float = 6.0, sample_rate: int = 16000) -> bytes:
    """
    Synthesize a clean sample classroom audio WAV buffer containing realistic
    speech bursts separated by natural pauses, useful for demonstration and automated testing.
    """
    num_samples = int(duration_sec * sample_rate)
    time_array = np.linspace(0, duration_sec, num_samples, endpoint=False)

    # Base subtle ambient background hiss
    audio = 0.015 * np.random.normal(0, 1, num_samples).astype(np.float32)

    # Speech burst 1: 0.8s to 2.4s (Instructor speaking ~180Hz fundamental with harmonics)
    mask1 = (time_array >= 0.8) & (time_array <= 2.4)
    t1 = time_array[mask1]
    speech1 = (
        0.35 * np.sin(2 * np.pi * 180 * t1)
        + 0.20 * np.sin(2 * np.pi * 360 * t1)
        + 0.12 * np.sin(2 * np.pi * 720 * t1)
        + 0.05 * np.sin(2 * np.pi * 1440 * t1)
    )
    # Apply sinusoidal envelope to prevent hard clipping clicks
    env1 = np.sin(np.pi * (t1 - 0.8) / (2.4 - 0.8)) ** 2
    audio[mask1] += (speech1 * env1).astype(np.float32)

    # Speech burst 2: 3.5s to 5.2s (Student response ~240Hz fundamental with harmonics)
    mask2 = (time_array >= 3.5) & (time_array <= 5.2)
    t2 = time_array[mask2]
    speech2 = (
        0.30 * np.sin(2 * np.pi * 240 * t2)
        + 0.18 * np.sin(2 * np.pi * 480 * t2)
        + 0.10 * np.sin(2 * np.pi * 960 * t2)
    )
    env2 = np.sin(np.pi * (t2 - 3.5) / (5.2 - 3.5)) ** 2
    audio[mask2] += (speech2 * env2).astype(np.float32)

    # Normalize to prevent overflow
    audio = np.clip(audio, -0.95, 0.95)
    pcm_16 = (audio * 32767).astype(np.int16)

    # Pack into WAV byte stream
    wav_bytes = io.BytesIO()
    with wave.open(wav_bytes, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_16.tobytes())

    return wav_bytes.getvalue()


def log_audio_session_analysis(
    session_id: str,
    filename: str,
    duration: float,
    speaking_ratio: float,
    avg_energy: float,
    db_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Store audio analysis summary in the database associated with a session."""
    init_db(db_path)
    clean_sess = session_id.strip().upper()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO audio_logs (session_id, filename, duration_seconds, speaking_ratio, avg_energy, analyzed_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (clean_sess, filename, duration, speaking_ratio, avg_energy, now_str),
            )
        return True, f"Audio analysis logged for session '{clean_sess}'."
    except Exception as exc:
        return False, f"Failed to log audio session: {str(exc)}"
