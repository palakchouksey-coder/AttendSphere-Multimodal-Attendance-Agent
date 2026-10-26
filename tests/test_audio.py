"""
Unit tests for Audio Activity Analysis module: WAV parsing, energy calculation, and VAD.
"""

import numpy as np
import pytest

from attendsphere.audio_analysis import (
    analyze_voice_activity,
    compute_rms_energy_profile,
    generate_synthetic_classroom_wav,
    read_wav_audio,
)


def test_synthetic_wav_generation_and_reading():
    wav_bytes = generate_synthetic_classroom_wav(duration_sec=2.0, sample_rate=16000)
    samples, sr, duration, meta = read_wav_audio(wav_bytes)

    assert sr == 16000
    assert np.isclose(duration, 2.0, atol=0.05)
    assert meta["channels"] == 1
    assert meta["bits_per_sample"] == 16
    assert -1.05 <= np.max(samples) <= 1.05


def test_rms_energy_profile():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 0.5 amplitude sine wave
    sine = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    time_axis, rms_profile = compute_rms_energy_profile(sine, sr, frame_size_ms=30.0, hop_size_ms=10.0)
    assert len(time_axis) > 0
    assert len(rms_profile) == len(time_axis)
    # Theoretical RMS of sine with amplitude 0.5 is 0.5 / sqrt(2) ≈ 0.353
    assert np.isclose(np.mean(rms_profile), 0.353, atol=0.05)


def test_voice_activity_analysis():
    wav_bytes = generate_synthetic_classroom_wav(duration_sec=4.0, sample_rate=16000)
    samples, sr, _, _ = read_wav_audio(wav_bytes)

    results = analyze_voice_activity(samples, sr, sensitivity=0.25)
    assert results["duration"] >= 3.9
    assert results["peak_amplitude"] > 0
    assert results["avg_rms_energy"] > 0
    assert 10.0 <= results["speaking_ratio_pct"] <= 90.0
    assert results["segments_count"] >= 1
