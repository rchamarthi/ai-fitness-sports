"""Tests for the per-shot form report generator."""

import json
import math

import numpy as np
import pytest

from tennis_poc.core.shot_detector import Shot
from tennis_poc.core.report_generator import (
    ShotReport,
    generate_shot_report,
    generate_session_report,
    report_to_dict,
    report_to_summary,
)


# ---------------------------------------------------------------------------
# Helpers: build synthetic landmark data
# ---------------------------------------------------------------------------

def _make_landmarks(num_frames: int, angle_offsets: dict = None) -> np.ndarray:
    """Create synthetic landmarks with configurable joint angles.

    Landmarks shape: (num_frames, 33, 4) — x, y, z, visibility.
    We place landmarks so that specific joint angles can be controlled.

    angle_offsets: dict mapping joint descriptions to degree offsets from
    the middle of the reference range. Positive = over-extended.
    """
    landmarks = np.zeros((num_frames, 33, 4))

    # Set visibility to 1.0 for all landmarks
    landmarks[:, :, 3] = 1.0

    # Place body in a roughly anatomical position (normalized coords 0-1)
    # Torso center
    landmarks[:, 11, :3] = [0.6, 0.4, 0.0]   # left shoulder
    landmarks[:, 12, :3] = [0.4, 0.4, 0.0]   # right shoulder
    landmarks[:, 23, :3] = [0.6, 0.7, 0.0]   # left hip
    landmarks[:, 24, :3] = [0.4, 0.7, 0.0]   # right hip

    # Default arm position: roughly straight arms (elbow ~160 degrees)
    landmarks[:, 14, :3] = [0.3, 0.5, 0.0]   # right elbow
    landmarks[:, 16, :3] = [0.2, 0.6, 0.0]   # right wrist
    landmarks[:, 13, :3] = [0.7, 0.5, 0.0]   # left elbow
    landmarks[:, 15, :3] = [0.8, 0.6, 0.0]   # left wrist

    # Default leg position: roughly straight legs (knee ~160 degrees)
    landmarks[:, 26, :3] = [0.4, 0.85, 0.0]  # right knee
    landmarks[:, 28, :3] = [0.4, 1.0, 0.0]   # right ankle
    landmarks[:, 25, :3] = [0.6, 0.85, 0.0]  # left knee
    landmarks[:, 27, :3] = [0.6, 1.0, 0.0]   # left ankle

    if angle_offsets and "bad_elbow" in angle_offsets:
        # Make elbow very bent by moving wrist close to shoulder
        landmarks[:, 16, :3] = [0.35, 0.4, 0.0]  # wrist near shoulder -> ~50 deg

    if angle_offsets and "bad_knee" in angle_offsets:
        # Make knee very bent
        landmarks[:, 28, :3] = [0.3, 0.85, 0.0]  # ankle forward -> ~90 deg

    # Add a velocity spike at the middle frame to simulate a shot
    mid = num_frames // 2
    # Move wrist forward rapidly around the peak frame
    for f in range(max(0, mid - 3), min(num_frames, mid + 4)):
        t = (f - mid) / 3.0
        landmarks[f, 16, 0] = 0.2 + 0.15 * (1.0 - abs(t))  # x displacement

    return landmarks


def _make_shot(num_frames: int) -> Shot:
    """Create a shot spanning the landmark data."""
    mid = num_frames // 2
    return Shot(
        start_frame=max(0, mid - 10),
        end_frame=min(num_frames - 1, mid + 10),
        peak_frame=mid,
        peak_velocity=5.0,
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestShotReportFields:
    """Report has all required fields."""

    def test_report_has_required_fields(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        assert isinstance(report, ShotReport)
        assert isinstance(report.shot_index, int)
        assert report.shot_index == 0
        assert report.shot_type == "forehand"
        assert isinstance(report.overall_score, float)
        assert 0 <= report.overall_score <= 100
        assert isinstance(report.phase_scores, dict)
        assert "prep" in report.phase_scores
        assert "contact" in report.phase_scores
        assert "follow_through" in report.phase_scores
        assert isinstance(report.top_tips, list)
        assert len(report.top_tips) <= 3
        assert isinstance(report.joint_details, list)

    def test_joint_details_have_required_keys(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        for detail in report.joint_details:
            assert "phase" in detail
            assert "joint" in detail
            assert "observed_angle" in detail
            assert "ref_min" in detail
            assert "ref_max" in detail
            assert "deviation" in detail
            assert "score" in detail


class TestTipsSpecificity:
    """Tips are specific and contain angle numbers."""

    def test_tips_contain_angle_numbers(self):
        # Use bad form to force tips
        landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True})
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        # Should have at least one tip
        assert len(report.top_tips) > 0

        # Each tip should contain degree symbol and numbers
        for tip in report.top_tips:
            assert "\u00b0" in tip, f"Tip should contain degree symbol: {tip}"
            # Check that tip contains numeric values
            has_number = any(c.isdigit() for c in tip)
            assert has_number, f"Tip should contain specific numbers: {tip}"

    def test_tips_mention_body_parts(self):
        landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True, "bad_knee": True})
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        all_tips_text = " ".join(report.top_tips).lower()
        # At least one body part should be mentioned
        body_parts = ["elbow", "shoulder", "knee", "hip"]
        assert any(bp in all_tips_text for bp in body_parts), (
            f"Tips should mention body parts: {report.top_tips}"
        )


class TestReportToDict:
    """report_to_dict produces valid JSON."""

    def test_dict_is_json_serializable(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        d = report_to_dict(report)
        # Should not raise
        json_str = json.dumps(d)
        assert isinstance(json_str, str)

        # Round-trip
        parsed = json.loads(json_str)
        assert parsed["shot_type"] == "forehand"
        assert parsed["shot_index"] == 0
        assert "phase_scores" in parsed
        assert "top_tips" in parsed
        assert "joint_details" in parsed

    def test_dict_preserves_values(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "serve", 2, 30.0)

        d = report_to_dict(report)
        assert d["shot_index"] == 2
        assert d["shot_type"] == "serve"
        assert d["overall_score"] == report.overall_score


class TestReportToSummary:
    """report_to_summary is a readable string."""

    def test_summary_is_string(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        summary = report_to_summary(report)
        assert isinstance(summary, str)
        assert len(summary) > 50  # Non-trivial length

    def test_summary_contains_key_info(self):
        landmarks = _make_landmarks(60)
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        summary = report_to_summary(report)
        assert "Forehand" in summary
        assert "Score" in summary
        assert "/100" in summary

    def test_summary_contains_tips_when_present(self):
        landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True})
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        summary = report_to_summary(report)
        if report.top_tips:
            assert "Tips" in summary


class TestGoodFormFewerTips:
    """Good form produces fewer/no tips."""

    def test_good_form_score_is_higher(self):
        good_landmarks = _make_landmarks(60)
        bad_landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True, "bad_knee": True})
        shot = _make_shot(60)

        good_report = generate_shot_report(good_landmarks, shot, "forehand", 0, 30.0)
        bad_report = generate_shot_report(bad_landmarks, shot, "forehand", 0, 30.0)

        assert good_report.overall_score >= bad_report.overall_score

    def test_good_form_fewer_tips(self):
        good_landmarks = _make_landmarks(60)
        bad_landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True, "bad_knee": True})
        shot = _make_shot(60)

        good_report = generate_shot_report(good_landmarks, shot, "forehand", 0, 30.0)
        bad_report = generate_shot_report(bad_landmarks, shot, "forehand", 0, 30.0)

        assert len(good_report.top_tips) <= len(bad_report.top_tips)


class TestBadFormTips:
    """Bad form produces tips mentioning the problematic joints."""

    def test_bad_elbow_produces_elbow_tip(self):
        landmarks = _make_landmarks(60, angle_offsets={"bad_elbow": True})
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        all_tips = " ".join(report.top_tips).lower()
        assert "elbow" in all_tips, f"Expected elbow tip, got: {report.top_tips}"

    def test_bad_knee_produces_knee_tip(self):
        landmarks = _make_landmarks(60, angle_offsets={"bad_knee": True})
        shot = _make_shot(60)
        report = generate_shot_report(landmarks, shot, "forehand", 0, 30.0)

        all_tips = " ".join(report.top_tips).lower()
        assert "knee" in all_tips, f"Expected knee tip, got: {report.top_tips}"


class TestSessionReport:
    """Session report handles multiple shots."""

    def test_session_report_multiple_shots(self):
        landmarks = _make_landmarks(120)
        shots = [
            Shot(start_frame=10, end_frame=30, peak_frame=20, peak_velocity=5.0, confidence=0.9),
            Shot(start_frame=50, end_frame=70, peak_frame=60, peak_velocity=4.5, confidence=0.85),
            Shot(start_frame=90, end_frame=110, peak_frame=100, peak_velocity=5.2, confidence=0.95),
        ]
        shot_types = ["forehand", "backhand", "serve"]

        reports = generate_session_report(landmarks, shots, shot_types, 30.0)

        assert len(reports) == 3
        assert reports[0].shot_type == "forehand"
        assert reports[1].shot_type == "backhand"
        assert reports[2].shot_type == "serve"
        assert reports[0].shot_index == 0
        assert reports[1].shot_index == 1
        assert reports[2].shot_index == 2

    def test_session_report_each_has_valid_structure(self):
        landmarks = _make_landmarks(80)
        shots = [
            Shot(start_frame=5, end_frame=25, peak_frame=15, peak_velocity=5.0, confidence=0.9),
            Shot(start_frame=45, end_frame=65, peak_frame=55, peak_velocity=4.5, confidence=0.85),
        ]
        shot_types = ["forehand", "backhand"]

        reports = generate_session_report(landmarks, shots, shot_types, 30.0)

        for report in reports:
            assert isinstance(report, ShotReport)
            assert 0 <= report.overall_score <= 100
            assert len(report.top_tips) <= 3
            d = report_to_dict(report)
            json.dumps(d)  # Should not raise

    def test_empty_session(self):
        landmarks = _make_landmarks(60)
        reports = generate_session_report(landmarks, [], [], 30.0)
        assert reports == []
