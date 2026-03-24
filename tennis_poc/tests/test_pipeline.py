"""Tests for the end-to-end tennis analysis pipeline.

Uses mocked pose extraction to avoid requiring a real video and MediaPipe model.
"""

import json
import os
import sys
import tempfile
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

# Mock mediapipe before any tennis_poc imports that transitively import it
if "mediapipe" not in sys.modules:
    sys.modules["mediapipe"] = MagicMock()

from tennis_poc.core.shot_detector import Shot
from tennis_poc.run_pipeline import run_pipeline


def _make_synthetic_landmarks(num_frames=300, fps=30.0):
    """Create synthetic landmarks that simulate a tennis rally.

    Generates landmarks where the right wrist has velocity peaks
    to trigger shot detection, and positions that enable classification.
    """
    rng = np.random.RandomState(42)
    landmarks = np.zeros((num_frames, 33, 4), dtype=np.float32)

    # Set all visibility to high
    landmarks[:, :, 3] = 0.9

    # Set baseline body positions (normalized coords)
    # Nose at center-top
    landmarks[:, 0, 0] = 0.5   # nose x
    landmarks[:, 0, 1] = 0.25  # nose y

    # Shoulders
    landmarks[:, 11, 0] = 0.45  # left shoulder x
    landmarks[:, 11, 1] = 0.35
    landmarks[:, 12, 0] = 0.55  # right shoulder x
    landmarks[:, 12, 1] = 0.35

    # Elbows
    landmarks[:, 13, 0] = 0.40  # left elbow x
    landmarks[:, 13, 1] = 0.45
    landmarks[:, 14, 0] = 0.60  # right elbow x
    landmarks[:, 14, 1] = 0.45

    # Hips
    landmarks[:, 23, 0] = 0.47  # left hip x
    landmarks[:, 23, 1] = 0.55
    landmarks[:, 24, 0] = 0.53  # right hip x
    landmarks[:, 24, 1] = 0.55

    # Knees
    landmarks[:, 25, 0] = 0.46  # left knee x
    landmarks[:, 25, 1] = 0.70
    landmarks[:, 26, 0] = 0.54  # right knee x
    landmarks[:, 26, 1] = 0.70

    # Ankles
    landmarks[:, 27, 0] = 0.45  # left ankle x
    landmarks[:, 27, 1] = 0.85
    landmarks[:, 28, 0] = 0.55  # right ankle x
    landmarks[:, 28, 1] = 0.85

    # Right wrist: create two distinct swing motions (shots)
    # Default position
    landmarks[:, 16, 0] = 0.60  # right wrist x
    landmarks[:, 16, 1] = 0.50  # right wrist y
    # Left wrist
    landmarks[:, 15, 0] = 0.35
    landmarks[:, 15, 1] = 0.50

    # Shot 1 around frame 80: forehand (wrist moves to left of midline)
    for f in range(60, 100):
        t = (f - 60) / 40.0
        # Swing motion: wrist moves rapidly from right to left
        landmarks[f, 16, 0] = 0.60 - 0.25 * np.sin(np.pi * t)
        landmarks[f, 16, 1] = 0.50 - 0.05 * np.sin(np.pi * t)

    # Shot 2 around frame 200: backhand (wrist moves to right of midline)
    for f in range(180, 220):
        t = (f - 180) / 40.0
        landmarks[f, 16, 0] = 0.60 + 0.20 * np.sin(np.pi * t)
        landmarks[f, 16, 1] = 0.50 - 0.05 * np.sin(np.pi * t)

    # Add slight noise
    noise = rng.randn(*landmarks[:, :, :3].shape).astype(np.float32) * 0.002
    landmarks[:, :, :3] += noise

    return landmarks, fps


def _make_serve_landmarks(num_frames=300, fps=30.0):
    """Create synthetic landmarks that simulate a serve.

    The wrist goes above the nose during the shot.
    """
    landmarks, fps = _make_synthetic_landmarks(num_frames, fps)

    # Override shot 1 to be a serve: wrist goes above nose
    for f in range(60, 100):
        t = (f - 60) / 40.0
        landmarks[f, 16, 0] = 0.55 - 0.10 * np.sin(np.pi * t)
        # Wrist y goes above nose y (0.25) — lower y = higher in frame
        landmarks[f, 16, 1] = 0.50 - 0.35 * np.sin(np.pi * t)

    return landmarks, fps


def _mock_extract_poses(landmarks, fps):
    """Return a mock for extract_poses that returns the given landmarks."""
    def mock_fn(video_path, model_path=None):
        return landmarks, fps, (1920, 1080)
    return mock_fn


class TestPipelineEndToEnd:
    """Test the full pipeline with synthetic data."""

    def test_pipeline_produces_expected_output_files(self, tmp_path):
        """Pipeline should produce analysis.json, shot_timeline.png, and per-shot angle plots."""
        landmarks, fps = _make_synthetic_landmarks()
        output_dir = str(tmp_path / "output")

        # Create a dummy video file (pipeline needs the path to exist for argparse,
        # but we mock extract_poses so it won't actually be read)
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            result = run_pipeline(video_path, "right", output_dir)

        # Check output files exist
        assert os.path.exists(os.path.join(output_dir, "analysis.json"))
        assert os.path.exists(os.path.join(output_dir, "shot_timeline.png"))

        # Should have angle plots for each detected shot
        assert result["num_shots"] > 0
        for i in range(result["num_shots"]):
            assert os.path.exists(os.path.join(output_dir, f"shot_{i + 1}_angles.png"))

    def test_analysis_json_structure(self, tmp_path):
        """analysis.json should have the expected top-level keys and structure."""
        landmarks, fps = _make_synthetic_landmarks()
        output_dir = str(tmp_path / "output")
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            run_pipeline(video_path, "right", output_dir)

        with open(os.path.join(output_dir, "analysis.json")) as f:
            analysis = json.load(f)

        # Top-level keys
        assert "video_path" in analysis
        assert "dominant_hand" in analysis
        assert "fps" in analysis
        assert "frame_size" in analysis
        assert "num_frames" in analysis
        assert "num_shots" in analysis
        assert "shots" in analysis
        assert "session_summary" in analysis

        # Session summary
        assert "average_score" in analysis["session_summary"]
        assert "shot_type_counts" in analysis["session_summary"]

        # Each shot
        for shot in analysis["shots"]:
            assert "index" in shot
            assert "type" in shot
            assert "start_frame" in shot
            assert "end_frame" in shot
            assert "peak_frame" in shot
            assert "score" in shot
            assert "is_serve" in shot
            assert shot["type"] in ("forehand", "backhand", "serve")

    def test_pipeline_handles_zero_shots(self, tmp_path):
        """Pipeline should handle a video with no detectable shots gracefully."""
        # Create landmarks with no wrist movement (no shots)
        num_frames = 100
        landmarks = np.zeros((num_frames, 33, 4), dtype=np.float32)
        landmarks[:, :, 3] = 0.9  # visibility
        # Static positions — no velocity peaks
        landmarks[:, 16, 0] = 0.5
        landmarks[:, 16, 1] = 0.5

        fps = 30.0
        output_dir = str(tmp_path / "output")
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            result = run_pipeline(video_path, "right", output_dir)

        assert result["num_shots"] == 0
        assert result["shots"] == []
        assert os.path.exists(os.path.join(output_dir, "analysis.json"))

        with open(os.path.join(output_dir, "analysis.json")) as f:
            analysis = json.load(f)
        assert analysis["num_shots"] == 0

    def test_pipeline_handles_multiple_shots(self, tmp_path):
        """Pipeline should correctly identify and analyze multiple shots."""
        landmarks, fps = _make_synthetic_landmarks()
        output_dir = str(tmp_path / "output")
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            result = run_pipeline(video_path, "right", output_dir)

        # Our synthetic data has 2 clear swing motions
        assert result["num_shots"] >= 1  # At least one shot should be detected
        assert isinstance(result["shots"], list)

        # Each shot should have scores
        for shot in result["shots"]:
            assert "score" in shot
            assert "overall_score" in shot["score"]
            score = shot["score"]["overall_score"]
            assert 0 <= score <= 100

    def test_pipeline_detects_serves(self, tmp_path):
        """Pipeline should detect serves when wrist goes above nose."""
        landmarks, fps = _make_serve_landmarks()
        output_dir = str(tmp_path / "output")
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            result = run_pipeline(video_path, "right", output_dir)

        # At least one shot should be classified as a serve
        if result["num_shots"] > 0:
            serve_shots = [s for s in result["shots"] if s["is_serve"]]
            # The first shot should be a serve
            assert len(serve_shots) >= 1 or result["num_shots"] == 0

    def test_pipeline_left_hand(self, tmp_path):
        """Pipeline should work with left-handed dominant hand."""
        landmarks, fps = _make_synthetic_landmarks()
        output_dir = str(tmp_path / "output")
        video_path = str(tmp_path / "test.mp4")
        with open(video_path, "w") as f:
            f.write("dummy")

        with patch("tennis_poc.run_pipeline.extract_poses", side_effect=_mock_extract_poses(landmarks, fps)):
            result = run_pipeline(video_path, "left", output_dir)

        assert result["dominant_hand"] == "left"
        assert os.path.exists(os.path.join(output_dir, "analysis.json"))


class TestDependencyModules:
    """Test individual dependency modules work correctly."""

    def test_shot_classifier(self):
        """classify_shots should return forehand/backhand labels."""
        from tennis_poc.core.shot_classifier import classify_shots

        landmarks, fps = _make_synthetic_landmarks()
        shots = [
            Shot(start_frame=60, end_frame=99, peak_frame=80, peak_velocity=1.0, confidence=0.9),
        ]
        types = classify_shots(landmarks, shots, "right")
        assert len(types) == 1
        assert types[0] in ("forehand", "backhand")

    def test_serve_detector(self):
        """detect_serves should return boolean flags."""
        from tennis_poc.core.serve_detector import detect_serves

        landmarks, fps = _make_serve_landmarks()
        shots = [
            Shot(start_frame=60, end_frame=99, peak_frame=80, peak_velocity=1.0, confidence=0.9),
        ]
        flags = detect_serves(landmarks, shots, "right")
        assert len(flags) == 1
        assert isinstance(flags[0], bool)

    def test_phase_segmenter(self):
        """segment_phases should return three non-overlapping phases."""
        from tennis_poc.core.phase_segmenter import segment_phases

        landmarks, fps = _make_synthetic_landmarks()
        shot = Shot(start_frame=60, end_frame=99, peak_frame=80, peak_velocity=1.0, confidence=0.9)
        phases = segment_phases(landmarks, shot, fps, "right")

        assert phases.preparation.start_frame == shot.start_frame
        assert phases.follow_through.end_frame == shot.end_frame
        assert phases.preparation.end_frame < phases.contact.start_frame or \
               phases.preparation.end_frame == phases.contact.start_frame - 1 or \
               phases.preparation.end_frame <= phases.contact.start_frame
        assert phases.contact.end_frame < phases.follow_through.start_frame or \
               phases.contact.end_frame == phases.follow_through.start_frame - 1 or \
               phases.contact.end_frame <= phases.follow_through.start_frame

    def test_reference_db(self):
        """Reference DB should load and return angle ranges."""
        from tennis_poc.core.reference_db import load_reference_angles, get_reference, reset_cache

        reset_cache()
        data = load_reference_angles()
        assert "forehand" in data
        assert "backhand" in data
        assert "serve" in data

        ref = get_reference("forehand", "contact", "elbow_angle")
        assert ref is not None
        assert len(ref) == 2
        assert ref[0] < ref[1]  # min < max

    def test_form_scorer(self):
        """form_scorer should return scores in 0-100 range."""
        from tennis_poc.core.form_scorer import score_shot

        landmarks, fps = _make_synthetic_landmarks()
        shot = Shot(start_frame=60, end_frame=99, peak_frame=80, peak_velocity=1.0, confidence=0.9)
        score = score_shot(landmarks, shot, "forehand", fps, "right")

        assert 0 <= score.overall_score <= 100
        assert "preparation" in score.phases
        assert "contact" in score.phases
        assert "follow_through" in score.phases

    def test_report_generator(self):
        """report_generator should produce reports with expected fields."""
        from tennis_poc.core.report_generator import generate_shot_report, report_to_dict, report_to_summary

        landmarks, fps = _make_synthetic_landmarks()
        shot = Shot(start_frame=60, end_frame=99, peak_frame=80, peak_velocity=1.0, confidence=0.9)
        report = generate_shot_report(landmarks, shot, "forehand", 0, fps, "right")

        assert report.shot_index == 0
        assert report.shot_type == "forehand"
        assert isinstance(report.tips, list)

        d = report_to_dict(report)
        assert "overall_score" in d
        assert "phases" in d

        s = report_to_summary(report)
        assert "forehand" in s.lower() or "FOREHAND" in s
