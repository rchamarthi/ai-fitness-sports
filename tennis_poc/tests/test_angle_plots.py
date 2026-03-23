"""Tests for angle time-series plot generation."""

import matplotlib
matplotlib.use("Agg")

import struct
from pathlib import Path

import numpy as np
import pytest

from tennis_poc.core.shot_detector import Shot
from tennis_poc.viz.angle_plots import plot_joint_angles, plot_all_shots


def _make_landmarks(num_frames: int = 90) -> np.ndarray:
    """Create synthetic landmark data with realistic-ish motion.

    Returns shape (num_frames, 33, 4) with smooth sinusoidal motion
    so angle computations produce valid results.
    """
    rng = np.random.RandomState(42)
    landmarks = np.zeros((num_frames, 33, 4))

    # Set base positions for key landmarks (normalized coords 0-1)
    base_positions = {
        11: (0.6, 0.4, 0.0),   # left_shoulder
        12: (0.4, 0.4, 0.0),   # right_shoulder
        13: (0.7, 0.5, 0.0),   # left_elbow
        14: (0.3, 0.5, 0.0),   # right_elbow
        15: (0.8, 0.6, 0.0),   # left_wrist
        16: (0.2, 0.6, 0.0),   # right_wrist
        23: (0.55, 0.65, 0.0),  # left_hip
        24: (0.45, 0.65, 0.0),  # right_hip
        25: (0.55, 0.8, 0.0),  # left_knee
        26: (0.45, 0.8, 0.0),  # right_knee
        27: (0.55, 0.95, 0.0),  # left_ankle
        28: (0.45, 0.95, 0.0),  # right_ankle
    }

    for idx, (x, y, z) in base_positions.items():
        for f in range(num_frames):
            t = f / num_frames
            # Add smooth sinusoidal motion
            dx = 0.05 * np.sin(2 * np.pi * t + idx * 0.3)
            dy = 0.03 * np.cos(2 * np.pi * t + idx * 0.5)
            landmarks[f, idx, 0] = x + dx
            landmarks[f, idx, 1] = y + dy
            landmarks[f, idx, 2] = z
            landmarks[f, idx, 3] = 0.9  # visibility

    # Fill remaining landmarks with valid positions
    for idx in range(33):
        if idx not in base_positions:
            landmarks[:, idx, 0] = 0.5 + 0.01 * rng.randn(num_frames)
            landmarks[:, idx, 1] = 0.5 + 0.01 * rng.randn(num_frames)
            landmarks[:, idx, 3] = 0.8

    return landmarks


def _make_shot(start: int = 10, end: int = 70, peak: int = 40) -> Shot:
    """Create a test shot."""
    return Shot(
        start_frame=start,
        end_frame=end,
        peak_frame=peak,
        peak_velocity=2.5,
        confidence=0.9,
    )


def _is_valid_png(path: Path) -> bool:
    """Check if a file starts with the PNG magic bytes."""
    with open(path, "rb") as f:
        header = f.read(8)
    return header == b"\x89PNG\r\n\x1a\n"


class TestPlotJointAngles:
    """Tests for plot_joint_angles."""

    def test_generates_output_file(self, tmp_path):
        """Plot generates an output file."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_plot.png"

        result = plot_joint_angles(
            landmarks, shot, "forehand", 30.0, out
        )

        assert result.exists()
        assert result == out

    def test_output_is_valid_png(self, tmp_path):
        """Output file is a valid PNG."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_plot.png"

        plot_joint_angles(landmarks, shot, "forehand", 30.0, out)

        assert _is_valid_png(out)
        # Also check file is non-trivially large (actual plot, not empty)
        assert out.stat().st_size > 1000

    def test_works_with_multiple_joints(self, tmp_path):
        """Plot includes subplots for all tracked joints."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_plot.png"

        plot_joint_angles(landmarks, shot, "forehand", 30.0, out)

        # If the plot was generated without error, all joints were processed.
        # The file should be large enough to contain 4 subplots.
        assert out.stat().st_size > 5000

    def test_phase_boundaries_are_plotted(self, tmp_path):
        """Phase boundaries produce vertical lines (no crash)."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_plot.png"

        # This would fail if phase segmentation or boundary drawing is broken
        result = plot_joint_angles(
            landmarks, shot, "forehand", 30.0, out
        )
        assert result.exists()

    def test_works_with_different_shot_types(self, tmp_path):
        """Plot works for forehand, backhand, and serve."""
        landmarks = _make_landmarks()
        shot = _make_shot()

        for shot_type in ("forehand", "backhand", "serve"):
            out = tmp_path / f"test_{shot_type}.png"
            result = plot_joint_angles(
                landmarks, shot, shot_type, 30.0, out
            )
            assert result.exists()
            assert _is_valid_png(out)

    def test_works_with_left_dominant(self, tmp_path):
        """Plot works with left dominant hand."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_left.png"

        result = plot_joint_angles(
            landmarks, shot, "forehand", 30.0, out,
            dominant_hand="left",
        )
        assert result.exists()
        assert _is_valid_png(out)

    def test_creates_output_directory(self, tmp_path):
        """Plot creates parent directories if needed."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "subdir" / "nested" / "test_plot.png"

        result = plot_joint_angles(
            landmarks, shot, "forehand", 30.0, out
        )
        assert result.exists()

    def test_unknown_shot_type_still_works(self, tmp_path):
        """Plot works even if shot type has no reference data (no green bands)."""
        landmarks = _make_landmarks()
        shot = _make_shot()
        out = tmp_path / "test_unknown.png"

        result = plot_joint_angles(
            landmarks, shot, "unknown_shot", 30.0, out
        )
        assert result.exists()
        assert _is_valid_png(out)


class TestPlotAllShots:
    """Tests for plot_all_shots."""

    def test_creates_one_file_per_shot(self, tmp_path):
        """plot_all_shots creates exactly one PNG per shot."""
        landmarks = _make_landmarks(num_frames=200)
        shots = [
            _make_shot(start=10, end=60, peak=35),
            _make_shot(start=80, end=140, peak=110),
            _make_shot(start=150, end=190, peak=170),
        ]
        shot_types = ["forehand", "backhand", "serve"]

        paths = plot_all_shots(
            landmarks, shots, shot_types, 30.0, tmp_path
        )

        assert len(paths) == 3
        for p in paths:
            assert p.exists()
            assert _is_valid_png(p)

    def test_output_filenames_contain_shot_type(self, tmp_path):
        """Output filenames include the shot type."""
        landmarks = _make_landmarks(num_frames=100)
        shots = [_make_shot(start=10, end=70, peak=40)]
        shot_types = ["forehand"]

        paths = plot_all_shots(
            landmarks, shots, shot_types, 30.0, tmp_path
        )

        assert "forehand" in paths[0].name

    def test_empty_shots_list(self, tmp_path):
        """plot_all_shots handles empty shots list."""
        landmarks = _make_landmarks()

        paths = plot_all_shots(
            landmarks, [], [], 30.0, tmp_path
        )

        assert paths == []
