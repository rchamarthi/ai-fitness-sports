"""Unit tests for shot detection."""

import numpy as np
import pytest

from tennis_poc.core.shot_detector import detect_shots, Shot


def _make_landmarks_with_swings(
    num_frames: int = 900,
    fps: float = 30.0,
    swing_frames: list[int] | None = None,
) -> np.ndarray:
    """Create synthetic landmarks with wrist velocity peaks at specified frames.

    Simulates a player with periodic arm swings.
    """
    if swing_frames is None:
        swing_frames = [150, 300, 450, 600, 750]

    landmarks = np.zeros((num_frames, 33, 4), dtype=np.float32)

    # Set baseline visibility for all joints
    landmarks[:, :, 3] = 0.9

    # Set baseline positions for body (rough humanoid in normalized coords)
    for f in range(num_frames):
        # Shoulders
        landmarks[f, 11, :2] = [0.4, 0.35]  # left shoulder
        landmarks[f, 12, :2] = [0.6, 0.35]  # right shoulder
        # Hips
        landmarks[f, 23, :2] = [0.45, 0.55]
        landmarks[f, 24, :2] = [0.55, 0.55]
        # Elbows
        landmarks[f, 13, :2] = [0.35, 0.45]
        landmarks[f, 14, :2] = [0.65, 0.45]
        # Default wrist position (right wrist = index 16)
        landmarks[f, 16, :2] = [0.65, 0.50]

    # Create velocity spikes at swing frames
    for swing_frame in swing_frames:
        # Simulate a swing: wrist moves rapidly for ~10 frames around peak
        for offset in range(-8, 9):
            f = swing_frame + offset
            if 0 <= f < num_frames:
                # Gaussian-like displacement
                displacement = 0.15 * np.exp(-0.5 * (offset / 3.0) ** 2)
                landmarks[f, 16, 0] = 0.65 + displacement  # x
                landmarks[f, 16, 1] = 0.50 - displacement * 0.5  # y (upward)

    return landmarks


class TestDetectShots:
    def test_finds_shots_at_velocity_peaks(self):
        swing_frames = [150, 300, 450, 600, 750]
        landmarks = _make_landmarks_with_swings(
            num_frames=900, fps=30.0, swing_frames=swing_frames,
        )
        shots = detect_shots(landmarks, fps=30.0, dominant_hand="right")

        # Should find approximately the right number of shots
        assert len(shots) >= 3, f"Expected at least 3 shots, got {len(shots)}"
        assert len(shots) <= len(swing_frames) + 2, f"Too many shots: {len(shots)}"

        # Peak frames should be near the swing frames
        peak_frames = [s.peak_frame for s in shots]
        for swing in swing_frames:
            nearest = min(peak_frames, key=lambda p: abs(p - swing))
            assert abs(nearest - swing) < 15, (
                f"No shot detected near frame {swing}, nearest peak at {nearest}"
            )

    def test_no_shots_in_stationary_video(self):
        landmarks = np.zeros((300, 33, 4), dtype=np.float32)
        landmarks[:, :, 3] = 0.9  # visibility
        landmarks[:, 16, :2] = [0.5, 0.5]  # stationary wrist
        shots = detect_shots(landmarks, fps=30.0)
        assert len(shots) == 0

    def test_shot_has_valid_boundaries(self):
        landmarks = _make_landmarks_with_swings(num_frames=500, swing_frames=[250])
        shots = detect_shots(landmarks, fps=30.0)
        assert len(shots) >= 1

        shot = shots[0]
        assert shot.start_frame < shot.peak_frame < shot.end_frame
        assert shot.start_frame >= 0
        assert shot.end_frame < 500
        assert 0 < shot.confidence <= 1.0
        assert shot.peak_velocity > 0

    def test_respects_dominant_hand(self):
        # Create landmarks with swings only on left wrist
        landmarks = np.zeros((300, 33, 4), dtype=np.float32)
        landmarks[:, :, 3] = 0.9
        landmarks[:, 16, :2] = [0.5, 0.5]  # right wrist stationary
        landmarks[:, 15, :2] = [0.5, 0.5]  # left wrist baseline

        # Add swing on left wrist only
        for offset in range(-8, 9):
            f = 150 + offset
            displacement = 0.15 * np.exp(-0.5 * (offset / 3.0) ** 2)
            landmarks[f, 15, 0] = 0.5 + displacement

        right_shots = detect_shots(landmarks, fps=30.0, dominant_hand="right")
        left_shots = detect_shots(landmarks, fps=30.0, dominant_hand="left")

        assert len(left_shots) >= len(right_shots)
