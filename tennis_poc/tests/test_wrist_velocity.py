"""Tests for wrist velocity signal extraction (Issue #2).

Covers:
- velocity() from joint_angles.py
- smooth() from joint_angles.py
- get_wrist_velocity() from shot_detector.py
"""

import numpy as np
import pytest

from tennis_poc.core.joint_angles import velocity, smooth
from tennis_poc.core.shot_detector import get_wrist_velocity
from tennis_poc.config import LANDMARKS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_landmarks(num_frames: int, wrist_positions: np.ndarray, hand: str = "right") -> np.ndarray:
    """Build synthetic landmark array (num_frames, 33, 4) with given wrist positions.

    wrist_positions: shape (num_frames, 2) — x, y values for the specified wrist.
    All other landmarks are set to zero with visibility=1.0.
    """
    landmarks = np.zeros((num_frames, 33, 4))
    # Set all visibilities to 1.0
    landmarks[:, :, 3] = 1.0
    wrist_idx = LANDMARKS[f"{hand}_wrist"]
    landmarks[:, wrist_idx, 0] = wrist_positions[:, 0]
    landmarks[:, wrist_idx, 1] = wrist_positions[:, 1]
    return landmarks


# ---------------------------------------------------------------------------
# velocity() tests
# ---------------------------------------------------------------------------

class TestVelocity:
    """Tests for joint_angles.velocity()."""

    def test_stationary_wrist_gives_zero_velocity(self):
        """A wrist that doesn't move should have (near-)zero velocity everywhere."""
        num_frames = 60
        positions = np.full((num_frames, 2), [0.5, 0.5])
        vel = velocity(positions, fps=30.0, sigma=3.0)

        assert vel.shape == (num_frames,)
        np.testing.assert_allclose(vel, 0.0, atol=1e-10)

    def test_velocity_peaks_at_fast_movement(self):
        """Velocity should be highest when position changes rapidly."""
        num_frames = 120
        fps = 30.0
        positions = np.zeros((num_frames, 2))
        # Stationary for first 40 frames
        positions[:40, :] = [0.2, 0.5]
        # Fast movement between frames 40-60
        for i in range(40, 60):
            t = (i - 40) / 20.0
            positions[i] = [0.2 + 0.6 * t, 0.5]
        # Stationary again
        positions[60:, :] = [0.8, 0.5]

        vel = velocity(positions, fps=fps, sigma=2.0)

        # Peak velocity should be in the movement region (frames ~40-60)
        peak_frame = np.argmax(vel)
        assert 35 <= peak_frame <= 65, f"Peak at frame {peak_frame}, expected in 35-65"
        # Peak should be significantly larger than stationary regions
        assert vel[peak_frame] > vel[10] + 0.1

    def test_velocity_output_shape_matches_input(self):
        """Output should have same number of frames as input."""
        for n in [10, 50, 100, 200]:
            positions = np.random.randn(n, 2) * 0.01
            vel = velocity(positions, fps=30.0)
            assert vel.shape == (n,), f"Expected shape ({n},), got {vel.shape}"

    def test_velocity_first_frame_is_zero(self):
        """The first frame should always have zero velocity (no prior frame)."""
        positions = np.random.randn(30, 3) * 0.1
        vel = velocity(positions, fps=30.0, sigma=1.0)
        assert vel[0] == 0.0

    def test_velocity_3d_positions(self):
        """velocity() should also work with 3D (x,y,z) positions."""
        num_frames = 50
        positions = np.zeros((num_frames, 3))
        positions[:, 0] = np.linspace(0, 1, num_frames)  # constant x-velocity
        vel = velocity(positions, fps=30.0, sigma=1.0)
        assert vel.shape == (num_frames,)
        # Middle frames should have non-zero velocity
        assert vel[num_frames // 2] > 0


# ---------------------------------------------------------------------------
# smooth() tests
# ---------------------------------------------------------------------------

class TestSmooth:
    """Tests for joint_angles.smooth()."""

    def test_smoothing_reduces_noise(self):
        """Smoothed signal should have lower variance than noisy input."""
        np.random.seed(42)
        clean = np.sin(np.linspace(0, 4 * np.pi, 200))
        noisy = clean + np.random.randn(200) * 0.5

        smoothed = smooth(noisy, sigma=3.0)

        noise_var = np.var(noisy - clean)
        smooth_var = np.var(smoothed - clean)
        assert smooth_var < noise_var, (
            f"Smoothed error variance ({smooth_var:.4f}) should be less than "
            f"noisy error variance ({noise_var:.4f})"
        )

    def test_smooth_preserves_length(self):
        """Output length should match input length."""
        signal = np.random.randn(100)
        result = smooth(signal, sigma=5.0)
        assert result.shape == signal.shape

    def test_smooth_constant_signal_unchanged(self):
        """A constant signal should remain constant after smoothing."""
        signal = np.full(50, 3.14)
        result = smooth(signal, sigma=3.0)
        np.testing.assert_allclose(result, 3.14, atol=1e-10)


# ---------------------------------------------------------------------------
# get_wrist_velocity() tests
# ---------------------------------------------------------------------------

class TestGetWristVelocity:
    """Tests for shot_detector.get_wrist_velocity()."""

    def test_basic_synthetic_landmarks(self):
        """get_wrist_velocity should return correct shape for synthetic data."""
        num_frames = 90
        fps = 30.0
        # Wrist moves linearly then stops
        wrist_pos = np.zeros((num_frames, 2))
        wrist_pos[:, 0] = np.linspace(0, 0.5, num_frames)
        landmarks = _make_landmarks(num_frames, wrist_pos, hand="right")

        vel = get_wrist_velocity(landmarks, fps, dominant_hand="right")

        assert vel.shape == (num_frames,)
        assert np.all(np.isfinite(vel))

    def test_right_hand_selection(self):
        """Right hand selection should use right_wrist landmark."""
        num_frames = 60
        fps = 30.0

        # Right wrist moves, left wrist is stationary
        right_pos = np.zeros((num_frames, 2))
        right_pos[:, 0] = np.linspace(0, 1.0, num_frames)

        left_pos = np.full((num_frames, 2), [0.5, 0.5])

        landmarks = np.zeros((num_frames, 33, 4))
        landmarks[:, :, 3] = 1.0
        landmarks[:, LANDMARKS["right_wrist"], 0] = right_pos[:, 0]
        landmarks[:, LANDMARKS["right_wrist"], 1] = right_pos[:, 1]
        landmarks[:, LANDMARKS["left_wrist"], 0] = left_pos[:, 0]
        landmarks[:, LANDMARKS["left_wrist"], 1] = left_pos[:, 1]

        vel_right = get_wrist_velocity(landmarks, fps, dominant_hand="right")
        vel_left = get_wrist_velocity(landmarks, fps, dominant_hand="left")

        # Right hand velocity should be significantly larger
        assert np.max(vel_right) > np.max(vel_left) * 5, (
            f"Right hand max vel ({np.max(vel_right):.4f}) should be much larger "
            f"than left hand max vel ({np.max(vel_left):.4f})"
        )

    def test_left_hand_selection(self):
        """Left hand selection should use left_wrist landmark."""
        num_frames = 60
        fps = 30.0

        # Left wrist moves, right wrist is stationary
        left_pos = np.zeros((num_frames, 2))
        left_pos[:, 0] = np.linspace(0, 1.0, num_frames)

        landmarks = np.zeros((num_frames, 33, 4))
        landmarks[:, :, 3] = 1.0
        landmarks[:, LANDMARKS["left_wrist"], 0] = left_pos[:, 0]
        landmarks[:, LANDMARKS["right_wrist"], :2] = [0.5, 0.5]

        vel_left = get_wrist_velocity(landmarks, fps, dominant_hand="left")
        vel_right = get_wrist_velocity(landmarks, fps, dominant_hand="right")

        assert np.max(vel_left) > np.max(vel_right) * 5

    def test_landmark_shape_33x4(self):
        """Landmark input shape (num_frames, 33, 4) should be handled correctly."""
        num_frames = 45
        landmarks = np.random.rand(num_frames, 33, 4) * 0.01
        landmarks[:, :, 3] = 1.0  # visibility

        vel = get_wrist_velocity(landmarks, fps=30.0, dominant_hand="right")
        assert vel.shape == (num_frames,)

    def test_stationary_landmarks_low_velocity(self):
        """Stationary landmarks should produce near-zero velocity."""
        num_frames = 60
        wrist_pos = np.full((num_frames, 2), [0.3, 0.7])
        landmarks = _make_landmarks(num_frames, wrist_pos, hand="right")

        vel = get_wrist_velocity(landmarks, fps=30.0, dominant_hand="right")

        assert np.max(vel) < 1e-8, f"Max velocity {np.max(vel)} should be near zero"
