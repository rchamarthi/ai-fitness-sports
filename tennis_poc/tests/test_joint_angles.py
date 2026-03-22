"""Tests for joint angle math utilities."""

import numpy as np
import pytest

from tennis_poc.core.joint_angles import (
    angle_between_points,
    angle_between_points_series,
    smooth,
    velocity,
)


# ---------------------------------------------------------------------------
# angle_between_points — known angles
# ---------------------------------------------------------------------------

class TestAngleBetweenPoints:
    """Tests for single-frame angle computation."""

    def test_right_angle_90(self):
        """Points forming a 90-degree angle at b."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 90.0

    def test_straight_line_180(self):
        """Points forming a 180-degree (straight) angle at b."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([-1.0, 0.0])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 180.0

    def test_zero_angle(self):
        """Points where a and c are in the same direction from b (0 degrees)."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([2.0, 0.0])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 0.0

    def test_45_degree_angle(self):
        """Points forming a 45-degree angle at b."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 1.0])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 45.0

    def test_60_degree_angle(self):
        """Equilateral triangle yields 60 degrees."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.5, np.sqrt(3) / 2])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 60.0

    def test_3d_right_angle(self):
        """90-degree angle in 3D space."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 0.0, 1.0])
        assert pytest.approx(angle_between_points(a, b, c), abs=0.1) == 90.0

    def test_result_always_in_0_180_range(self):
        """Angle should always be between 0 and 180 regardless of input."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            a = rng.standard_normal(2)
            b = rng.standard_normal(2)
            c = rng.standard_normal(2)
            angle = angle_between_points(a, b, c)
            assert 0.0 <= angle <= 180.0, f"Angle {angle} out of [0, 180] range"

    def test_result_is_float(self):
        """Return type should be a Python float."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        result = angle_between_points(a, b, c)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestAngleEdgeCases:
    """Edge cases for angle computation."""

    def test_collinear_points_same_direction(self):
        """Collinear points in the same direction -> 0 degrees."""
        a = np.array([2.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([3.0, 0.0])
        angle = angle_between_points(a, b, c)
        assert pytest.approx(angle, abs=0.5) == 0.0

    def test_collinear_points_opposite_direction(self):
        """Collinear points in opposite directions -> 180 degrees."""
        a = np.array([2.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([-3.0, 0.0])
        angle = angle_between_points(a, b, c)
        assert pytest.approx(angle, abs=0.5) == 180.0

    def test_zero_length_vector_does_not_crash(self):
        """When a == b (zero-length vector), function should not raise."""
        a = np.array([0.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 0.0])
        # Should not raise; the epsilon prevents division by zero
        angle = angle_between_points(a, b, c)
        assert 0.0 <= angle <= 180.0

    def test_very_small_vectors(self):
        """Very small displacement should still produce a valid angle."""
        a = np.array([1e-10, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1e-10])
        angle = angle_between_points(a, b, c)
        assert 0.0 <= angle <= 180.0


# ---------------------------------------------------------------------------
# angle_between_points_series
# ---------------------------------------------------------------------------

class TestAngleSeries:
    """Tests for time-series angle computation."""

    def test_single_frame_matches_point_version(self):
        """Series version with 1 frame should match single-point version."""
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 0.0]])
        c = np.array([[0.0, 1.0]])
        series_result = angle_between_points_series(a, b, c)
        point_result = angle_between_points(a[0], b[0], c[0])
        assert pytest.approx(series_result[0], abs=0.01) == point_result

    def test_multi_frame_consistency(self):
        """Each frame in series should match individual angle_between_points calls."""
        rng = np.random.default_rng(99)
        n_frames = 20
        a = rng.standard_normal((n_frames, 2))
        b = rng.standard_normal((n_frames, 2))
        c = rng.standard_normal((n_frames, 2))

        series_result = angle_between_points_series(a, b, c)
        for i in range(n_frames):
            expected = angle_between_points(a[i], b[i], c[i])
            assert pytest.approx(series_result[i], abs=0.01) == expected

    def test_output_shape(self):
        """Output shape should be (num_frames,)."""
        n = 10
        a = np.ones((n, 3))
        b = np.zeros((n, 3))
        c = np.ones((n, 3)) * np.array([0, 1, 0])
        result = angle_between_points_series(a, b, c)
        assert result.shape == (n,)

    def test_all_angles_in_range(self):
        """All series angles should be in [0, 180]."""
        rng = np.random.default_rng(7)
        n = 50
        a = rng.standard_normal((n, 2))
        b = rng.standard_normal((n, 2))
        c = rng.standard_normal((n, 2))
        result = angle_between_points_series(a, b, c)
        assert np.all(result >= 0.0)
        assert np.all(result <= 180.0)

    def test_3d_series(self):
        """Series version should work with 3D coordinates."""
        a = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
        b = np.array([[0, 0, 0], [0, 0, 0]], dtype=float)
        c = np.array([[0, 1, 0], [0, 0, 1]], dtype=float)
        result = angle_between_points_series(a, b, c)
        assert pytest.approx(result[0], abs=0.1) == 90.0
        assert pytest.approx(result[1], abs=0.1) == 90.0


# ---------------------------------------------------------------------------
# velocity
# ---------------------------------------------------------------------------

class TestVelocity:
    """Tests for smoothed velocity computation."""

    def test_stationary_object_zero_velocity(self):
        """Constant position should yield near-zero velocity."""
        positions = np.ones((30, 2)) * 5.0
        vel = velocity(positions, fps=30.0)
        assert np.allclose(vel, 0.0, atol=1e-6)

    def test_output_length_matches_input(self):
        """Velocity array should have same length as input."""
        positions = np.random.default_rng(0).standard_normal((50, 2))
        vel = velocity(positions, fps=30.0)
        assert vel.shape == (50,)

    def test_first_frame_is_zero(self):
        """First frame velocity should always be zero."""
        positions = np.random.default_rng(1).standard_normal((20, 3))
        vel = velocity(positions, fps=30.0)
        assert vel[0] == 0.0

    def test_linear_motion_produces_constant_velocity(self):
        """Linear motion should produce roughly constant velocity (after smoothing settles)."""
        n = 100
        positions = np.column_stack([np.linspace(0, 10, n), np.zeros(n)])
        vel = velocity(positions, fps=30.0, sigma=1.0)
        # Middle portion should be approximately constant
        mid = vel[20:80]
        assert np.std(mid) / np.mean(mid) < 0.05, "Velocity should be nearly constant"

    def test_velocity_non_negative(self):
        """Velocity magnitude should always be non-negative."""
        positions = np.random.default_rng(2).standard_normal((40, 2))
        vel = velocity(positions, fps=30.0)
        assert np.all(vel >= 0.0)


# ---------------------------------------------------------------------------
# smooth
# ---------------------------------------------------------------------------

class TestSmooth:
    """Tests for Gaussian smoothing."""

    def test_constant_signal_unchanged(self):
        """Smoothing a constant signal should return the same values."""
        signal = np.ones(50) * 7.0
        result = smooth(signal, sigma=3.0)
        assert np.allclose(result, 7.0, atol=1e-6)

    def test_output_length_matches_input(self):
        """Output length should equal input length."""
        signal = np.random.default_rng(3).standard_normal(100)
        result = smooth(signal, sigma=5.0)
        assert result.shape == signal.shape

    def test_reduces_noise(self):
        """Smoothing should reduce the variance of noisy data."""
        rng = np.random.default_rng(4)
        signal = np.sin(np.linspace(0, 4 * np.pi, 200)) + rng.standard_normal(200) * 0.5
        smoothed = smooth(signal, sigma=5.0)
        assert np.std(smoothed) < np.std(signal)
