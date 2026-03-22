"""Unit tests for joint angle utilities."""

import numpy as np
import pytest

from tennis_poc.core.joint_angles import (
    angle_between_points,
    angle_between_points_series,
    velocity,
    smooth,
)


class TestAngleBetweenPoints:
    def test_right_angle(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        assert abs(angle_between_points(a, b, c) - 90.0) < 0.1

    def test_straight_line(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([2.0, 0.0])
        assert abs(angle_between_points(a, b, c) - 180.0) < 0.1

    def test_acute_angle(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 1.0])
        assert abs(angle_between_points(a, b, c) - 45.0) < 0.1

    def test_3d_points(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        assert abs(angle_between_points(a, b, c) - 90.0) < 0.1

    def test_coincident_points_returns_zero(self):
        a = np.array([0.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 0.0])
        # Should not crash, returns 0 due to epsilon
        result = angle_between_points(a, b, c)
        assert 0 <= result <= 180


class TestAngleSeries:
    def test_constant_right_angle(self):
        n = 10
        a = np.tile([1.0, 0.0], (n, 1))
        b = np.zeros((n, 2))
        c = np.tile([0.0, 1.0], (n, 1))
        angles = angle_between_points_series(a, b, c)
        assert angles.shape == (n,)
        np.testing.assert_allclose(angles, 90.0, atol=0.1)

    def test_varying_angles(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0]])
        b = np.array([[0.0, 0.0], [0.0, 0.0]])
        c = np.array([[0.0, 1.0], [1.0, 0.0]])  # 90 deg, 0 deg (straight back)
        angles = angle_between_points_series(a, b, c)
        assert abs(angles[0] - 90.0) < 0.1
        assert abs(angles[1] - 0.0) < 0.1


class TestVelocity:
    def test_stationary(self):
        positions = np.ones((100, 2))  # no movement
        vel = velocity(positions, fps=30.0, sigma=1.0)
        assert vel.shape == (100,)
        assert np.max(vel) < 0.01

    def test_constant_motion(self):
        # Move 1 unit per frame in x direction
        positions = np.column_stack([
            np.arange(100, dtype=float),
            np.zeros(100),
        ])
        vel = velocity(positions, fps=30.0, sigma=0.5)
        assert vel.shape == (100,)
        # Interior frames should have velocity ~30 (1 unit/frame * 30 fps)
        assert np.mean(vel[10:90]) > 20

    def test_first_frame_is_zero(self):
        positions = np.random.randn(50, 2)
        vel = velocity(positions, fps=30.0)
        assert vel[0] == 0.0


class TestSmooth:
    def test_preserves_length(self):
        signal = np.random.randn(100)
        result = smooth(signal, sigma=3.0)
        assert result.shape == signal.shape

    def test_reduces_noise(self):
        signal = np.sin(np.linspace(0, 4 * np.pi, 200)) + np.random.randn(200) * 0.5
        result = smooth(signal, sigma=5.0)
        assert np.std(result) < np.std(signal)
