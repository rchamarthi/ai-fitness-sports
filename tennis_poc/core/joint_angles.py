"""Joint angle computation and signal processing utilities."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def angle_between_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute the angle at point b formed by points a-b-c.

    Args:
        a, b, c: Points as (x, y) or (x, y, z) arrays.

    Returns:
        Angle in degrees (0-180).
    """
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def angle_between_points_series(
    a: np.ndarray, b: np.ndarray, c: np.ndarray,
) -> np.ndarray:
    """Compute angle at point b for a time series of points.

    Args:
        a, b, c: Arrays of shape (num_frames, 2) or (num_frames, 3).

    Returns:
        Angles in degrees, shape (num_frames,).
    """
    ba = a - b
    bc = c - b
    dot = np.sum(ba * bc, axis=1)
    norm_ba = np.linalg.norm(ba, axis=1) + 1e-8
    norm_bc = np.linalg.norm(bc, axis=1) + 1e-8
    cos_angle = np.clip(dot / (norm_ba * norm_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def velocity(positions: np.ndarray, fps: float, sigma: float = 3.0) -> np.ndarray:
    """Compute smoothed velocity magnitude from position time series.

    Args:
        positions: Shape (num_frames, 2) or (num_frames, 3) — x,y[,z] over time.
        fps: Frames per second.
        sigma: Gaussian smoothing sigma in frames (applied before differentiation).

    Returns:
        Velocity magnitude per frame, shape (num_frames,). First frame is 0.
    """
    # Smooth positions first to reduce jitter
    smoothed = np.copy(positions)
    for dim in range(positions.shape[1]):
        smoothed[:, dim] = gaussian_filter1d(positions[:, dim], sigma=sigma)

    # Compute frame-to-frame displacement
    diff = np.diff(smoothed, axis=0)
    speed = np.linalg.norm(diff, axis=1) * fps

    # Pad to match input length (first frame has zero velocity)
    return np.concatenate([[0.0], speed])


def smooth(signal: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Apply Gaussian smoothing to a 1D signal."""
    return gaussian_filter1d(signal, sigma=sigma)
