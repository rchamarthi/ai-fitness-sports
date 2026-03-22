"""Detect tennis shot boundaries from pose landmark data."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from tennis_poc.config import LANDMARKS, SHOT_DETECTION
from tennis_poc.core.joint_angles import velocity, smooth


@dataclass
class Shot:
    """A detected shot with frame boundaries."""
    start_frame: int
    end_frame: int
    peak_frame: int      # frame of maximum wrist velocity (approx contact point)
    peak_velocity: float
    confidence: float    # 0-1 based on detection quality


def detect_shots(
    landmarks: np.ndarray,
    fps: float,
    dominant_hand: str = "right",
) -> list[Shot]:
    """Detect individual tennis shots from pose landmarks.

    Uses wrist velocity peaks to find swing events, then walks backward/forward
    to find shot start/end boundaries.

    Args:
        landmarks: Shape (num_frames, 33, 4) — x, y, z, visibility per landmark.
        fps: Video frames per second.
        dominant_hand: "right" or "left".

    Returns:
        List of detected Shot objects, sorted by start_frame.
    """
    cfg = SHOT_DETECTION

    # Get dominant wrist position (x, y in normalized coords)
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_pos = landmarks[:, wrist_idx, :2]  # (num_frames, 2)
    wrist_vis = landmarks[:, wrist_idx, 3]   # visibility

    # Compute wrist velocity
    wrist_vel = velocity(wrist_pos, fps, sigma=cfg["smoothing_sigma"])

    # Mask out frames with low visibility
    wrist_vel[wrist_vis < 0.3] = 0.0

    # Smooth velocity for peak detection
    vel_smooth = smooth(wrist_vel, sigma=cfg["smoothing_sigma"])

    # Adaptive threshold: fraction of the max velocity
    max_vel = np.max(vel_smooth)
    if max_vel < 0.01:
        print("Warning: very low wrist velocity detected. No shots found.")
        return []

    height_threshold = max_vel * cfg["velocity_threshold_factor"]
    min_distance = int(cfg["min_peak_distance_sec"] * fps)

    # Find peaks
    peaks, properties = find_peaks(
        vel_smooth,
        height=height_threshold,
        distance=min_distance,
    )

    if len(peaks) == 0:
        print("No velocity peaks found above threshold.")
        return []

    print(f"Found {len(peaks)} velocity peaks (threshold={height_threshold:.3f})")

    # For each peak, determine shot boundaries
    pre_frames = int(cfg["pre_peak_window_sec"] * fps)
    post_frames = int(cfg["post_peak_window_sec"] * fps)
    min_duration = int(cfg["min_shot_duration_sec"] * fps)
    max_duration = int(cfg["max_shot_duration_sec"] * fps)

    shots = []
    low_threshold = height_threshold * 0.3  # threshold for shot start/end

    for peak in peaks:
        # Walk backward from peak to find shot start
        start = peak
        for f in range(peak - 1, max(peak - pre_frames, 0) - 1, -1):
            if vel_smooth[f] < low_threshold:
                start = f
                break
        else:
            start = max(peak - pre_frames, 0)

        # Walk forward from peak to find shot end
        end = peak
        for f in range(peak + 1, min(peak + post_frames, len(vel_smooth))):
            if vel_smooth[f] < low_threshold:
                end = f
                break
        else:
            end = min(peak + post_frames, len(vel_smooth) - 1)

        # Validate duration
        duration = end - start
        if duration < min_duration:
            continue
        if duration > max_duration:
            # Clamp to max window around peak
            half = max_duration // 2
            start = max(peak - half, 0)
            end = min(peak + half, len(vel_smooth) - 1)

        # Confidence based on peak height and visibility during shot
        vis_during_shot = np.mean(wrist_vis[start:end + 1])
        peak_height_norm = vel_smooth[peak] / max_vel
        confidence = min(1.0, vis_during_shot * peak_height_norm)

        shots.append(Shot(
            start_frame=start,
            end_frame=end,
            peak_frame=peak,
            peak_velocity=float(vel_smooth[peak]),
            confidence=confidence,
        ))

    # Remove overlapping shots (keep higher confidence)
    shots = _remove_overlaps(shots)

    print(f"Detected {len(shots)} shots after filtering")
    return shots


def get_wrist_velocity(
    landmarks: np.ndarray,
    fps: float,
    dominant_hand: str = "right",
) -> np.ndarray:
    """Get the smoothed wrist velocity signal (for visualization/debugging).

    Returns:
        Velocity array of shape (num_frames,).
    """
    cfg = SHOT_DETECTION
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_pos = landmarks[:, wrist_idx, :2]
    wrist_vel = velocity(wrist_pos, fps, sigma=cfg["smoothing_sigma"])
    return smooth(wrist_vel, sigma=cfg["smoothing_sigma"])


def _remove_overlaps(shots: list[Shot]) -> list[Shot]:
    """Remove overlapping shots, keeping the one with higher confidence."""
    if len(shots) <= 1:
        return shots

    # Sort by start frame
    shots.sort(key=lambda s: s.start_frame)
    result = [shots[0]]

    for shot in shots[1:]:
        prev = result[-1]
        if shot.start_frame <= prev.end_frame:
            # Overlap — keep higher confidence
            if shot.confidence > prev.confidence:
                result[-1] = shot
        else:
            result.append(shot)

    return result
