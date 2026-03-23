"""Detect tennis serves from pose landmark data and detected shots.

A serve is identified by the dominant wrist rising above head level
during the preparation phase (frames before the peak/contact frame).
In MediaPipe normalised coordinates y=0 is the top of the frame, so
"above" means a *smaller* y value.
"""

from __future__ import annotations

import numpy as np

from tennis_poc.config import LANDMARKS
from tennis_poc.core.shot_detector import Shot

# The wrist y must be at least this much *above* (lower y) the nose y
# to count as an overhead reach.  Expressed in normalised-coordinate units.
SERVE_HEIGHT_THRESHOLD = 0.02


def is_serve(
    landmarks: np.ndarray,
    shot: Shot,
    dominant_hand: str = "right",
    threshold: float = SERVE_HEIGHT_THRESHOLD,
) -> bool:
    """Decide whether a single detected shot is a serve.

    Args:
        landmarks: Shape ``(num_frames, 33, 4)`` — x, y, z, visibility.
        shot: A :class:`Shot` with frame boundaries and peak frame.
        dominant_hand: ``"right"`` or ``"left"``.
        threshold: How far above the nose (in normalised y) the wrist
            must reach to qualify as a serve.

    Returns:
        ``True`` if the shot looks like a serve.
    """
    wrist_key = f"{dominant_hand}_wrist"
    wrist_idx = LANDMARKS[wrist_key]
    nose_idx = LANDMARKS["nose"]

    # Ear on the dominant side gives a secondary head-height reference.
    ear_key = f"{dominant_hand}_ear"
    ear_idx = LANDMARKS[ear_key]

    # Preparation phase: from shot start up to (and including) peak frame.
    start = max(shot.start_frame, 0)
    end = min(shot.peak_frame + 1, landmarks.shape[0])

    if start >= end:
        return False

    prep = landmarks[start:end]

    wrist_y = prep[:, wrist_idx, 1]
    nose_y = prep[:, nose_idx, 1]
    ear_y = prep[:, ear_idx, 1]

    # Use the higher (smaller y) of nose and ear as the head reference
    # so that slight head tilts don't cause false negatives.
    head_y = np.minimum(nose_y, ear_y)

    # Visibility filter: only consider frames where both wrist and
    # head landmarks are reasonably visible.
    wrist_vis = prep[:, wrist_idx, 3]
    nose_vis = prep[:, nose_idx, 3]
    ear_vis = prep[:, ear_idx, 3]
    head_vis = np.maximum(nose_vis, ear_vis)
    valid = (wrist_vis > 0.3) & (head_vis > 0.3)

    if not np.any(valid):
        return False

    # Compute how far *above* the head the wrist reaches in valid frames.
    # Positive values mean the wrist is above the head.
    clearance = head_y[valid] - wrist_y[valid]

    max_clearance = float(np.max(clearance))
    return max_clearance >= threshold


def detect_serves(
    landmarks: np.ndarray,
    shots: list[Shot],
    dominant_hand: str = "right",
    threshold: float = SERVE_HEIGHT_THRESHOLD,
) -> list[bool]:
    """Classify each shot as serve or not.

    Args:
        landmarks: Shape ``(num_frames, 33, 4)``.
        shots: List of detected :class:`Shot` objects.
        dominant_hand: ``"right"`` or ``"left"``.
        threshold: Serve height threshold (see :func:`is_serve`).

    Returns:
        A list of booleans parallel to *shots* — ``True`` where the shot
        is classified as a serve.
    """
    return [
        is_serve(landmarks, shot, dominant_hand, threshold)
        for shot in shots
    ]
