"""Detect serves by checking if the wrist goes above the nose during the shot."""

import numpy as np

from tennis_poc.core.shot_detector import Shot
from tennis_poc.config import LANDMARKS


def is_serve(landmarks, shot, dominant_hand="right", threshold=0.02):
    """Check if a shot is a serve based on wrist height relative to the nose.

    In MediaPipe normalized coordinates, y=0 is the top of the frame, so
    the wrist being above the nose means wrist_y < nose_y.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        dominant_hand: "right" or "left".
        threshold: Minimum y-distance above the nose to qualify.

    Returns:
        True if the shot is a serve, False otherwise.
    """
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    nose_idx = LANDMARKS["nose"]

    for f in range(shot.start_frame, shot.peak_frame + 1):
        wrist_y = landmarks[f, wrist_idx, 1]
        nose_y = landmarks[f, nose_idx, 1]
        vis = landmarks[f, wrist_idx, 3]

        if vis > 0.3 and wrist_y < nose_y - threshold:
            return True

    return False


def detect_serves(landmarks, shots, dominant_hand="right"):
    """Check each shot for serve characteristics.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shots: List of Shot dataclass instances.
        dominant_hand: "right" or "left".

    Returns:
        List of booleans, True if the corresponding shot is a serve.
    """
    return [is_serve(landmarks, s, dominant_hand) for s in shots]
