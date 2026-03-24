"""Classify tennis shots as forehand or backhand based on wrist position relative to body midline."""

import numpy as np

from tennis_poc.core.shot_detector import Shot
from tennis_poc.config import LANDMARKS


def classify_shot(landmarks, shot, dominant_hand="right"):
    """Returns 'forehand' or 'backhand'.

    Uses the wrist position relative to the shoulder midline at the peak frame
    to determine shot type. For a right-handed player, the wrist being to the
    left of the midline indicates a forehand.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        dominant_hand: "right" or "left".

    Returns:
        "forehand" or "backhand".
    """
    peak = shot.peak_frame
    l_shoulder_x = landmarks[peak, LANDMARKS["left_shoulder"], 0]
    r_shoulder_x = landmarks[peak, LANDMARKS["right_shoulder"], 0]
    midline_x = (l_shoulder_x + r_shoulder_x) / 2

    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_x = landmarks[peak, wrist_idx, 0]

    if dominant_hand == "right":
        return "forehand" if wrist_x < midline_x else "backhand"
    else:
        return "forehand" if wrist_x > midline_x else "backhand"


def classify_shots(landmarks, shots, dominant_hand="right"):
    """Classify a list of shots as forehand or backhand.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shots: List of Shot dataclass instances.
        dominant_hand: "right" or "left".

    Returns:
        List of "forehand" or "backhand" strings.
    """
    return [classify_shot(landmarks, s, dominant_hand) for s in shots]
