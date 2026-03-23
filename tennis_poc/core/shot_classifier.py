"""Classify tennis shots as forehand or backhand based on arm geometry."""

import numpy as np

from tennis_poc.config import LANDMARKS
from tennis_poc.core.shot_detector import Shot


def classify_shot(
    landmarks: np.ndarray,
    shot: Shot,
    dominant_hand: str = "right",
) -> str:
    """Classify a single shot as forehand or backhand.

    At the peak frame (contact point), checks whether the dominant wrist is on
    the forehand side (same side as dominant hand) or backhand side (crossed
    over the body midline) relative to the torso.

    The body midline is defined as the midpoint between left and right
    shoulders.  For a right-handed player, if the wrist x-coordinate is to
    the right of the midline it is a forehand; to the left is a backhand.
    For a left-handed player the logic is mirrored.

    Note: MediaPipe uses a coordinate system where x increases to the right
    in the image. Because the camera typically faces the player, the player's
    right side appears on the *left* of the image (lower x). We therefore
    compare using the convention that "player-right" corresponds to *lower* x
    values and "player-left" to *higher* x values (mirrored image coords).

    Args:
        landmarks: Shape (num_frames, 33, 4) — x, y, z, visibility.
        shot: A detected Shot object with peak_frame.
        dominant_hand: "right" or "left".

    Returns:
        "forehand" or "backhand".
    """
    frame = landmarks[shot.peak_frame]  # (33, 4)

    # Shoulder positions to define body midline
    left_shoulder_x = frame[LANDMARKS["left_shoulder"], 0]
    right_shoulder_x = frame[LANDMARKS["right_shoulder"], 0]
    midline_x = (left_shoulder_x + right_shoulder_x) / 2.0

    # Dominant wrist position
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_x = frame[wrist_idx, 0]

    # In MediaPipe image coordinates (camera facing player):
    #   Player's right side -> camera's left -> lower x
    #   Player's left side  -> camera's right -> higher x
    #
    # Right-handed forehand: wrist swings to player's right (lower x in image)
    # Left-handed forehand:  wrist swings to player's left  (higher x in image)

    if dominant_hand == "right":
        # Forehand when wrist is on the player's right side (lower x)
        return "forehand" if wrist_x < midline_x else "backhand"
    else:
        # Left-handed: forehand when wrist is on the player's left side (higher x)
        return "forehand" if wrist_x > midline_x else "backhand"


def classify_shots(
    landmarks: np.ndarray,
    shots: list[Shot],
    dominant_hand: str = "right",
) -> list[str]:
    """Classify a list of shots as forehand or backhand.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of Shot objects.
        dominant_hand: "right" or "left".

    Returns:
        List of classification strings, one per shot.
    """
    return [classify_shot(landmarks, shot, dominant_hand) for shot in shots]
