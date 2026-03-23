"""Tennis reference angles database.

Loads reference angle ranges for correct form at each shot phase,
and provides lookup utilities for form comparison.
"""

from pathlib import Path
from typing import Optional

import yaml

# Default path to the reference angles YAML file
_DEFAULT_YAML_PATH = Path(__file__).resolve().parent.parent / "data" / "reference_angles.yaml"

# MediaPipe landmark indices used for joint angle computation.
# Each entry maps a joint name to a tuple of (landmark_a, landmark_b, landmark_c)
# where the angle is measured at landmark_b, formed by the vectors b->a and b->c.
#
# Landmark indices (right side; mirror for left):
#   11/12 = left/right shoulder
#   13/14 = left/right elbow
#   15/16 = left/right wrist
#   23/24 = left/right hip
#   25/26 = left/right knee
#   27/28 = left/right ankle
JOINT_DEFINITIONS: dict[str, tuple[int, int, int]] = {
    "right_elbow_angle": (12, 14, 16),       # shoulder - elbow - wrist
    "left_elbow_angle": (11, 13, 15),         # shoulder - elbow - wrist
    "right_shoulder_angle": (24, 12, 14),     # hip - shoulder - elbow
    "left_shoulder_angle": (23, 11, 13),      # hip - shoulder - elbow
    "right_knee_angle": (24, 26, 28),         # hip - knee - ankle
    "left_knee_angle": (23, 25, 27),          # hip - knee - ankle
    "right_hip_angle": (12, 24, 26),          # shoulder - hip - knee
    "left_hip_angle": (11, 23, 25),           # shoulder - hip - knee
}

# Mapping from generic joint names (used in reference YAML) to side-specific names
GENERIC_TO_SIDED: dict[str, tuple[str, str]] = {
    "elbow_angle": ("right_elbow_angle", "left_elbow_angle"),
    "shoulder_angle": ("right_shoulder_angle", "left_shoulder_angle"),
    "knee_angle": ("right_knee_angle", "left_knee_angle"),
    "hip_angle": ("right_hip_angle", "left_hip_angle"),
}

# Cache for loaded reference data
_cache: dict[str, dict] = {}


def load_reference_angles(path: Optional[str] = None) -> dict:
    """Load reference angles from YAML file.

    Args:
        path: Path to YAML file. If None, uses the default file
              in tennis_poc/data/reference_angles.yaml.

    Returns:
        Nested dict: shot_type -> phase -> joint -> {min, max, description}.
    """
    resolved = str(path) if path else str(_DEFAULT_YAML_PATH)

    if resolved in _cache:
        return _cache[resolved]

    with open(resolved, "r") as f:
        data = yaml.safe_load(f)

    _cache[resolved] = data
    return data


def get_reference(
    shot_type: str,
    phase: str,
    joint: str,
    path: Optional[str] = None,
) -> Optional[tuple[float, float]]:
    """Look up the reference angle range for a specific shot/phase/joint.

    Args:
        shot_type: One of 'forehand', 'backhand', 'serve'.
        phase: One of 'prep', 'contact', 'follow_through'.
        joint: Joint name, e.g. 'elbow_angle', 'shoulder_angle'.
        path: Optional path to YAML file.

    Returns:
        Tuple of (min_angle, max_angle) in degrees, or None if not found.
    """
    data = load_reference_angles(path)
    try:
        entry = data[shot_type][phase][joint]
        return (float(entry["min"]), float(entry["max"]))
    except (KeyError, TypeError):
        return None


def clear_cache() -> None:
    """Clear the loaded reference data cache."""
    _cache.clear()
