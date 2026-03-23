"""Reference angle database for tennis shot form analysis."""

import os
from functools import lru_cache
from pathlib import Path

import yaml


# Joint definitions: maps joint name -> (landmark_a, landmark_b, landmark_c)
# Angle is computed at landmark_b (the vertex)
JOINT_DEFINITIONS = {
    "right_elbow_angle": (12, 14, 16),
    "left_elbow_angle": (11, 13, 15),
    "right_shoulder_angle": (24, 12, 14),
    "left_shoulder_angle": (23, 11, 13),
    "right_knee_angle": (24, 26, 28),
    "left_knee_angle": (23, 25, 27),
    "right_hip_angle": (12, 24, 26),
    "left_hip_angle": (11, 23, 25),
}

# Map generic joint names (used in YAML) to sided versions
GENERIC_TO_SIDED = {
    "elbow_angle": ("right_elbow_angle", "left_elbow_angle"),
    "shoulder_angle": ("right_shoulder_angle", "left_shoulder_angle"),
    "knee_angle": ("right_knee_angle", "left_knee_angle"),
    "hip_angle": ("right_hip_angle", "left_hip_angle"),
}

_DEFAULT_YAML = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "reference_angles.yaml"
)


@lru_cache(maxsize=4)
def load_reference_angles(path: str | None = None) -> dict:
    """Load reference angle ranges from YAML file.

    Args:
        path: Path to YAML file. Defaults to data/reference_angles.yaml.

    Returns:
        Nested dict: shot_type -> phase -> joint -> {min, max, description}
    """
    yaml_path = path or _DEFAULT_YAML
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def get_reference(
    shot_type: str, phase: str, joint: str, path: str | None = None
) -> tuple[float, float] | None:
    """Get reference angle range for a specific shot/phase/joint.

    Args:
        shot_type: e.g. "forehand", "backhand", "serve"
        phase: e.g. "prep", "contact", "follow_through"
        joint: e.g. "elbow_angle", "shoulder_angle"
        path: Optional path to YAML file.

    Returns:
        (min_angle, max_angle) tuple, or None if not found.
    """
    data = load_reference_angles(path)
    try:
        entry = data[shot_type][phase][joint]
        return (entry["min"], entry["max"])
    except (KeyError, TypeError):
        return None


def clear_cache():
    """Clear the cached reference angle data."""
    load_reference_angles.cache_clear()
