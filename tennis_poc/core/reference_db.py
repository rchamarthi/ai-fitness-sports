"""Reference angle database for tennis shot form evaluation."""

from pathlib import Path
from typing import Optional

import yaml

_DEFAULT_YAML_PATH = Path(__file__).resolve().parent.parent / "data" / "reference_angles.yaml"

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

GENERIC_TO_SIDED = {
    "elbow_angle": ("right_elbow_angle", "left_elbow_angle"),
    "shoulder_angle": ("right_shoulder_angle", "left_shoulder_angle"),
    "knee_angle": ("right_knee_angle", "left_knee_angle"),
    "hip_angle": ("right_hip_angle", "left_hip_angle"),
}

_cache = {}


def load_reference_angles(path=None):
    """Load reference angles from YAML file, with caching."""
    resolved = str(path) if path else str(_DEFAULT_YAML_PATH)
    if resolved in _cache:
        return _cache[resolved]
    with open(resolved) as f:
        data = yaml.safe_load(f)
    _cache[resolved] = data
    return data


def get_reference(shot_type, phase, joint, path=None):
    """Get (min, max) reference angle for a specific shot/phase/joint.

    Returns:
        Tuple of (min_angle, max_angle) or None if not found.
    """
    data = load_reference_angles(path)
    try:
        entry = data[shot_type][phase][joint]
        return (float(entry["min"]), float(entry["max"]))
    except (KeyError, TypeError):
        return None


def clear_cache():
    """Clear the reference angle cache."""
    _cache.clear()
