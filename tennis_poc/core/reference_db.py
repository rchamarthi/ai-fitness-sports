"""Reference angle database for tennis shot form analysis.

Loads reference angle ranges from YAML and provides lookup by shot type,
phase, and joint.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml


# Joint definitions: maps joint name -> (landmark_a, landmark_b, landmark_c)
# The angle is measured at landmark_b.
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

# Mapping from generic joint name to (right, left) sided variants
GENERIC_TO_SIDED = {
    "elbow_angle": ("right_elbow_angle", "left_elbow_angle"),
    "shoulder_angle": ("right_shoulder_angle", "left_shoulder_angle"),
    "knee_angle": ("right_knee_angle", "left_knee_angle"),
    "hip_angle": ("right_hip_angle", "left_hip_angle"),
}

_DEFAULT_YAML = Path(__file__).parent.parent / "data" / "reference_angles.yaml"

_cache: dict[str, dict] = {}


def _load_yaml(path: Path) -> dict:
    """Load and cache the reference angles YAML."""
    key = str(path)
    if key not in _cache:
        with open(path, "r") as f:
            _cache[key] = yaml.safe_load(f)
    return _cache[key]


def get_reference(
    shot_type: str,
    phase: str,
    joint: str,
    path: Optional[str] = None,
) -> tuple[float, float] | None:
    """Look up the reference angle range for a given shot, phase, and joint.

    Args:
        shot_type: e.g. "forehand", "backhand", "serve".
        phase: e.g. "prep", "contact", "follow_through".
        joint: e.g. "elbow_angle", "right_elbow_angle".
        path: Optional path to reference YAML file. Uses default if None.

    Returns:
        (min_angle, max_angle) tuple if found, else None.
    """
    yaml_path = Path(path) if path else _DEFAULT_YAML
    if not yaml_path.exists():
        return None

    data = _load_yaml(yaml_path)

    shot_data = data.get(shot_type)
    if shot_data is None:
        return None

    phase_data = shot_data.get(phase)
    if phase_data is None:
        return None

    joint_data = phase_data.get(joint)
    if joint_data is None:
        return None

    return (float(joint_data["min"]), float(joint_data["max"]))
