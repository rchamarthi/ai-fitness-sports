"""Reference angle database for tennis shot form evaluation.

Loads reference angle ranges from YAML and provides lookup functions
for comparing a player's joint angles against coaching benchmarks.
"""

import os

import yaml

from tennis_poc.config import LANDMARKS

# Joint angle definitions: maps joint name -> (a_idx, b_idx, c_idx) landmark indices.
# The angle is measured at b_idx, formed by the segments a-b and b-c.
JOINT_DEFINITIONS = {
    "right_elbow_angle": (LANDMARKS["right_shoulder"], LANDMARKS["right_elbow"], LANDMARKS["right_wrist"]),
    "left_elbow_angle": (LANDMARKS["left_shoulder"], LANDMARKS["left_elbow"], LANDMARKS["left_wrist"]),
    "right_shoulder_angle": (LANDMARKS["right_elbow"], LANDMARKS["right_shoulder"], LANDMARKS["right_hip"]),
    "left_shoulder_angle": (LANDMARKS["left_elbow"], LANDMARKS["left_shoulder"], LANDMARKS["left_hip"]),
    "right_knee_angle": (LANDMARKS["right_hip"], LANDMARKS["right_knee"], LANDMARKS["right_ankle"]),
    "left_knee_angle": (LANDMARKS["left_hip"], LANDMARKS["left_knee"], LANDMARKS["left_ankle"]),
    "right_hip_angle": (LANDMARKS["right_shoulder"], LANDMARKS["right_hip"], LANDMARKS["right_knee"]),
    "left_hip_angle": (LANDMARKS["left_shoulder"], LANDMARKS["left_hip"], LANDMARKS["left_knee"]),
}

# Maps generic joint name -> (right-side name, left-side name)
GENERIC_TO_SIDED = {
    "elbow_angle": ("right_elbow_angle", "left_elbow_angle"),
    "shoulder_angle": ("right_shoulder_angle", "left_shoulder_angle"),
    "knee_angle": ("right_knee_angle", "left_knee_angle"),
    "hip_angle": ("right_hip_angle", "left_hip_angle"),
}

_REFERENCE_DATA = None


def load_reference_angles():
    """Load reference angles from the YAML file.

    Returns:
        dict: Nested dict of shot_type -> phase -> joint -> (min, max).
    """
    global _REFERENCE_DATA
    if _REFERENCE_DATA is not None:
        return _REFERENCE_DATA

    yaml_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "reference_angles.yaml"
    )
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    # Convert lists to tuples for convenience
    data = {}
    for shot_type, phases in raw.items():
        data[shot_type] = {}
        for phase, joints in phases.items():
            data[shot_type][phase] = {}
            for joint, range_vals in joints.items():
                data[shot_type][phase][joint] = tuple(range_vals)

    _REFERENCE_DATA = data
    return data


def get_reference(shot_type, phase, joint):
    """Get the reference angle range for a specific shot type, phase, and joint.

    Args:
        shot_type: "forehand", "backhand", or "serve".
        phase: "preparation", "contact", or "follow_through".
        joint: Generic joint name like "elbow_angle".

    Returns:
        Tuple (min_angle, max_angle) or None if not found.
    """
    data = load_reference_angles()
    try:
        return data[shot_type][phase][joint]
    except KeyError:
        return None


def reset_cache():
    """Reset the cached reference data (useful for testing)."""
    global _REFERENCE_DATA
    _REFERENCE_DATA = None
