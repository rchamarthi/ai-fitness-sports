"""Tests for tennis reference angles database."""

import pytest

from tennis_poc.core.reference_db import (
    JOINT_DEFINITIONS,
    clear_cache,
    get_reference,
    load_reference_angles,
)

SHOT_TYPES = ["forehand", "backhand", "serve"]
PHASES = ["prep", "contact", "follow_through"]
KEY_JOINTS = ["elbow_angle", "shoulder_angle", "knee_angle", "hip_angle", "trunk_rotation"]


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear cache before each test to ensure fresh loads."""
    clear_cache()
    yield
    clear_cache()


class TestYAMLLoading:
    """Test that the YAML file loads correctly."""

    def test_loads_without_error(self):
        data = load_reference_angles()
        assert isinstance(data, dict)
        assert len(data) > 0

    def test_all_shot_types_present(self):
        data = load_reference_angles()
        for shot_type in SHOT_TYPES:
            assert shot_type in data, f"Missing shot type: {shot_type}"

    def test_all_phases_present_for_each_shot(self):
        data = load_reference_angles()
        for shot_type in SHOT_TYPES:
            for phase in PHASES:
                assert phase in data[shot_type], (
                    f"Missing phase '{phase}' for shot type '{shot_type}'"
                )

    def test_all_key_joints_have_ranges(self):
        data = load_reference_angles()
        for shot_type in SHOT_TYPES:
            for phase in PHASES:
                for joint in KEY_JOINTS:
                    assert joint in data[shot_type][phase], (
                        f"Missing joint '{joint}' in {shot_type}/{phase}"
                    )
                    entry = data[shot_type][phase][joint]
                    assert "min" in entry, f"Missing 'min' for {shot_type}/{phase}/{joint}"
                    assert "max" in entry, f"Missing 'max' for {shot_type}/{phase}/{joint}"


class TestAngleRanges:
    """Test that angle ranges are valid."""

    def test_min_less_than_max(self):
        data = load_reference_angles()
        for shot_type in SHOT_TYPES:
            for phase in PHASES:
                for joint in KEY_JOINTS:
                    entry = data[shot_type][phase][joint]
                    assert entry["min"] < entry["max"], (
                        f"min >= max for {shot_type}/{phase}/{joint}: "
                        f"{entry['min']} >= {entry['max']}"
                    )

    def test_angles_within_0_to_180(self):
        data = load_reference_angles()
        for shot_type in SHOT_TYPES:
            for phase in PHASES:
                for joint in KEY_JOINTS:
                    entry = data[shot_type][phase][joint]
                    assert 0 <= entry["min"] <= 180, (
                        f"min out of range for {shot_type}/{phase}/{joint}: {entry['min']}"
                    )
                    assert 0 <= entry["max"] <= 180, (
                        f"max out of range for {shot_type}/{phase}/{joint}: {entry['max']}"
                    )


class TestJointDefinitions:
    """Test JOINT_DEFINITIONS mapping."""

    def test_has_expected_joints(self):
        expected = [
            "right_elbow_angle", "left_elbow_angle",
            "right_shoulder_angle", "left_shoulder_angle",
            "right_knee_angle", "left_knee_angle",
            "right_hip_angle", "left_hip_angle",
        ]
        for joint_name in expected:
            assert joint_name in JOINT_DEFINITIONS, f"Missing joint: {joint_name}"

    def test_tuples_have_three_landmarks(self):
        for joint_name, landmarks in JOINT_DEFINITIONS.items():
            assert isinstance(landmarks, tuple), f"{joint_name} is not a tuple"
            assert len(landmarks) == 3, f"{joint_name} does not have 3 landmarks"

    def test_landmark_indices_are_valid(self):
        # MediaPipe pose has 33 landmarks (indices 0-32)
        for joint_name, landmarks in JOINT_DEFINITIONS.items():
            for idx in landmarks:
                assert isinstance(idx, int), f"Non-int index in {joint_name}"
                assert 0 <= idx <= 32, f"Invalid landmark index {idx} in {joint_name}"

    def test_correct_landmark_tuples(self):
        # Verify specific landmark assignments match MediaPipe conventions
        assert JOINT_DEFINITIONS["right_elbow_angle"] == (12, 14, 16)
        assert JOINT_DEFINITIONS["left_elbow_angle"] == (11, 13, 15)
        assert JOINT_DEFINITIONS["right_shoulder_angle"] == (24, 12, 14)
        assert JOINT_DEFINITIONS["left_shoulder_angle"] == (23, 11, 13)
        assert JOINT_DEFINITIONS["right_knee_angle"] == (24, 26, 28)
        assert JOINT_DEFINITIONS["left_knee_angle"] == (23, 25, 27)
        assert JOINT_DEFINITIONS["right_hip_angle"] == (12, 24, 26)
        assert JOINT_DEFINITIONS["left_hip_angle"] == (11, 23, 25)


class TestGetReference:
    """Test the get_reference lookup function."""

    def test_returns_tuple_for_valid_query(self):
        result = get_reference("forehand", "contact", "elbow_angle")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_returns_correct_values(self):
        result = get_reference("forehand", "contact", "elbow_angle")
        assert result == (140.0, 170.0)

    def test_returns_none_for_invalid_shot_type(self):
        result = get_reference("dropshot", "contact", "elbow_angle")
        assert result is None

    def test_returns_none_for_invalid_phase(self):
        result = get_reference("forehand", "windup", "elbow_angle")
        assert result is None

    def test_returns_none_for_invalid_joint(self):
        result = get_reference("forehand", "contact", "wrist_angle")
        assert result is None

    def test_all_shot_phase_joint_combos_return_tuples(self):
        for shot_type in SHOT_TYPES:
            for phase in PHASES:
                for joint in KEY_JOINTS:
                    result = get_reference(shot_type, phase, joint)
                    assert result is not None, (
                        f"None returned for valid query: {shot_type}/{phase}/{joint}"
                    )
                    min_val, max_val = result
                    assert min_val < max_val

    def test_serve_contact_shoulder_high(self):
        """Serve contact shoulder angle should be very high (arm raised)."""
        result = get_reference("serve", "contact", "shoulder_angle")
        assert result is not None
        assert result[0] >= 150, "Serve contact shoulder should be high"
