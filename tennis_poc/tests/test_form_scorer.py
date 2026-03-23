"""Tests for form deviation scoring."""

import numpy as np
import pytest

from tennis_poc.core.form_scorer import (
    JointScore,
    PhaseScore,
    ShotScore,
    score_shot,
    score_shots,
    _compute_deviation,
    _joint_score,
    DEVIATION_SCALING,
)
from tennis_poc.core.reference_db import (
    JOINT_DEFINITIONS,
    GENERIC_TO_SIDED,
    load_reference_angles,
)
from tennis_poc.core.shot_detector import Shot


def _place_chain(landmarks, hip, shoulder, elbow, wrist, knee, ankle,
                  shoulder_angle_deg, elbow_angle_deg,
                  hip_angle_deg, knee_angle_deg,
                  side_x_sign=1.0):
    """Place a kinematic chain (shoulder->elbow->wrist, hip->knee->ankle)
    so that the resulting angles match the desired values.

    Builds outward from torso to avoid conflicting landmark positions.
    """
    seg = 0.15  # segment length

    # Positions (we build from the torso outward)
    hip_pos = landmarks[0, hip, :3].copy()
    shoulder_pos = landmarks[0, shoulder, :3].copy()

    # -- Arm chain: shoulder is the vertex for shoulder_angle (hip-shoulder-elbow) --
    # Direction from shoulder to hip (the "a" side of shoulder angle)
    sh_to_hip = hip_pos - shoulder_pos
    sh_to_hip_norm = sh_to_hip / (np.linalg.norm(sh_to_hip) + 1e-8)
    # Rotate by shoulder_angle to get elbow direction
    sa_rad = np.radians(shoulder_angle_deg)
    # Rotate sh_to_hip direction by shoulder_angle around z-axis
    cos_sa, sin_sa = np.cos(sa_rad), np.sin(sa_rad)
    elbow_dir = np.array([
        sh_to_hip_norm[0] * cos_sa - sh_to_hip_norm[1] * sin_sa,
        sh_to_hip_norm[0] * sin_sa + sh_to_hip_norm[1] * cos_sa,
        0
    ])
    elbow_pos = shoulder_pos + elbow_dir * seg

    # -- Elbow angle (shoulder-elbow-wrist) --
    el_to_sh = shoulder_pos - elbow_pos
    el_to_sh_norm = el_to_sh / (np.linalg.norm(el_to_sh) + 1e-8)
    ea_rad = np.radians(elbow_angle_deg)
    cos_ea, sin_ea = np.cos(ea_rad), np.sin(ea_rad)
    wrist_dir = np.array([
        el_to_sh_norm[0] * cos_ea - el_to_sh_norm[1] * sin_ea,
        el_to_sh_norm[0] * sin_ea + el_to_sh_norm[1] * cos_ea,
        0
    ])
    wrist_pos = elbow_pos + wrist_dir * seg

    # -- Leg chain: hip is the vertex for hip_angle (shoulder-hip-knee) --
    hip_to_sh = shoulder_pos - hip_pos
    hip_to_sh_norm = hip_to_sh / (np.linalg.norm(hip_to_sh) + 1e-8)
    ha_rad = np.radians(hip_angle_deg)
    cos_ha, sin_ha = np.cos(ha_rad), np.sin(ha_rad)
    knee_dir = np.array([
        hip_to_sh_norm[0] * cos_ha - hip_to_sh_norm[1] * sin_ha,
        hip_to_sh_norm[0] * sin_ha + hip_to_sh_norm[1] * cos_ha,
        0
    ])
    knee_pos = hip_pos + knee_dir * seg

    # -- Knee angle (hip-knee-ankle) --
    kn_to_hip = hip_pos - knee_pos
    kn_to_hip_norm = kn_to_hip / (np.linalg.norm(kn_to_hip) + 1e-8)
    ka_rad = np.radians(knee_angle_deg)
    cos_ka, sin_ka = np.cos(ka_rad), np.sin(ka_rad)
    ankle_dir = np.array([
        kn_to_hip_norm[0] * cos_ka - kn_to_hip_norm[1] * sin_ka,
        kn_to_hip_norm[0] * sin_ka + kn_to_hip_norm[1] * cos_ka,
        0
    ])
    ankle_pos = knee_pos + ankle_dir * seg

    # Apply to all frames
    landmarks[:, elbow, :3] = elbow_pos
    landmarks[:, wrist, :3] = wrist_pos
    landmarks[:, knee, :3] = knee_pos
    landmarks[:, ankle, :3] = ankle_pos


def _make_landmarks(num_frames, target_angles=None):
    """Create synthetic landmarks that produce specific joint angles.

    Args:
        num_frames: Number of frames to generate.
        target_angles: Dict with keys from {elbow_angle, shoulder_angle,
                       knee_angle, hip_angle} -> desired angle in degrees.
                       Applied to both sides. If None, uses mid-range defaults.

    Returns:
        Landmarks array of shape (num_frames, 33, 4).
    """
    landmarks = np.zeros((num_frames, 33, 4))
    landmarks[:, :, 3] = 1.0  # visibility

    # Set torso anchor positions (these stay fixed)
    landmarks[:, 11, :3] = [0.6, 0.3, 0]   # left_shoulder
    landmarks[:, 12, :3] = [0.4, 0.3, 0]   # right_shoulder
    landmarks[:, 23, :3] = [0.55, 0.6, 0]  # left_hip
    landmarks[:, 24, :3] = [0.45, 0.6, 0]  # right_hip

    # Default angles (within typical reference ranges)
    defaults = {
        "elbow_angle": 150.0,
        "shoulder_angle": 90.0,
        "knee_angle": 160.0,
        "hip_angle": 165.0,
    }
    if target_angles:
        defaults.update(target_angles)

    # Place right side chain
    _place_chain(
        landmarks,
        hip=24, shoulder=12, elbow=14, wrist=16, knee=26, ankle=28,
        shoulder_angle_deg=defaults["shoulder_angle"],
        elbow_angle_deg=defaults["elbow_angle"],
        hip_angle_deg=defaults["hip_angle"],
        knee_angle_deg=defaults["knee_angle"],
    )

    # Place left side chain
    _place_chain(
        landmarks,
        hip=23, shoulder=11, elbow=13, wrist=15, knee=25, ankle=27,
        shoulder_angle_deg=defaults["shoulder_angle"],
        elbow_angle_deg=defaults["elbow_angle"],
        hip_angle_deg=defaults["hip_angle"],
        knee_angle_deg=defaults["knee_angle"],
        side_x_sign=-1.0,
    )

    # Add wrist velocity peak in the middle for phase segmentation
    mid = num_frames // 2
    for f in range(num_frames):
        t = (f - mid) / max(num_frames, 1)
        displacement = 0.02 * np.exp(-8 * t * t) * np.sign(f - mid + 0.5)
        landmarks[f, 16, 0] += displacement
        landmarks[f, 15, 0] -= displacement

    return landmarks


def _make_shot(start=0, end=29, peak=15):
    """Create a simple Shot object."""
    return Shot(
        start_frame=start,
        end_frame=end,
        peak_frame=peak,
        peak_velocity=1.0,
        confidence=0.9,
    )


class TestDeviation:
    """Test the deviation computation."""

    def test_within_range_no_deviation(self):
        assert _compute_deviation(100, 80, 120) == 0.0

    def test_at_min_bound_no_deviation(self):
        assert _compute_deviation(80, 80, 120) == 0.0

    def test_at_max_bound_no_deviation(self):
        assert _compute_deviation(120, 80, 120) == 0.0

    def test_below_range(self):
        assert _compute_deviation(70, 80, 120) == 10.0

    def test_above_range(self):
        assert _compute_deviation(130, 80, 120) == 10.0

    def test_far_below_range(self):
        assert _compute_deviation(30, 80, 120) == 50.0


class TestJointScore:
    """Test joint score computation."""

    def test_perfect_score(self):
        assert _joint_score(0.0) == 100.0

    def test_small_deviation(self):
        score = _joint_score(5.0)
        assert 85 <= score <= 95

    def test_large_deviation(self):
        score = _joint_score(40.0)
        assert score < 30

    def test_extreme_deviation_floors_at_zero(self):
        assert _joint_score(100.0) == 0.0

    def test_score_always_non_negative(self):
        assert _joint_score(999.0) == 0.0


class TestScoreShot:
    """Test full shot scoring."""

    def test_perfect_form_scores_high(self):
        """Angles within reference ranges should score > 90."""
        ref = load_reference_angles()
        # Find midpoints that work across all phases for forehand
        # Use the intersection of all phase ranges for each joint
        all_phases = ref["forehand"]
        joint_ranges = {}
        for phase_name, joints in all_phases.items():
            for joint, entry in joints.items():
                if joint == "trunk_rotation":
                    continue
                if joint not in joint_ranges:
                    joint_ranges[joint] = (entry["min"], entry["max"])
                else:
                    lo, hi = joint_ranges[joint]
                    joint_ranges[joint] = (max(lo, entry["min"]), min(hi, entry["max"]))

        # Use midpoints of the intersected ranges
        angles = {}
        for joint, (lo, hi) in joint_ranges.items():
            if lo <= hi:
                angles[joint] = (lo + hi) / 2.0

        landmarks = _make_landmarks(30, angles)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0, "right")

        assert isinstance(result, ShotScore)
        assert result.overall_score > 90

    def test_bad_form_scores_low(self):
        """Angles far outside reference ranges should score < 50."""
        bad_angles = {
            "elbow_angle": 10.0,
            "shoulder_angle": 10.0,
            "knee_angle": 10.0,
            "hip_angle": 10.0,
        }

        landmarks = _make_landmarks(30, bad_angles)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0, "right")

        assert result.overall_score < 50

    def test_good_form_beats_bad_form(self):
        """Good form should score higher than bad form."""
        good_angles = {
            "elbow_angle": 155.0,
            "shoulder_angle": 90.0,
            "knee_angle": 155.0,
            "hip_angle": 165.0,
        }
        bad_angles = {
            "elbow_angle": 10.0,
            "shoulder_angle": 10.0,
            "knee_angle": 10.0,
            "hip_angle": 10.0,
        }

        good_landmarks = _make_landmarks(30, good_angles)
        bad_landmarks = _make_landmarks(30, bad_angles)
        shot = _make_shot()

        good_score = score_shot(good_landmarks, shot, "forehand", 30.0)
        bad_score = score_shot(bad_landmarks, shot, "forehand", 30.0)

        assert good_score.overall_score > bad_score.overall_score

    def test_deviation_zero_when_within_range(self):
        """Per-joint deviation should be 0 when angle is within range."""
        ref = load_reference_angles()
        # Use angles that are within the contact phase reference ranges
        contact_refs = ref["forehand"]["contact"]
        angles = {}
        for joint, entry in contact_refs.items():
            if joint == "trunk_rotation":
                continue
            angles[joint] = (entry["min"] + entry["max"]) / 2.0

        landmarks = _make_landmarks(30, angles)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0)

        # Contact phase should have zero deviations for joints we set
        contact_phase = [p for p in result.phases if p.phase_name == "contact"][0]
        for js in contact_phase.joint_scores:
            assert js.deviation == 0.0, (
                f"{js.joint_name}: deviation={js.deviation}, "
                f"observed={js.observed_angle}, ref={js.ref_min}-{js.ref_max}"
            )

    def test_overall_score_in_range(self):
        """Overall score should always be between 0 and 100."""
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0)

        assert 0 <= result.overall_score <= 100

    def test_shot_score_has_three_phases(self):
        """Result should have prep, contact, and follow_through phases."""
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0)

        phase_names = {p.phase_name for p in result.phases}
        assert phase_names == {"prep", "contact", "follow_through"}

    def test_shot_type_preserved(self):
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "serve", 30.0)
        assert result.shot_type == "serve"

    def test_deviations_list(self):
        """Deviations should be a list of strings describing top issues."""
        bad_angles = {
            "elbow_angle": 10.0,
            "shoulder_angle": 10.0,
            "knee_angle": 10.0,
            "hip_angle": 10.0,
        }
        landmarks = _make_landmarks(30, bad_angles)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0)

        assert isinstance(result.deviations, list)
        # With bad angles, there should be deviations
        assert len(result.deviations) > 0
        assert all(isinstance(d, str) for d in result.deviations)


class TestScoreShots:
    """Test scoring multiple shots."""

    def test_multiple_shots(self):
        """score_shots should return one ShotScore per shot."""
        landmarks = _make_landmarks(90)
        shots = [
            _make_shot(0, 29, 15),
            _make_shot(30, 59, 45),
            _make_shot(60, 89, 75),
        ]
        types = ["forehand", "backhand", "serve"]

        results = score_shots(landmarks, shots, types, 30.0)

        assert len(results) == 3
        assert results[0].shot_type == "forehand"
        assert results[1].shot_type == "backhand"
        assert results[2].shot_type == "serve"
        for r in results:
            assert 0 <= r.overall_score <= 100

    def test_mismatched_lengths_raises(self):
        """score_shots should raise if shots and types have different lengths."""
        landmarks = _make_landmarks(30)
        shots = [_make_shot()]
        types = ["forehand", "backhand"]

        with pytest.raises(ValueError):
            score_shots(landmarks, shots, types, 30.0)


class TestBackhandAndServe:
    """Ensure scoring works for all shot types."""

    def test_backhand_scoring(self):
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "backhand", 30.0)
        assert 0 <= result.overall_score <= 100

    def test_serve_scoring(self):
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "serve", 30.0)
        assert 0 <= result.overall_score <= 100

    def test_left_handed(self):
        landmarks = _make_landmarks(30)
        shot = _make_shot()
        result = score_shot(landmarks, shot, "forehand", 30.0, "left")
        assert 0 <= result.overall_score <= 100
