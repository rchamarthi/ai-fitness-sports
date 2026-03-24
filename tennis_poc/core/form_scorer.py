"""Score tennis shot form by comparing joint angles against reference ranges."""

from dataclasses import dataclass, field

import numpy as np

from tennis_poc.core.joint_angles import angle_between_points_series
from tennis_poc.core.phase_segmenter import segment_phases, ShotPhases
from tennis_poc.core.reference_db import (
    JOINT_DEFINITIONS,
    GENERIC_TO_SIDED,
    get_reference,
)
from tennis_poc.core.shot_detector import Shot


@dataclass
class AngleDeviation:
    """Deviation of a measured angle from the reference range."""
    joint: str
    phase: str
    measured_angle: float
    reference_range: tuple
    deviation: float  # 0 if within range, positive = degrees outside range

    @property
    def within_range(self):
        return self.deviation == 0.0


@dataclass
class PhaseScore:
    """Score for a single phase of a shot."""
    phase: str
    score: float  # 0-100
    deviations: list[AngleDeviation] = field(default_factory=list)


@dataclass
class ShotScore:
    """Overall form score for a shot."""
    overall_score: float  # 0-100
    phases: dict  # phase_name -> PhaseScore
    deviations: list[AngleDeviation] = field(default_factory=list)


def _compute_deviation(measured, ref_range):
    """Compute how far a measured angle is from the reference range."""
    min_angle, max_angle = ref_range
    if measured < min_angle:
        return min_angle - measured
    elif measured > max_angle:
        return measured - max_angle
    return 0.0


def _score_from_deviation(deviation, max_penalty_degrees=45.0):
    """Convert a deviation in degrees to a 0-100 score.

    A deviation of 0 yields 100. A deviation >= max_penalty_degrees yields 0.
    """
    if deviation <= 0:
        return 100.0
    return max(0.0, 100.0 * (1.0 - deviation / max_penalty_degrees))


def score_shot(landmarks, shot, shot_type, fps, dominant_hand="right"):
    """Score a single shot's form against reference angles.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        shot_type: "forehand", "backhand", or "serve".
        fps: Frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotScore with overall_score, per-phase scores, and deviations.
    """
    phases = segment_phases(landmarks, shot, fps, dominant_hand)
    phase_map = {
        "preparation": phases.preparation,
        "contact": phases.contact,
        "follow_through": phases.follow_through,
    }

    all_deviations = []
    phase_scores = {}
    generic_joints = ["elbow_angle", "shoulder_angle", "knee_angle", "hip_angle"]

    for phase_name, phase_range in phase_map.items():
        phase_devs = []
        phase_joint_scores = []

        for generic_joint in generic_joints:
            ref = get_reference(shot_type, phase_name, generic_joint)
            if ref is None:
                continue

            # Get the sided joint definition
            hand_idx = 0 if dominant_hand == "right" else 1
            sided_joint = GENERIC_TO_SIDED[generic_joint][hand_idx]
            a_idx, b_idx, c_idx = JOINT_DEFINITIONS[sided_joint]

            # Compute mean angle during this phase
            start = phase_range.start_frame
            end = phase_range.end_frame + 1
            if start >= end or start >= landmarks.shape[0]:
                continue

            end = min(end, landmarks.shape[0])
            a = landmarks[start:end, a_idx, :3]
            b = landmarks[start:end, b_idx, :3]
            c = landmarks[start:end, c_idx, :3]

            angles = angle_between_points_series(a, b, c)
            measured = float(np.mean(angles))

            deviation = _compute_deviation(measured, ref)
            dev_obj = AngleDeviation(
                joint=generic_joint,
                phase=phase_name,
                measured_angle=measured,
                reference_range=ref,
                deviation=deviation,
            )
            phase_devs.append(dev_obj)
            all_deviations.append(dev_obj)
            phase_joint_scores.append(_score_from_deviation(deviation))

        phase_score_val = float(np.mean(phase_joint_scores)) if phase_joint_scores else 100.0
        phase_scores[phase_name] = PhaseScore(
            phase=phase_name,
            score=phase_score_val,
            deviations=phase_devs,
        )

    # Overall score is the mean of phase scores
    overall = float(np.mean([ps.score for ps in phase_scores.values()])) if phase_scores else 0.0

    return ShotScore(
        overall_score=overall,
        phases=phase_scores,
        deviations=all_deviations,
    )


def score_shots(landmarks, shots, shot_types, fps, dominant_hand="right"):
    """Score multiple shots.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shots: List of Shot instances.
        shot_types: List of shot type strings.
        fps: Frames per second.
        dominant_hand: "right" or "left".

    Returns:
        List of ShotScore instances.
    """
    return [
        score_shot(landmarks, shot, stype, fps, dominant_hand)
        for shot, stype in zip(shots, shot_types)
    ]
