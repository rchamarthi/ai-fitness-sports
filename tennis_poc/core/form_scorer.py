"""Score tennis shot form by comparing observed joint angles to reference ranges."""

from dataclasses import dataclass, field

import numpy as np

from tennis_poc.core.joint_angles import angle_between_points
from tennis_poc.core.phase_segmenter import segment_phases, ShotPhases
from tennis_poc.core.reference_db import (
    get_reference,
    JOINT_DEFINITIONS,
    GENERIC_TO_SIDED,
)
from tennis_poc.core.shot_detector import Shot

DEVIATION_SCALING = 2.0
PHASE_WEIGHTS = {"prep": 0.25, "contact": 0.50, "follow_through": 0.25}


@dataclass
class JointScore:
    """Score for a single joint in a single phase."""
    joint_name: str
    observed_angle: float
    ref_min: float
    ref_max: float
    deviation: float
    score: float


@dataclass
class PhaseScore:
    """Aggregated score for one phase of a shot."""
    phase_name: str
    joint_scores: list[JointScore]
    phase_score: float


@dataclass
class ShotScore:
    """Overall form score for a complete shot."""
    shot_type: str
    phases: list[PhaseScore]
    overall_score: float
    deviations: list[str]


def _measure_joint_angle(landmarks_frame: np.ndarray, joint_name: str) -> float:
    """Measure the angle for a named joint at a single frame."""
    a_idx, b_idx, c_idx = JOINT_DEFINITIONS[joint_name]
    a = landmarks_frame[a_idx, :3]
    b = landmarks_frame[b_idx, :3]
    c = landmarks_frame[c_idx, :3]
    return angle_between_points(a, b, c)


def _score_deviation(observed: float, ref_min: float, ref_max: float) -> tuple[float, float]:
    """Compute deviation and score (0-100) for an observed angle vs reference range.

    Returns:
        (deviation_degrees, score_0_to_100)
    """
    if ref_min <= observed <= ref_max:
        return 0.0, 100.0
    if observed < ref_min:
        deviation = ref_min - observed
    else:
        deviation = observed - ref_max
    # Score decreases with deviation; scaling factor controls sensitivity
    score = max(0.0, 100.0 - deviation * DEVIATION_SCALING)
    return deviation, score


def _score_phase(
    landmarks: np.ndarray,
    phase_name: str,
    phase_range,
    shot_type: str,
    dominant_hand: str,
) -> PhaseScore:
    """Score all joints for a single phase."""
    side = "right" if dominant_hand == "right" else "left"
    joint_scores = []

    for generic_joint in ["elbow_angle", "shoulder_angle", "knee_angle", "hip_angle"]:
        ref = get_reference(shot_type, phase_name, generic_joint)
        if ref is None:
            continue
        ref_min, ref_max = ref

        # Use the dominant-side joint
        sided_joints = GENERIC_TO_SIDED[generic_joint]
        sided_joint = sided_joints[0] if side == "right" else sided_joints[1]

        # Average the angle across all frames in the phase
        angles = []
        for f in range(phase_range.start, phase_range.end + 1):
            if f < len(landmarks):
                angles.append(_measure_joint_angle(landmarks[f], sided_joint))
        if not angles:
            continue
        observed = float(np.mean(angles))
        deviation, score = _score_deviation(observed, ref_min, ref_max)

        joint_scores.append(JointScore(
            joint_name=generic_joint,
            observed_angle=round(observed, 1),
            ref_min=ref_min,
            ref_max=ref_max,
            deviation=round(deviation, 1),
            score=round(score, 1),
        ))

    if joint_scores:
        phase_score = float(np.mean([js.score for js in joint_scores]))
    else:
        phase_score = 100.0

    return PhaseScore(
        phase_name=phase_name,
        joint_scores=joint_scores,
        phase_score=round(phase_score, 1),
    )


def score_shot(
    landmarks: np.ndarray,
    shot: Shot,
    shot_type: str,
    fps: float,
    dominant_hand: str = "right",
) -> ShotScore:
    """Score the form of a single shot.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: Detected shot boundaries.
        shot_type: 'forehand', 'backhand', or 'serve'.
        fps: Video frames per second.
        dominant_hand: 'right' or 'left'.

    Returns:
        ShotScore with per-phase and overall scores.
    """
    phases = segment_phases(landmarks, shot, fps, dominant_hand)

    phase_scores = []
    for phase_name, phase_range in [
        ("prep", phases.prep),
        ("contact", phases.contact),
        ("follow_through", phases.follow_through),
    ]:
        ps = _score_phase(landmarks, phase_name, phase_range, shot_type, dominant_hand)
        phase_scores.append(ps)

    # Weighted overall score
    overall = sum(
        ps.phase_score * PHASE_WEIGHTS[ps.phase_name]
        for ps in phase_scores
    )

    # Collect notable deviations
    deviations = []
    for ps in phase_scores:
        for js in ps.joint_scores:
            if js.deviation > 0:
                direction = "under" if js.observed_angle < js.ref_min else "over"
                deviations.append(
                    f"{js.joint_name} at {ps.phase_name}: "
                    f"{js.observed_angle:.0f}° ({direction} by {js.deviation:.0f}°, "
                    f"ref {js.ref_min:.0f}-{js.ref_max:.0f}°)"
                )

    return ShotScore(
        shot_type=shot_type,
        phases=phase_scores,
        overall_score=round(overall, 1),
        deviations=deviations,
    )


def score_shots(
    landmarks: np.ndarray,
    shots: list[Shot],
    shot_types: list[str],
    fps: float,
    dominant_hand: str = "right",
) -> list[ShotScore]:
    """Score form for a list of detected shots.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of detected shots.
        shot_types: Corresponding shot type for each shot.
        fps: Frames per second.
        dominant_hand: 'right' or 'left'.

    Returns:
        List of ShotScore objects.
    """
    return [
        score_shot(landmarks, shot, stype, fps, dominant_hand)
        for shot, stype in zip(shots, shot_types)
    ]
