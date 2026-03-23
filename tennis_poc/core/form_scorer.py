"""Form deviation scoring for tennis shots.

Compares observed joint angles against reference ranges to produce
a 0-100 form score per joint, per phase, and overall.
"""

from dataclasses import dataclass, field

import numpy as np

from tennis_poc.core.joint_angles import angle_between_points
from tennis_poc.core.phase_segmenter import segment_phases, ShotPhases
from tennis_poc.core.reference_db import (
    JOINT_DEFINITIONS,
    GENERIC_TO_SIDED,
    load_reference_angles,
    get_reference,
)
from tennis_poc.core.shot_detector import Shot


# Scaling factor: each degree of deviation reduces score by this amount
DEVIATION_SCALING = 2.0

# Phase weights for overall score (contact weighted higher)
PHASE_WEIGHTS = {
    "prep": 0.25,
    "contact": 0.50,
    "follow_through": 0.25,
}


@dataclass
class JointScore:
    """Score for a single joint in a single phase."""
    joint_name: str
    observed_angle: float
    ref_min: float
    ref_max: float
    deviation: float  # 0 if within range, else distance to nearest bound
    score: float  # 0-100 for this joint


@dataclass
class PhaseScore:
    """Score for a single phase of a shot."""
    phase_name: str
    joint_scores: list[JointScore]
    phase_score: float  # 0-100, weighted average of joint scores


@dataclass
class ShotScore:
    """Overall score for a complete shot."""
    shot_type: str
    phases: list[PhaseScore]
    overall_score: float  # 0-100, weighted average of phase scores
    deviations: list[str] = field(default_factory=list)  # top issues


def _compute_deviation(observed: float, ref_min: float, ref_max: float) -> float:
    """Compute how far an observed angle is from the reference range.

    Returns 0 if within range, otherwise the distance to the nearest bound.
    """
    if ref_min <= observed <= ref_max:
        return 0.0
    return min(abs(observed - ref_min), abs(observed - ref_max))


def _joint_score(deviation: float, scaling: float = DEVIATION_SCALING) -> float:
    """Convert deviation to a 0-100 score."""
    return max(0.0, 100.0 - deviation * scaling)


def _get_observed_angle(
    landmarks: np.ndarray,
    frame_start: int,
    frame_end: int,
    joint_indices: tuple[int, int, int],
) -> float:
    """Compute the average observed angle for a joint across a frame range.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        frame_start: First frame (inclusive).
        frame_end: Last frame (inclusive).
        joint_indices: (landmark_a, landmark_b, landmark_c) for angle computation.

    Returns:
        Average angle in degrees across the frame range.
    """
    a_idx, b_idx, c_idx = joint_indices
    angles = []
    for f in range(frame_start, frame_end + 1):
        a = landmarks[f, a_idx, :3]
        b = landmarks[f, b_idx, :3]
        c = landmarks[f, c_idx, :3]
        angles.append(angle_between_points(a, b, c))
    if not angles:
        return 0.0
    return float(np.mean(angles))


def _score_phase(
    landmarks: np.ndarray,
    phase_name: str,
    frame_start: int,
    frame_end: int,
    shot_type: str,
    dominant_hand: str,
) -> PhaseScore:
    """Score all joints for a single phase.

    Args:
        landmarks: Full landmark array.
        phase_name: "prep", "contact", or "follow_through".
        frame_start: Phase start frame.
        frame_end: Phase end frame.
        shot_type: "forehand", "backhand", or "serve".
        dominant_hand: "right" or "left".

    Returns:
        PhaseScore with per-joint scores.
    """
    ref_data = load_reference_angles()
    joint_scores = []

    # Get the joints defined for this shot_type/phase in the reference
    phase_refs = ref_data.get(shot_type, {}).get(phase_name, {})

    for generic_joint, ref_entry in phase_refs.items():
        if generic_joint == "trunk_rotation":
            # Trunk rotation requires special handling; skip for now
            continue

        if generic_joint not in GENERIC_TO_SIDED:
            continue

        # Pick the sided joint based on dominant hand
        sided_joints = GENERIC_TO_SIDED[generic_joint]
        if dominant_hand == "right":
            sided_joint = sided_joints[0]  # right version
        else:
            sided_joint = sided_joints[1]  # left version

        if sided_joint not in JOINT_DEFINITIONS:
            continue

        joint_indices = JOINT_DEFINITIONS[sided_joint]
        ref_min = ref_entry["min"]
        ref_max = ref_entry["max"]

        observed = _get_observed_angle(
            landmarks, frame_start, frame_end, joint_indices
        )
        deviation = _compute_deviation(observed, ref_min, ref_max)
        score = _joint_score(deviation)

        joint_scores.append(JointScore(
            joint_name=sided_joint,
            observed_angle=round(observed, 1),
            ref_min=ref_min,
            ref_max=ref_max,
            deviation=round(deviation, 1),
            score=round(score, 1),
        ))

    # Phase score is average of joint scores
    if joint_scores:
        phase_score = float(np.mean([js.score for js in joint_scores]))
    else:
        phase_score = 100.0  # no joints to check = perfect

    return PhaseScore(
        phase_name=phase_name,
        joint_scores=joint_scores,
        phase_score=round(phase_score, 1),
    )


def _top_deviations(phases: list[PhaseScore], top_n: int = 3) -> list[str]:
    """Extract the top deviation issues across all phases."""
    all_joints = []
    for phase in phases:
        for js in phase.joint_scores:
            if js.deviation > 0:
                all_joints.append((js.deviation, phase.phase_name, js))

    # Sort by deviation descending
    all_joints.sort(key=lambda x: x[0], reverse=True)

    deviations = []
    for dev, phase_name, js in all_joints[:top_n]:
        direction = "too low" if js.observed_angle < js.ref_min else "too high"
        deviations.append(
            f"{js.joint_name} in {phase_name}: {js.observed_angle}deg "
            f"({direction}, ref {js.ref_min}-{js.ref_max}deg, "
            f"deviation {js.deviation}deg)"
        )
    return deviations


def score_shot(
    landmarks: np.ndarray,
    shot: Shot,
    shot_type: str,
    fps: float,
    dominant_hand: str = "right",
) -> ShotScore:
    """Score the form of a single tennis shot.

    Segments the shot into phases, computes observed joint angles,
    compares against reference ranges, and produces scores.

    Args:
        landmarks: Shape (num_frames, 33, 4) — full pose data.
        shot: Detected shot with frame boundaries.
        shot_type: "forehand", "backhand", or "serve".
        fps: Video frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotScore with per-phase and overall scores.
    """
    # Segment into phases
    phases = segment_phases(landmarks, shot, fps, dominant_hand)

    # Score each phase
    phase_scores = []
    for phase_name, phase_range in [
        ("prep", phases.prep),
        ("contact", phases.contact),
        ("follow_through", phases.follow_through),
    ]:
        ps = _score_phase(
            landmarks,
            phase_name,
            phase_range.start,
            phase_range.end,
            shot_type,
            dominant_hand,
        )
        phase_scores.append(ps)

    # Overall score: weighted average of phase scores
    total_weight = 0.0
    weighted_sum = 0.0
    for ps in phase_scores:
        w = PHASE_WEIGHTS.get(ps.phase_name, 0.25)
        weighted_sum += ps.phase_score * w
        total_weight += w

    overall = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Top deviations
    deviations = _top_deviations(phase_scores)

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
    """Score form for multiple shots.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of detected shots.
        shot_types: Shot type for each shot (same length as shots).
        fps: Video frames per second.
        dominant_hand: "right" or "left".

    Returns:
        List of ShotScore, one per shot.
    """
    if len(shots) != len(shot_types):
        raise ValueError(
            f"shots ({len(shots)}) and shot_types ({len(shot_types)}) "
            f"must have the same length"
        )

    return [
        score_shot(landmarks, shot, stype, fps, dominant_hand)
        for shot, stype in zip(shots, shot_types)
    ]
