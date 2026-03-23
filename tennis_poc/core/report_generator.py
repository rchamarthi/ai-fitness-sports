"""Generate per-shot and session form reports with actionable coaching tips."""

import json
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from tennis_poc.core.form_scorer import score_shot, score_shots, ShotScore, PhaseScore, JointScore
from tennis_poc.core.shot_detector import Shot


# Mapping from generic joint names to human-readable body part names
_JOINT_DISPLAY_NAMES = {
    "elbow_angle": "elbow",
    "shoulder_angle": "shoulder",
    "knee_angle": "knees",
    "hip_angle": "hips",
}

# Phase-specific coaching verbs for more natural tips
_PHASE_VERBS = {
    "prep": "during preparation",
    "contact": "at contact",
    "follow_through": "in follow-through",
}


@dataclass
class ShotReport:
    """Complete form report for a single shot."""
    shot_index: int
    shot_type: str
    overall_score: float
    phase_scores: dict  # {phase_name: float}
    top_tips: list[str]  # max 3 actionable tips
    joint_details: list[dict]  # per-joint breakdown


def _generate_tip(joint_score: JointScore, phase_name: str) -> str:
    """Generate a specific, actionable coaching tip from a joint deviation.

    Tips include exact angle adjustments and phase-specific language.
    """
    body_part = _JOINT_DISPLAY_NAMES.get(joint_score.joint_name, joint_score.joint_name)
    phase_desc = _PHASE_VERBS.get(phase_name, f"during {phase_name}")
    deviation = joint_score.deviation

    if joint_score.observed_angle < joint_score.ref_min:
        # Under-flexed / too bent
        if "knee" in joint_score.joint_name:
            return (
                f"Straighten {body_part} {deviation:.0f}\u00b0 more {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        elif "elbow" in joint_score.joint_name:
            return (
                f"Extend {body_part} {deviation:.0f}\u00b0 more {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        elif "shoulder" in joint_score.joint_name:
            return (
                f"Open {body_part} {deviation:.0f}\u00b0 more {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        else:
            return (
                f"Increase {body_part} angle by {deviation:.0f}\u00b0 {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
    else:
        # Over-extended
        if "knee" in joint_score.joint_name:
            return (
                f"Bend {body_part} {deviation:.0f}\u00b0 more {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        elif "elbow" in joint_score.joint_name:
            return (
                f"Bend {body_part} {deviation:.0f}\u00b0 more {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        elif "shoulder" in joint_score.joint_name:
            return (
                f"Tighten {body_part} rotation by {deviation:.0f}\u00b0 {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )
        else:
            return (
                f"Reduce {body_part} angle by {deviation:.0f}\u00b0 {phase_desc} "
                f"(observed {joint_score.observed_angle:.0f}\u00b0, "
                f"target {joint_score.ref_min:.0f}-{joint_score.ref_max:.0f}\u00b0)"
            )


def generate_shot_report(
    landmarks: np.ndarray,
    shot: Shot,
    shot_type: str,
    shot_index: int,
    fps: float,
    dominant_hand: str = "right",
) -> ShotReport:
    """Generate a complete form report for a single shot.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: Detected shot boundaries.
        shot_type: 'forehand', 'backhand', or 'serve'.
        shot_index: Index of this shot in the session.
        fps: Video frames per second.
        dominant_hand: 'right' or 'left'.

    Returns:
        ShotReport with scores, tips, and joint details.
    """
    shot_score = score_shot(landmarks, shot, shot_type, fps, dominant_hand)

    # Build phase scores dict
    phase_scores = {ps.phase_name: ps.phase_score for ps in shot_score.phases}

    # Collect all joint deviations with their tips, sorted by severity
    all_deviations = []
    for ps in shot_score.phases:
        for js in ps.joint_scores:
            if js.deviation > 0:
                tip = _generate_tip(js, ps.phase_name)
                all_deviations.append((js.deviation, tip, js, ps.phase_name))

    # Sort by deviation (worst first), take top 3
    all_deviations.sort(key=lambda x: x[0], reverse=True)
    top_tips = [d[1] for d in all_deviations[:3]]

    # Build joint details
    joint_details = []
    for ps in shot_score.phases:
        for js in ps.joint_scores:
            joint_details.append({
                "phase": ps.phase_name,
                "joint": js.joint_name,
                "observed_angle": js.observed_angle,
                "ref_min": js.ref_min,
                "ref_max": js.ref_max,
                "deviation": js.deviation,
                "score": js.score,
            })

    return ShotReport(
        shot_index=shot_index,
        shot_type=shot_type,
        overall_score=shot_score.overall_score,
        phase_scores=phase_scores,
        top_tips=top_tips,
        joint_details=joint_details,
    )


def generate_session_report(
    landmarks: np.ndarray,
    shots: list[Shot],
    shot_types: list[str],
    fps: float,
    dominant_hand: str = "right",
) -> list[ShotReport]:
    """Generate form reports for all shots in a session.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of detected shots.
        shot_types: Shot type for each shot.
        fps: Frames per second.
        dominant_hand: 'right' or 'left'.

    Returns:
        List of ShotReport objects, one per shot.
    """
    return [
        generate_shot_report(landmarks, shot, stype, i, fps, dominant_hand)
        for i, (shot, stype) in enumerate(zip(shots, shot_types))
    ]


def report_to_dict(report: ShotReport) -> dict:
    """Convert a ShotReport to a JSON-serializable dictionary.

    Args:
        report: A ShotReport instance.

    Returns:
        Dictionary that can be serialized with json.dumps().
    """
    return {
        "shot_index": report.shot_index,
        "shot_type": report.shot_type,
        "overall_score": report.overall_score,
        "phase_scores": report.phase_scores,
        "top_tips": report.top_tips,
        "joint_details": report.joint_details,
    }


def report_to_summary(report: ShotReport) -> str:
    """Convert a ShotReport to a human-readable text summary.

    Args:
        report: A ShotReport instance.

    Returns:
        Multi-line string summarizing the shot form analysis.
    """
    lines = []
    lines.append(f"Shot {report.shot_index + 1}: {report.shot_type.capitalize()}")
    lines.append(f"  Overall Score: {report.overall_score:.0f}/100")
    lines.append("")

    lines.append("  Phase Scores:")
    for phase, score in report.phase_scores.items():
        phase_label = phase.replace("_", " ").capitalize()
        lines.append(f"    {phase_label}: {score:.0f}/100")
    lines.append("")

    if report.top_tips:
        lines.append("  Top Tips:")
        for i, tip in enumerate(report.top_tips, 1):
            lines.append(f"    {i}. {tip}")
    else:
        lines.append("  Great form! No major corrections needed.")
    lines.append("")

    return "\n".join(lines)
