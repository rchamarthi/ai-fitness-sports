"""Generate human-readable reports from shot analysis results."""

from dataclasses import dataclass, field
from datetime import datetime

from tennis_poc.core.form_scorer import score_shot, ShotScore
from tennis_poc.core.shot_detector import Shot


@dataclass
class ShotReport:
    """A full report for a single shot."""
    shot_index: int
    shot_type: str
    score: ShotScore
    start_frame: int
    end_frame: int
    peak_frame: int
    tips: list[str] = field(default_factory=list)


@dataclass
class SessionReport:
    """A full report for a tennis session."""
    timestamp: str
    num_shots: int
    shot_reports: list[ShotReport]
    average_score: float
    shot_type_counts: dict


def generate_shot_report(landmarks, shot, shot_type, shot_index, fps, dominant_hand="right"):
    """Generate a detailed report for a single shot.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        shot_type: "forehand", "backhand", or "serve".
        shot_index: 0-based index of the shot in the session.
        fps: Frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotReport with score, tips, and frame info.
    """
    score = score_shot(landmarks, shot, shot_type, fps, dominant_hand)

    # Generate tips based on deviations
    tips = []
    for dev in score.deviations:
        if dev.deviation > 5:  # Only flag deviations > 5 degrees
            joint_name = dev.joint.replace("_", " ")
            if dev.measured_angle < dev.reference_range[0]:
                tips.append(
                    f"In the {dev.phase} phase, your {joint_name} is too closed "
                    f"({dev.measured_angle:.0f} degrees vs "
                    f"{dev.reference_range[0]}-{dev.reference_range[1]} degrees). "
                    f"Try opening up more."
                )
            else:
                tips.append(
                    f"In the {dev.phase} phase, your {joint_name} is too open "
                    f"({dev.measured_angle:.0f} degrees vs "
                    f"{dev.reference_range[0]}-{dev.reference_range[1]} degrees). "
                    f"Try closing in more."
                )

    return ShotReport(
        shot_index=shot_index,
        shot_type=shot_type,
        score=score,
        start_frame=shot.start_frame,
        end_frame=shot.end_frame,
        peak_frame=shot.peak_frame,
        tips=tips,
    )


def generate_session_report(landmarks, shots, shot_types, fps, dominant_hand="right"):
    """Generate a report for an entire session.

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shots: List of Shot instances.
        shot_types: List of shot type strings.
        fps: Frames per second.
        dominant_hand: "right" or "left".

    Returns:
        SessionReport with per-shot reports and summary stats.
    """
    shot_reports = []
    for i, (shot, stype) in enumerate(zip(shots, shot_types)):
        report = generate_shot_report(landmarks, shot, stype, i, fps, dominant_hand)
        shot_reports.append(report)

    avg_score = 0.0
    if shot_reports:
        avg_score = sum(r.score.overall_score for r in shot_reports) / len(shot_reports)

    # Count shot types
    type_counts = {}
    for stype in shot_types:
        type_counts[stype] = type_counts.get(stype, 0) + 1

    return SessionReport(
        timestamp=datetime.now().isoformat(),
        num_shots=len(shots),
        shot_reports=shot_reports,
        average_score=avg_score,
        shot_type_counts=type_counts,
    )


def report_to_dict(report):
    """Convert a ShotReport to a JSON-serializable dictionary.

    Args:
        report: A ShotReport instance.

    Returns:
        dict with all report data.
    """
    return {
        "shot_index": report.shot_index,
        "shot_type": report.shot_type,
        "overall_score": report.score.overall_score,
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "peak_frame": report.peak_frame,
        "phases": {
            name: {
                "score": ps.score,
                "deviations": [
                    {
                        "joint": d.joint,
                        "measured_angle": d.measured_angle,
                        "reference_range": list(d.reference_range),
                        "deviation": d.deviation,
                    }
                    for d in ps.deviations
                ],
            }
            for name, ps in report.score.phases.items()
        },
        "tips": report.tips,
    }


def report_to_summary(report):
    """Convert a ShotReport to a human-readable summary string.

    Args:
        report: A ShotReport instance.

    Returns:
        Multi-line string summary.
    """
    lines = [
        f"Shot {report.shot_index + 1}: {report.shot_type.upper()}",
        f"  Overall Score: {report.score.overall_score:.1f}/100",
        f"  Frames: {report.start_frame}-{report.end_frame} (peak: {report.peak_frame})",
    ]

    for phase_name, ps in report.score.phases.items():
        lines.append(f"  {phase_name}: {ps.score:.1f}/100")

    if report.tips:
        lines.append("  Tips:")
        for tip in report.tips:
            lines.append(f"    - {tip}")
    else:
        lines.append("  Great form! No major issues detected.")

    return "\n".join(lines)


def session_report_to_dict(session_report):
    """Convert a SessionReport to a JSON-serializable dictionary.

    Args:
        session_report: A SessionReport instance.

    Returns:
        dict with all session data.
    """
    return {
        "timestamp": session_report.timestamp,
        "num_shots": session_report.num_shots,
        "average_score": session_report.average_score,
        "shot_type_counts": session_report.shot_type_counts,
        "shots": [report_to_dict(r) for r in session_report.shot_reports],
    }
