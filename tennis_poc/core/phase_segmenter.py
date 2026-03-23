"""Segment a detected tennis shot into phases: prep, contact, follow-through."""

from dataclasses import dataclass

import numpy as np

from tennis_poc.config import LANDMARKS
from tennis_poc.core.joint_angles import velocity, smooth
from tennis_poc.core.shot_detector import Shot


@dataclass
class PhaseRange:
    """Frame range for a shot phase."""
    start: int
    end: int


@dataclass
class ShotPhases:
    """The three phases of a tennis shot."""
    prep: PhaseRange
    contact: PhaseRange
    follow_through: PhaseRange


def segment_phases(
    landmarks: np.ndarray,
    shot: Shot,
    fps: float,
    dominant_hand: str = "right",
) -> ShotPhases:
    """Segment a shot into prep, contact, and follow-through phases.

    Uses the wrist velocity profile within the shot boundaries:
    - Contact: frames around peak velocity (the hit)
    - Prep: frames before contact
    - Follow-through: frames after contact

    Args:
        landmarks: Shape (num_frames, 33, 4) — full pose landmarks.
        shot: Detected shot with frame boundaries.
        fps: Video frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotPhases with frame ranges for each phase.
    """
    # Get wrist velocity within shot window
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_pos = landmarks[shot.start_frame:shot.end_frame + 1, wrist_idx, :2]
    wrist_vel = velocity(wrist_pos, fps, sigma=2.0)
    vel_smooth = smooth(wrist_vel, sigma=2.0)

    # Contact window: centered on peak velocity
    peak_local = int(np.argmax(vel_smooth))
    peak_global = shot.start_frame + peak_local

    # Contact window is ~100ms around peak
    contact_half = max(1, int(0.05 * fps))
    contact_start = max(shot.start_frame, peak_global - contact_half)
    contact_end = min(shot.end_frame, peak_global + contact_half)

    # Prep: everything before contact
    prep_start = shot.start_frame
    prep_end = max(shot.start_frame, contact_start - 1)

    # Follow-through: everything after contact
    ft_start = min(shot.end_frame, contact_end + 1)
    ft_end = shot.end_frame

    return ShotPhases(
        prep=PhaseRange(start=prep_start, end=prep_end),
        contact=PhaseRange(start=contact_start, end=contact_end),
        follow_through=PhaseRange(start=ft_start, end=ft_end),
    )
