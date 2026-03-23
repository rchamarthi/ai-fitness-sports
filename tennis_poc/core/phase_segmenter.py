"""Segment a detected shot into phases: prep, contact, follow-through.

Uses wrist velocity and position heuristics to divide each shot into
three biomechanical phases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tennis_poc.config import LANDMARKS
from tennis_poc.core.joint_angles import velocity, smooth
from tennis_poc.core.shot_detector import Shot


@dataclass
class PhaseRange:
    """A contiguous range of frames."""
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

    Uses the wrist velocity peak (shot.peak_frame) as the contact point,
    then divides the remaining frames proportionally.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: A detected Shot with start/end/peak frames.
        fps: Video frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotPhases with frame ranges for each phase.
    """
    start = shot.start_frame
    end = shot.end_frame
    peak = shot.peak_frame

    # Contact phase is a small window around the peak
    contact_half = max(1, int(0.05 * fps))  # ~50ms each side
    contact_start = max(start, peak - contact_half)
    contact_end = min(end, peak + contact_half)

    # Prep is everything before contact
    prep_start = start
    prep_end = max(start, contact_start - 1)

    # Follow-through is everything after contact
    ft_start = min(end, contact_end + 1)
    ft_end = end

    return ShotPhases(
        prep=PhaseRange(start=prep_start, end=prep_end),
        contact=PhaseRange(start=contact_start, end=contact_end),
        follow_through=PhaseRange(start=ft_start, end=ft_end),
    )
