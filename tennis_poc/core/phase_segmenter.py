"""Segment each detected shot into preparation, contact, and follow-through phases."""

from dataclasses import dataclass

import numpy as np

from tennis_poc.config import LANDMARKS
from tennis_poc.core.joint_angles import velocity, smooth
from tennis_poc.core.shot_detector import Shot


@dataclass
class PhaseRange:
    """A contiguous range of frames [start, end] inclusive."""
    start: int
    end: int

    @property
    def duration(self) -> int:
        """Number of frames in this phase."""
        return self.end - self.start + 1


@dataclass
class ShotPhases:
    """The three phases of a tennis shot."""
    prep: PhaseRange
    contact: PhaseRange
    follow_through: PhaseRange

    @property
    def total_frames(self) -> int:
        return self.follow_through.end - self.prep.start + 1


# Fraction of peak velocity used to define the contact-phase boundary.
_CONTACT_VELOCITY_FRACTION = 0.70


def segment_phases(
    landmarks: np.ndarray,
    shot: Shot,
    fps: float,
    dominant_hand: str = "right",
) -> ShotPhases:
    """Segment a single shot into prep / contact / follow-through phases.

    The contact phase is centred on *shot.peak_frame* and extends in both
    directions while the wrist velocity stays above a fraction of its peak
    value.  Everything before contact is preparation; everything after is
    follow-through.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: A detected Shot with start/end/peak frames.
        fps: Video frame rate.
        dominant_hand: "right" or "left".

    Returns:
        ShotPhases with contiguous, non-overlapping phase ranges that
        together span [shot.start_frame, shot.end_frame].
    """
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_pos = landmarks[:, wrist_idx, :2]

    # Compute smoothed velocity over the full clip, then slice to shot window.
    wrist_vel = velocity(wrist_pos, fps, sigma=3.0)
    wrist_vel = smooth(wrist_vel, sigma=3.0)

    s, e, p = shot.start_frame, shot.end_frame, shot.peak_frame

    # Peak velocity within shot window
    peak_vel = wrist_vel[p]
    threshold = peak_vel * _CONTACT_VELOCITY_FRACTION

    # Walk backward from peak to find contact start
    contact_start = p
    for f in range(p - 1, s - 1, -1):
        if wrist_vel[f] < threshold:
            contact_start = f + 1
            break
    else:
        # Velocity never dropped below threshold — use shot start + 1 if room
        contact_start = s + 1 if p > s else s

    # Walk forward from peak to find contact end
    contact_end = p
    for f in range(p + 1, e + 1):
        if wrist_vel[f] < threshold:
            contact_end = f - 1
            break
    else:
        # Velocity never dropped — use shot end - 1 if room
        contact_end = e - 1 if p < e else e

    # Guarantee at least 1-frame contact phase containing the peak
    contact_start = min(contact_start, p)
    contact_end = max(contact_end, p)

    # Clamp contact boundaries so prep and follow-through get at least 1 frame
    # when the shot is long enough.
    if e - s >= 2:
        if contact_start <= s:
            contact_start = s + 1
        if contact_end >= e:
            contact_end = e - 1
    else:
        # Very short shot (<=2 frames): everything is contact
        contact_start = s
        contact_end = e

    prep = PhaseRange(start=s, end=contact_start - 1)
    contact = PhaseRange(start=contact_start, end=contact_end)
    follow_through = PhaseRange(start=contact_end + 1, end=e)

    # Edge case: if shot is so short that prep or follow-through has
    # end < start, collapse them to zero-width ranges adjacent to contact.
    if prep.end < prep.start:
        prep = PhaseRange(start=contact_start, end=contact_start - 1)
    if follow_through.end < follow_through.start:
        follow_through = PhaseRange(start=contact_end + 1, end=contact_end)

    return ShotPhases(prep=prep, contact=contact, follow_through=follow_through)


def segment_all_shots(
    landmarks: np.ndarray,
    shots: list[Shot],
    fps: float,
    dominant_hand: str = "right",
) -> list[ShotPhases]:
    """Segment every shot in a list.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of detected Shot objects.
        fps: Video frame rate.
        dominant_hand: "right" or "left".

    Returns:
        List of ShotPhases, one per input shot, in the same order.
    """
    return [
        segment_phases(landmarks, shot, fps, dominant_hand)
        for shot in shots
    ]
