"""Segment a tennis shot into preparation, contact, and follow-through phases."""

from dataclasses import dataclass

import numpy as np

from tennis_poc.core.shot_detector import Shot
from tennis_poc.core.joint_angles import velocity
from tennis_poc.config import LANDMARKS


@dataclass
class PhaseRange:
    """A contiguous range of frames representing a shot phase."""
    start_frame: int
    end_frame: int
    name: str

    @property
    def duration_frames(self):
        return self.end_frame - self.start_frame + 1


@dataclass
class ShotPhases:
    """The three phases of a tennis shot."""
    preparation: PhaseRange
    contact: PhaseRange
    follow_through: PhaseRange


def segment_phases(landmarks, shot, fps, dominant_hand="right"):
    """Segment a shot into preparation, contact, and follow-through phases.

    The contact phase is centered around the peak frame (maximum wrist velocity).
    Preparation is from shot start to just before contact.
    Follow-through is from just after contact to shot end.

    The contact window is approximately 0.1 seconds (3 frames at 30 fps).

    Args:
        landmarks: Array of shape (num_frames, 33, 4).
        shot: A Shot dataclass instance.
        fps: Frames per second.
        dominant_hand: "right" or "left".

    Returns:
        ShotPhases with preparation, contact, and follow_through PhaseRange objects.
    """
    contact_half_window = max(1, int(0.05 * fps))  # ~50ms each side of peak

    contact_start = max(shot.start_frame, shot.peak_frame - contact_half_window)
    contact_end = min(shot.end_frame, shot.peak_frame + contact_half_window)

    # Preparation: from shot start to just before contact
    prep_end = max(shot.start_frame, contact_start - 1)

    # Follow-through: from just after contact to shot end
    ft_start = min(shot.end_frame, contact_end + 1)

    preparation = PhaseRange(
        start_frame=shot.start_frame,
        end_frame=prep_end,
        name="preparation",
    )
    contact = PhaseRange(
        start_frame=contact_start,
        end_frame=contact_end,
        name="contact",
    )
    follow_through = PhaseRange(
        start_frame=ft_start,
        end_frame=shot.end_frame,
        name="follow_through",
    )

    return ShotPhases(
        preparation=preparation,
        contact=contact,
        follow_through=follow_through,
    )
