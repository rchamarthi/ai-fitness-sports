"""Segment a detected shot into prep, contact, and follow-through phases."""

from dataclasses import dataclass

import numpy as np

from tennis_poc.core.joint_angles import velocity, smooth
from tennis_poc.config import LANDMARKS, SHOT_DETECTION
from tennis_poc.core.shot_detector import Shot


@dataclass
class PhaseRange:
    """A contiguous range of frames for one phase of a shot."""
    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start + 1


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

    Uses wrist velocity around the peak frame to determine the high-velocity
    contact window, with prep before and follow-through after.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: Detected shot with frame boundaries.
        fps: Video frames per second.
        dominant_hand: 'right' or 'left'.

    Returns:
        ShotPhases with prep, contact, and follow_through ranges.
    """
    cfg = SHOT_DETECTION
    wrist_idx = LANDMARKS[f"{dominant_hand}_wrist"]
    wrist_pos = landmarks[shot.start_frame:shot.end_frame + 1, wrist_idx, :2]
    wrist_vel = velocity(wrist_pos, fps, sigma=cfg["smoothing_sigma"])
    vel_smooth = smooth(wrist_vel, sigma=cfg["smoothing_sigma"])

    local_peak = shot.peak_frame - shot.start_frame
    if local_peak >= len(vel_smooth):
        local_peak = len(vel_smooth) - 1

    peak_vel = vel_smooth[local_peak] if local_peak < len(vel_smooth) else 0
    threshold = peak_vel * 0.7

    # Walk backward from peak to find contact start
    contact_start = local_peak
    for i in range(local_peak - 1, -1, -1):
        if vel_smooth[i] < threshold:
            break
        contact_start = i

    # Walk forward from peak to find contact end
    contact_end = local_peak
    for i in range(local_peak + 1, len(vel_smooth)):
        if vel_smooth[i] < threshold:
            break
        contact_end = i

    abs_contact_start = shot.start_frame + contact_start
    abs_contact_end = shot.start_frame + contact_end

    # Ensure contact doesn't consume entire shot
    if abs_contact_start <= shot.start_frame:
        abs_contact_start = shot.start_frame + 1 if shot.start_frame + 1 <= abs_contact_end else shot.start_frame
    if abs_contact_end >= shot.end_frame:
        abs_contact_end = shot.end_frame - 1 if shot.end_frame - 1 >= abs_contact_start else shot.end_frame

    return ShotPhases(
        prep=PhaseRange(
            start=shot.start_frame,
            end=max(shot.start_frame, abs_contact_start - 1),
        ),
        contact=PhaseRange(
            start=abs_contact_start,
            end=abs_contact_end,
        ),
        follow_through=PhaseRange(
            start=min(abs_contact_end + 1, shot.end_frame),
            end=shot.end_frame,
        ),
    )
