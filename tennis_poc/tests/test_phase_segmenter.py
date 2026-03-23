"""Tests for shot phase segmentation."""

import numpy as np
import pytest

from tennis_poc.core.phase_segmenter import (
    PhaseRange,
    ShotPhases,
    segment_phases,
    segment_all_shots,
)
from tennis_poc.core.shot_detector import Shot
from tennis_poc.config import LANDMARKS


def _make_landmarks(num_frames: int, wrist_idx: int = 16) -> np.ndarray:
    """Build synthetic landmarks with a realistic wrist velocity profile.

    The wrist follows a sinusoidal arc so that velocity peaks mid-swing.
    All other landmarks are stationary.
    """
    lm = np.zeros((num_frames, 33, 4), dtype=np.float32)
    # Set visibility to 1 for all landmarks
    lm[:, :, 3] = 1.0

    # Create a swing-like trajectory for the dominant wrist.
    # Position traces a sinusoidal path peaking at the middle of the clip.
    t = np.linspace(0, np.pi, num_frames)
    lm[:, wrist_idx, 0] = np.sin(t)       # x
    lm[:, wrist_idx, 1] = 0.5 + 0.2 * np.cos(t)  # y

    return lm


def _make_shot(start: int, end: int, peak: int) -> Shot:
    return Shot(
        start_frame=start,
        end_frame=end,
        peak_frame=peak,
        peak_velocity=1.0,
        confidence=0.9,
    )


# -------------------------------------------------------------------
# Core invariants
# -------------------------------------------------------------------

class TestPhaseInvariants:
    """Verify structural guarantees of the segmented phases."""

    def setup_method(self):
        self.num_frames = 90  # ~3 seconds at 30 fps
        self.fps = 30.0
        self.landmarks = _make_landmarks(self.num_frames)
        self.shot = _make_shot(start=10, end=80, peak=45)
        self.phases = segment_phases(
            self.landmarks, self.shot, self.fps, dominant_hand="right",
        )

    def test_phases_cover_entire_shot(self):
        """Prep starts at shot start; follow-through ends at shot end."""
        assert self.phases.prep.start == self.shot.start_frame
        assert self.phases.follow_through.end == self.shot.end_frame

    def test_phases_are_contiguous(self):
        """Each phase's end + 1 equals the next phase's start."""
        assert self.phases.prep.end + 1 == self.phases.contact.start
        assert self.phases.contact.end + 1 == self.phases.follow_through.start

    def test_peak_within_contact(self):
        """The shot's peak frame falls inside the contact phase."""
        assert self.phases.contact.start <= self.shot.peak_frame
        assert self.shot.peak_frame <= self.phases.contact.end

    def test_phase_ordering(self):
        """Prep comes before contact; contact before follow-through."""
        assert self.phases.prep.start <= self.phases.prep.end
        assert self.phases.prep.end < self.phases.contact.start
        assert self.phases.contact.start <= self.phases.contact.end
        assert self.phases.contact.end < self.phases.follow_through.start
        assert self.phases.follow_through.start <= self.phases.follow_through.end


# -------------------------------------------------------------------
# Multiple shots
# -------------------------------------------------------------------

class TestMultipleShots:
    """Segmenting a list of shots returns one ShotPhases per shot."""

    def test_segment_all_shots(self):
        num_frames = 200
        fps = 30.0
        landmarks = _make_landmarks(num_frames)
        shots = [
            _make_shot(start=10, end=60, peak=35),
            _make_shot(start=100, end=160, peak=130),
        ]
        results = segment_all_shots(landmarks, shots, fps, dominant_hand="right")

        assert len(results) == len(shots)
        for phases, shot in zip(results, shots):
            assert phases.prep.start == shot.start_frame
            assert phases.follow_through.end == shot.end_frame
            assert phases.contact.start <= shot.peak_frame <= phases.contact.end


# -------------------------------------------------------------------
# Edge cases
# -------------------------------------------------------------------

class TestEdgeCases:
    """Handle degenerate / very short shots gracefully."""

    def test_very_short_shot(self):
        """A 3-frame shot should still produce valid (possibly 1-frame) phases."""
        landmarks = _make_landmarks(20)
        shot = _make_shot(start=5, end=7, peak=6)
        phases = segment_phases(landmarks, shot, fps=30.0)

        # Must still cover the full shot range
        assert phases.prep.start == shot.start_frame
        assert phases.follow_through.end == shot.end_frame
        # Peak in contact
        assert phases.contact.start <= shot.peak_frame <= phases.contact.end

    def test_two_frame_shot(self):
        """A 2-frame shot (start==peak or peak==end) stays valid."""
        landmarks = _make_landmarks(20)
        shot = _make_shot(start=5, end=6, peak=5)
        phases = segment_phases(landmarks, shot, fps=30.0)
        # Phases should not crash and peak should be in contact
        assert phases.contact.start <= shot.peak_frame <= phases.contact.end

    def test_left_hand_dominant(self):
        """Segmentation works when dominant_hand='left'."""
        wrist_idx = LANDMARKS["left_wrist"]
        landmarks = _make_landmarks(90, wrist_idx=wrist_idx)
        shot = _make_shot(start=10, end=80, peak=45)
        phases = segment_phases(landmarks, shot, fps=30.0, dominant_hand="left")

        assert phases.prep.start == shot.start_frame
        assert phases.follow_through.end == shot.end_frame
        assert phases.contact.start <= shot.peak_frame <= phases.contact.end


# -------------------------------------------------------------------
# PhaseRange / ShotPhases helpers
# -------------------------------------------------------------------

class TestDataclasses:
    def test_phase_range_duration(self):
        pr = PhaseRange(start=10, end=20)
        assert pr.duration == 11

    def test_shot_phases_total_frames(self):
        sp = ShotPhases(
            prep=PhaseRange(0, 4),
            contact=PhaseRange(5, 8),
            follow_through=PhaseRange(9, 14),
        )
        assert sp.total_frames == 15
