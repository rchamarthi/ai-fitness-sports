"""Tests for tennis shot boundary detection."""

import numpy as np
import pytest

from tennis_poc.core.shot_detector import Shot, detect_shots, _remove_overlaps


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_landmarks(
    num_frames: int,
    spikes: list[tuple[int, float]] | None = None,
    wrist_idx: int = 16,
    visibility: float = 1.0,
) -> np.ndarray:
    """Create synthetic landmarks (num_frames, 33, 4).

    All landmarks sit at (0.5, 0.5, 0, visibility) by default.
    ``spikes`` is a list of (frame, amplitude) pairs — at each spike frame the
    wrist x-position jumps by ``amplitude`` (creating a velocity burst) and
    then returns to baseline over the next 2 frames.
    """
    lm = np.zeros((num_frames, 33, 4))
    # Baseline: centred, fully visible
    lm[:, :, 0] = 0.5   # x
    lm[:, :, 1] = 0.5   # y
    lm[:, :, 3] = visibility  # visibility

    if spikes:
        for centre, amplitude in spikes:
            # Create a short burst: ramp up for 3 frames, peak, ramp down 3 frames
            half_width = 3
            for offset in range(-half_width, half_width + 1):
                f = centre + offset
                if 0 <= f < num_frames:
                    factor = 1.0 - abs(offset) / (half_width + 1)
                    lm[f, wrist_idx, 0] += amplitude * factor

    return lm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDetectShots:
    """Tests for detect_shots()."""

    def test_detects_single_shot_from_velocity_spike(self):
        """A clear velocity spike should produce exactly one detected shot."""
        fps = 30.0
        lm = _make_landmarks(300, spikes=[(150, 0.3)])  # spike at frame 150
        shots = detect_shots(lm, fps)
        assert len(shots) == 1
        assert isinstance(shots[0], Shot)

    def test_no_shots_for_stationary_landmarks(self):
        """Stationary landmarks (zero wrist movement) should yield no shots."""
        fps = 30.0
        lm = _make_landmarks(300)  # no spikes
        shots = detect_shots(lm, fps)
        assert len(shots) == 0

    def test_no_shots_for_low_movement(self):
        """Very small wrist movements should not trigger shot detection."""
        fps = 30.0
        # Tiny amplitude — below any reasonable threshold
        lm = _make_landmarks(300, spikes=[(150, 0.001)])
        shots = detect_shots(lm, fps)
        assert len(shots) == 0

    def test_peak_frame_within_boundaries(self):
        """The peak_frame must lie between start_frame and end_frame."""
        fps = 30.0
        lm = _make_landmarks(300, spikes=[(150, 0.3)])
        shots = detect_shots(lm, fps)
        assert len(shots) >= 1
        for shot in shots:
            assert shot.start_frame <= shot.peak_frame <= shot.end_frame

    def test_confidence_between_zero_and_one(self):
        """Confidence values must be in [0, 1]."""
        fps = 30.0
        lm = _make_landmarks(300, spikes=[(150, 0.3)])
        shots = detect_shots(lm, fps)
        assert len(shots) >= 1
        for shot in shots:
            assert 0.0 <= shot.confidence <= 1.0

    def test_multiple_shots_detected_when_spaced_apart(self):
        """Two well-separated spikes should produce two shots."""
        fps = 30.0
        # Spikes at frame 100 and 250 (5 sec apart at 30fps — well beyond min peak distance)
        lm = _make_landmarks(400, spikes=[(100, 0.3), (250, 0.3)])
        shots = detect_shots(lm, fps)
        assert len(shots) == 2
        # Shots should be in chronological order
        assert shots[0].start_frame < shots[1].start_frame

    def test_left_hand_detection(self):
        """Shots should be detected using the left wrist when dominant_hand='left'."""
        fps = 30.0
        left_wrist_idx = 15
        # Spike only on left wrist
        lm = _make_landmarks(300, spikes=[(150, 0.3)], wrist_idx=left_wrist_idx)
        shots = detect_shots(lm, fps, dominant_hand="left")
        assert len(shots) >= 1

    def test_left_hand_ignores_right_wrist_spike(self):
        """Left-hand mode should not detect a spike on the right wrist."""
        fps = 30.0
        right_wrist_idx = 16
        # Spike only on right wrist
        lm = _make_landmarks(300, spikes=[(150, 0.3)], wrist_idx=right_wrist_idx)
        shots = detect_shots(lm, fps, dominant_hand="left")
        assert len(shots) == 0

    def test_min_shot_duration_filtering(self):
        """Shots shorter than min_shot_duration_sec should be filtered out.

        We create a spike that is extremely narrow (single frame impulse) which
        after boundary walking may produce a shot shorter than min_duration.
        """
        fps = 30.0
        # Single-frame delta at frame 150 — the velocity will be a brief pulse
        lm = _make_landmarks(300)
        lm[150, 16, 0] += 0.5  # single-frame jump
        lm[151, 16, 0] += 0.0  # returns immediately
        shots = detect_shots(lm, fps)
        # Should either detect 0 shots (filtered) or if detected, duration >= min
        min_dur = int(0.3 * fps)  # 9 frames
        for shot in shots:
            assert (shot.end_frame - shot.start_frame) >= min_dur

    def test_max_shot_duration_clamping(self):
        """Shots longer than max_shot_duration_sec should be clamped."""
        fps = 30.0
        max_dur = int(3.0 * fps)  # 90 frames
        # Create a very broad velocity spike
        lm = _make_landmarks(400, spikes=[(200, 0.3)])
        shots = detect_shots(lm, fps)
        for shot in shots:
            assert (shot.end_frame - shot.start_frame) <= max_dur


class TestRemoveOverlaps:
    """Tests for _remove_overlaps()."""

    def test_no_overlaps_keeps_all(self):
        """Non-overlapping shots should all be preserved."""
        shots = [
            Shot(start_frame=0, end_frame=10, peak_frame=5, peak_velocity=1.0, confidence=0.8),
            Shot(start_frame=20, end_frame=30, peak_frame=25, peak_velocity=1.0, confidence=0.9),
        ]
        result = _remove_overlaps(shots)
        assert len(result) == 2

    def test_overlapping_keeps_higher_confidence(self):
        """Overlapping shots should keep the one with higher confidence."""
        low = Shot(start_frame=0, end_frame=15, peak_frame=7, peak_velocity=1.0, confidence=0.5)
        high = Shot(start_frame=10, end_frame=25, peak_frame=17, peak_velocity=1.2, confidence=0.9)
        result = _remove_overlaps([low, high])
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_overlapping_keeps_first_when_higher(self):
        """When the first shot has higher confidence, it should be kept."""
        high = Shot(start_frame=0, end_frame=15, peak_frame=7, peak_velocity=1.2, confidence=0.9)
        low = Shot(start_frame=10, end_frame=25, peak_frame=17, peak_velocity=1.0, confidence=0.5)
        result = _remove_overlaps([high, low])
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_empty_list(self):
        """Empty input should return empty output."""
        assert _remove_overlaps([]) == []

    def test_single_shot(self):
        """Single shot should be returned as-is."""
        shot = Shot(start_frame=0, end_frame=10, peak_frame=5, peak_velocity=1.0, confidence=0.8)
        result = _remove_overlaps([shot])
        assert len(result) == 1
        assert result[0] is shot

    def test_three_shots_middle_overlaps_both(self):
        """Middle shot overlapping with both neighbors — correct behavior."""
        s1 = Shot(start_frame=0, end_frame=20, peak_frame=10, peak_velocity=1.0, confidence=0.7)
        s2 = Shot(start_frame=15, end_frame=35, peak_frame=25, peak_velocity=1.0, confidence=0.9)
        s3 = Shot(start_frame=30, end_frame=50, peak_frame=40, peak_velocity=1.0, confidence=0.6)
        result = _remove_overlaps([s1, s2, s3])
        # s2 replaces s1 (higher confidence), then s3 overlaps s2 but lower confidence
        assert len(result) == 1
        assert result[0].confidence == 0.9
