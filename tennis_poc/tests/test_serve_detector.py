"""Tests for serve detection via wrist-above-head heuristic."""

from __future__ import annotations

import numpy as np
import pytest

from tennis_poc.config import LANDMARKS
from tennis_poc.core.serve_detector import (
    SERVE_HEIGHT_THRESHOLD,
    detect_serves,
    is_serve,
)
from tennis_poc.core.shot_detector import Shot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_landmarks(num_frames: int) -> np.ndarray:
    """Return a neutral landmarks array (all y=0.5, visibility=1.0)."""
    lm = np.zeros((num_frames, 33, 4), dtype=np.float32)
    lm[:, :, 0] = 0.5   # x
    lm[:, :, 1] = 0.5   # y  (mid-frame)
    lm[:, :, 2] = 0.0   # z
    lm[:, :, 3] = 1.0   # visibility
    return lm


def _make_shot(start: int = 0, peak: int = 15, end: int = 25) -> Shot:
    return Shot(
        start_frame=start,
        end_frame=end,
        peak_frame=peak,
        peak_velocity=1.0,
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# Core serve / non-serve tests
# ---------------------------------------------------------------------------

class TestIsServe:
    """Test is_serve with synthetic landmark data."""

    def test_serve_detected_when_wrist_above_head(self):
        """Wrist clearly above head in prep phase -> serve."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        # Head at y=0.4 (near top half)
        lm[:, nose_idx, 1] = 0.4
        lm[:, ear_idx, 1] = 0.42

        # Wrist rises above head during prep (frames 5-15)
        lm[5:16, wrist_idx, 1] = 0.25  # well above 0.4

        shot = _make_shot(start=0, peak=15, end=25)
        assert is_serve(lm, shot, dominant_hand="right") is True

    def test_not_serve_when_wrist_below_head(self):
        """Wrist stays below head -> not a serve."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        lm[:, nose_idx, 1] = 0.3
        lm[:, ear_idx, 1] = 0.32

        # Wrist stays at waist height (y=0.6, which is below head y=0.3)
        lm[:, wrist_idx, 1] = 0.6

        shot = _make_shot()
        assert is_serve(lm, shot, dominant_hand="right") is False

    def test_left_handed_serve(self):
        """Left-hand dominant player — serve detected via left wrist."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["left_ear"]
        wrist_idx = LANDMARKS["left_wrist"]

        lm[:, nose_idx, 1] = 0.4
        lm[:, ear_idx, 1] = 0.42
        lm[5:16, wrist_idx, 1] = 0.2  # well above head

        shot = _make_shot(start=0, peak=15, end=25)
        assert is_serve(lm, shot, dominant_hand="left") is True

    def test_left_hand_not_triggered_for_right_dominant(self):
        """If only the LEFT wrist goes up but player is right-handed -> no serve."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        right_ear_idx = LANDMARKS["right_ear"]
        left_wrist_idx = LANDMARKS["left_wrist"]
        right_wrist_idx = LANDMARKS["right_wrist"]

        lm[:, nose_idx, 1] = 0.4
        lm[:, right_ear_idx, 1] = 0.42

        # Left wrist goes up, right stays down
        lm[5:16, left_wrist_idx, 1] = 0.2
        lm[:, right_wrist_idx, 1] = 0.6

        shot = _make_shot(start=0, peak=15, end=25)
        assert is_serve(lm, shot, dominant_hand="right") is False


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Threshold boundary and degenerate-input tests."""

    def test_wrist_barely_above_threshold(self):
        """Wrist exactly at threshold should be classified as serve."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        head_y = 0.4
        lm[:, nose_idx, 1] = head_y
        lm[:, ear_idx, 1] = head_y

        # Wrist y = head_y - threshold  =>  clearance == threshold (edge)
        lm[10, wrist_idx, 1] = head_y - SERVE_HEIGHT_THRESHOLD

        shot = _make_shot(start=0, peak=15, end=25)
        assert is_serve(lm, shot, dominant_hand="right") is True

    def test_wrist_barely_below_threshold(self):
        """Wrist just shy of threshold -> not a serve."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        head_y = 0.4
        lm[:, nose_idx, 1] = head_y
        lm[:, ear_idx, 1] = head_y

        # Just 1 mm short of threshold (in normalised coords)
        lm[10, wrist_idx, 1] = head_y - SERVE_HEIGHT_THRESHOLD + 0.001

        shot = _make_shot(start=0, peak=15, end=25)
        # clearance = threshold - 0.001 < threshold
        assert is_serve(lm, shot, dominant_hand="right") is False

    def test_low_visibility_frames_ignored(self):
        """Frames with poor visibility should not trigger serve detection."""
        lm = _make_landmarks(30)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        lm[:, nose_idx, 1] = 0.4
        lm[:, ear_idx, 1] = 0.42

        # Wrist above head but visibility is near zero
        lm[5:16, wrist_idx, 1] = 0.2
        lm[5:16, wrist_idx, 3] = 0.1  # low visibility

        shot = _make_shot(start=0, peak=15, end=25)
        assert is_serve(lm, shot, dominant_hand="right") is False

    def test_empty_prep_phase(self):
        """Shot where start == peak should not crash."""
        lm = _make_landmarks(10)
        shot = _make_shot(start=5, peak=5, end=8)
        # One-frame prep window — neutral positions -> not a serve
        assert is_serve(lm, shot, dominant_hand="right") is False

    def test_peak_beyond_landmarks_length(self):
        """Peak frame past end of data should not crash."""
        lm = _make_landmarks(10)
        shot = _make_shot(start=0, peak=20, end=25)
        # Should gracefully handle out-of-range frames
        result = is_serve(lm, shot, dominant_hand="right")
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# detect_serves (batch wrapper)
# ---------------------------------------------------------------------------

class TestDetectServes:
    """Test the batch classify function."""

    def test_mixed_shots(self):
        """Two shots: one serve, one groundstroke."""
        lm = _make_landmarks(60)
        nose_idx = LANDMARKS["nose"]
        ear_idx = LANDMARKS["right_ear"]
        wrist_idx = LANDMARKS["right_wrist"]

        lm[:, nose_idx, 1] = 0.4
        lm[:, ear_idx, 1] = 0.42

        # Shot 1 (frames 0-25): serve — wrist goes up
        lm[5:16, wrist_idx, 1] = 0.2

        # Shot 2 (frames 30-55): groundstroke — wrist stays low
        lm[30:56, wrist_idx, 1] = 0.55

        shots = [
            _make_shot(start=0, peak=15, end=25),
            _make_shot(start=30, peak=45, end=55),
        ]
        results = detect_serves(lm, shots, dominant_hand="right")
        assert results == [True, False]

    def test_empty_shot_list(self):
        lm = _make_landmarks(30)
        assert detect_serves(lm, [], dominant_hand="right") == []
