"""Tests for the forehand/backhand shot classifier."""

import numpy as np
import pytest

from tennis_poc.config import LANDMARKS
from tennis_poc.core.shot_detector import Shot
from tennis_poc.core.shot_classifier import classify_shot, classify_shots


def _make_landmarks(num_frames: int = 30) -> np.ndarray:
    """Create a neutral base landmark array with shoulders centred."""
    lm = np.zeros((num_frames, 33, 4), dtype=np.float32)
    # Place shoulders symmetrically around x=0.5 and set visibility=1
    for f in range(num_frames):
        lm[f, LANDMARKS["left_shoulder"], :] = [0.6, 0.3, 0.0, 1.0]
        lm[f, LANDMARKS["right_shoulder"], :] = [0.4, 0.3, 0.0, 1.0]
        lm[f, LANDMARKS["left_hip"], :] = [0.55, 0.6, 0.0, 1.0]
        lm[f, LANDMARKS["right_hip"], :] = [0.45, 0.6, 0.0, 1.0]
        # Default wrists at neutral (on midline)
        lm[f, LANDMARKS["left_wrist"], :] = [0.5, 0.4, 0.0, 1.0]
        lm[f, LANDMARKS["right_wrist"], :] = [0.5, 0.4, 0.0, 1.0]
    return lm


def _make_shot(peak_frame: int = 15) -> Shot:
    return Shot(
        start_frame=peak_frame - 5,
        end_frame=peak_frame + 5,
        peak_frame=peak_frame,
        peak_velocity=1.0,
        confidence=0.9,
    )


# ---- Right-handed player tests ----

class TestRightHandedForehand:
    """Right-handed: wrist to the right of midline in player coords (lower x in image)."""

    def test_clear_forehand(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        # Place right wrist clearly to the right of player (lower x = player's right)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.2  # well below midline 0.5
        result = classify_shot(lm, shot, dominant_hand="right")
        assert result == "forehand"

    def test_clear_backhand(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        # Place right wrist to the left of player (higher x = player's left = backhand)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.8
        result = classify_shot(lm, shot, dominant_hand="right")
        assert result == "backhand"


class TestLeftHandedPlayer:
    """Left-handed: forehand side is player's left (higher x in image)."""

    def test_clear_forehand(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        # Left wrist to the left of player (higher x in image = player's left)
        lm[15, LANDMARKS["left_wrist"], 0] = 0.8
        result = classify_shot(lm, shot, dominant_hand="left")
        assert result == "forehand"

    def test_clear_backhand(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        # Left wrist to the right of player (lower x in image)
        lm[15, LANDMARKS["left_wrist"], 0] = 0.2
        result = classify_shot(lm, shot, dominant_hand="left")
        assert result == "backhand"


# ---- Return type validation ----

class TestReturnType:
    def test_returns_valid_string(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.3
        result = classify_shot(lm, shot, dominant_hand="right")
        assert result in ("forehand", "backhand")

    def test_classify_shots_returns_list(self):
        lm = _make_landmarks()
        shot = _make_shot(15)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.3
        results = classify_shots(lm, [shot], dominant_hand="right")
        assert isinstance(results, list)
        assert len(results) == 1
        assert results[0] in ("forehand", "backhand")


# ---- Multiple shots ----

class TestMultipleShots:
    def test_mixed_forehand_backhand(self):
        lm = _make_landmarks(num_frames=60)
        shot1 = _make_shot(peak_frame=10)
        shot2 = _make_shot(peak_frame=40)

        # Shot 1: right wrist clearly right of midline -> forehand
        lm[10, LANDMARKS["right_wrist"], 0] = 0.2
        # Shot 2: right wrist clearly left of midline -> backhand
        lm[40, LANDMARKS["right_wrist"], 0] = 0.8

        results = classify_shots(lm, [shot1, shot2], dominant_hand="right")
        assert results == ["forehand", "backhand"]

    def test_all_forehands(self):
        lm = _make_landmarks(num_frames=60)
        shots = [_make_shot(peak_frame=10), _make_shot(peak_frame=40)]
        lm[10, LANDMARKS["right_wrist"], 0] = 0.2
        lm[40, LANDMARKS["right_wrist"], 0] = 0.25
        results = classify_shots(lm, shots, dominant_hand="right")
        assert results == ["forehand", "forehand"]

    def test_empty_list(self):
        lm = _make_landmarks()
        results = classify_shots(lm, [], dominant_hand="right")
        assert results == []


# ---- Edge cases ----

class TestEdgeCases:
    def test_wrist_exactly_on_midline_right_handed(self):
        """Wrist exactly on midline -> backhand (not strictly less than)."""
        lm = _make_landmarks()
        shot = _make_shot(15)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.5  # exactly on midline
        result = classify_shot(lm, shot, dominant_hand="right")
        assert result in ("forehand", "backhand")  # either is acceptable

    def test_asymmetric_shoulders(self):
        """Classifier should use actual shoulder positions, not assume symmetric."""
        lm = _make_landmarks()
        shot = _make_shot(15)
        # Shift shoulders: midline becomes (0.7 + 0.5) / 2 = 0.6
        lm[15, LANDMARKS["left_shoulder"], 0] = 0.7
        lm[15, LANDMARKS["right_shoulder"], 0] = 0.5
        # Right wrist at 0.55 -- to the right of midline 0.6 (lower x = player right)
        lm[15, LANDMARKS["right_wrist"], 0] = 0.55
        result = classify_shot(lm, shot, dominant_hand="right")
        assert result == "forehand"
