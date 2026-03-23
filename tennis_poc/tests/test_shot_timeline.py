"""Tests for shot timeline visualization."""

import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pytest

from tennis_poc.core.shot_detector import Shot
from tennis_poc.viz.shot_timeline import plot_shot_timeline

# PNG magic bytes
PNG_HEADER = b"\x89PNG\r\n\x1a\n"


def _make_shot(start: int, end: int, peak: int, peak_vel: float = 1.0, conf: float = 0.9) -> Shot:
    """Helper to build a Shot dataclass."""
    return Shot(
        start_frame=start,
        end_frame=end,
        peak_frame=peak,
        peak_velocity=peak_vel,
        confidence=conf,
    )


def _make_velocity(n_frames: int = 300) -> np.ndarray:
    """Generate a synthetic wrist-velocity signal with a few bumps."""
    t = np.linspace(0, 10, n_frames)
    # Two gaussian bumps to simulate shots
    vel = np.exp(-((t - 3) ** 2) / 0.1) + 0.8 * np.exp(-((t - 7) ** 2) / 0.1)
    return vel


class TestPlotShotTimeline:
    """Tests for plot_shot_timeline."""

    def test_generates_file(self, tmp_path):
        """Plot generates a file at the specified output_path."""
        out = str(tmp_path / "timeline.png")
        shots = [_make_shot(80, 100, 90)]
        vel = _make_velocity()
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out)
        assert os.path.isfile(out)

    def test_output_is_valid_png(self, tmp_path):
        """Output file starts with the PNG magic bytes."""
        out = str(tmp_path / "timeline.png")
        shots = [_make_shot(80, 100, 90)]
        vel = _make_velocity()
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out)
        with open(out, "rb") as f:
            header = f.read(8)
        assert header == PNG_HEADER

    def test_empty_shots_list(self, tmp_path):
        """Plot works with no detected shots."""
        out = str(tmp_path / "timeline.png")
        vel = _make_velocity()
        plot_shot_timeline([], vel, fps=30.0, output_path=out)
        assert os.path.isfile(out)
        with open(out, "rb") as f:
            assert f.read(8) == PNG_HEADER

    def test_multiple_shots(self, tmp_path):
        """Plot works with several shots."""
        out = str(tmp_path / "timeline.png")
        shots = [
            _make_shot(20, 40, 30, peak_vel=1.2),
            _make_shot(80, 100, 90, peak_vel=0.9),
            _make_shot(200, 220, 210, peak_vel=1.0),
        ]
        vel = _make_velocity()
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out)
        assert os.path.isfile(out)
        # File should have nonzero size
        assert os.path.getsize(out) > 0

    def test_with_shot_types(self, tmp_path):
        """Plot works when shot_types labels are provided."""
        out = str(tmp_path / "timeline.png")
        shots = [
            _make_shot(20, 40, 30),
            _make_shot(80, 100, 90),
            _make_shot(200, 220, 210),
        ]
        types = ["forehand", "backhand", "serve"]
        vel = _make_velocity()
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out, shot_types=types)
        assert os.path.isfile(out)
        with open(out, "rb") as f:
            assert f.read(8) == PNG_HEADER

    def test_shot_types_none(self, tmp_path):
        """Plot works when shot_types is explicitly None."""
        out = str(tmp_path / "timeline.png")
        shots = [_make_shot(50, 70, 60)]
        vel = _make_velocity()
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out, shot_types=None)
        assert os.path.isfile(out)

    def test_single_frame_velocity(self, tmp_path):
        """No error when velocity signal has only one frame."""
        out = str(tmp_path / "timeline.png")
        vel = np.array([0.5])
        plot_shot_timeline([], vel, fps=30.0, output_path=out)
        assert os.path.isfile(out)

    def test_shots_at_boundaries(self, tmp_path):
        """No error when shots sit at the first or last frames."""
        out = str(tmp_path / "timeline.png")
        n = 100
        vel = _make_velocity(n)
        shots = [
            _make_shot(0, 5, 2, peak_vel=float(vel[2])),
            _make_shot(n - 6, n - 1, n - 3, peak_vel=float(vel[n - 3])),
        ]
        plot_shot_timeline(shots, vel, fps=30.0, output_path=out)
        assert os.path.isfile(out)
        with open(out, "rb") as f:
            assert f.read(8) == PNG_HEADER
