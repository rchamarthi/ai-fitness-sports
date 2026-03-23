"""Angle time-series plots with reference bands and phase boundaries.

Generates per-shot plots showing how joint angles evolve over time,
overlaid with reference ranges and phase segmentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from tennis_poc.core.joint_angles import angle_between_points_series
from tennis_poc.core.phase_segmenter import segment_phases, ShotPhases
from tennis_poc.core.reference_db import (
    GENERIC_TO_SIDED,
    JOINT_DEFINITIONS,
    get_reference,
)
from tennis_poc.core.shot_detector import Shot


# Joints to plot (generic names; resolved to sided names based on dominant hand)
_PLOT_JOINTS = ["elbow_angle", "shoulder_angle", "knee_angle", "hip_angle"]

# Phase display names and colors for vertical boundary lines
_PHASE_COLORS = {
    "prep": "#2196F3",          # blue
    "contact": "#FF9800",       # orange
    "follow_through": "#4CAF50",  # green
}


def _resolve_joint(generic: str, dominant_hand: str) -> str:
    """Resolve a generic joint name to the dominant-side joint."""
    pair = GENERIC_TO_SIDED.get(generic)
    if pair is None:
        return generic
    right, left = pair
    return right if dominant_hand == "right" else left


def _compute_angle_series(
    landmarks: np.ndarray,
    joint_name: str,
    start: int,
    end: int,
) -> np.ndarray:
    """Compute the angle time series for a joint within a frame range."""
    a_idx, b_idx, c_idx = JOINT_DEFINITIONS[joint_name]
    a = landmarks[start:end + 1, a_idx, :3]
    b = landmarks[start:end + 1, b_idx, :3]
    c = landmarks[start:end + 1, c_idx, :3]
    return angle_between_points_series(a, b, c)


def plot_joint_angles(
    landmarks: np.ndarray,
    shot: Shot,
    shot_type: str,
    fps: float,
    output_path: str | Path,
    dominant_hand: str = "right",
    reference_yaml_path: Optional[str] = None,
) -> Path:
    """Plot angle time series for all tracked joints during a shot.

    Creates a multi-panel figure with one subplot per joint, showing:
    - Angle over time (blue line)
    - Reference ideal range (green band)
    - Phase boundaries (vertical dashed lines)
    - Out-of-range regions (red shading)

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shot: Detected shot with frame boundaries.
        shot_type: e.g. "forehand", "backhand", "serve".
        fps: Video frames per second.
        output_path: Where to save the PNG.
        dominant_hand: "right" or "left".
        reference_yaml_path: Optional path to reference YAML.

    Returns:
        Path to the saved PNG file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Segment phases
    phases = segment_phases(landmarks, shot, fps, dominant_hand)

    start = shot.start_frame
    end = shot.end_frame
    num_frames = end - start + 1
    time_axis = np.arange(num_frames) / fps  # seconds

    fig, axes = plt.subplots(
        len(_PLOT_JOINTS), 1,
        figsize=(12, 3 * len(_PLOT_JOINTS)),
        sharex=True,
    )
    if len(_PLOT_JOINTS) == 1:
        axes = [axes]

    fig.suptitle(
        f"{shot_type.capitalize()} — Joint Angles (frames {start}-{end})",
        fontsize=14,
        fontweight="bold",
    )

    for ax, generic_joint in zip(axes, _PLOT_JOINTS):
        joint_name = _resolve_joint(generic_joint, dominant_hand)
        display_name = joint_name.replace("_", " ").title()

        # Compute angle series
        angles = _compute_angle_series(landmarks, joint_name, start, end)

        # Plot the angle curve
        ax.plot(time_axis, angles, color="#1976D2", linewidth=1.5, label="Measured")

        # Draw reference bands per phase
        phase_list = [
            ("prep", phases.prep),
            ("contact", phases.contact),
            ("follow_through", phases.follow_through),
        ]

        for phase_name, phase_range in phase_list:
            ref = get_reference(
                shot_type, phase_name, generic_joint,
                path=reference_yaml_path,
            )
            if ref is None:
                continue

            ref_min, ref_max = ref
            # Phase frame indices relative to shot start
            p_start = max(0, phase_range.start - start)
            p_end = min(num_frames - 1, phase_range.end - start)
            t_start = p_start / fps
            t_end = p_end / fps

            # Green reference band
            ax.axhspan(
                ref_min, ref_max,
                xmin=p_start / max(num_frames - 1, 1),
                xmax=p_end / max(num_frames - 1, 1),
                alpha=0.15,
                color="#4CAF50",
                zorder=0,
            )

            # Red shading where angle is outside reference range
            phase_slice = slice(p_start, p_end + 1)
            phase_angles = angles[phase_slice]
            phase_time = time_axis[phase_slice]

            if len(phase_angles) > 0:
                outside_mask = (phase_angles < ref_min) | (phase_angles > ref_max)
                if np.any(outside_mask):
                    ax.fill_between(
                        phase_time,
                        0,
                        180,
                        where=outside_mask,
                        alpha=0.10,
                        color="#F44336",
                        zorder=0,
                    )

        # Draw phase boundary vertical lines
        for phase_name, phase_range in phase_list:
            boundary_frame = phase_range.start - start
            if boundary_frame > 0:
                t = boundary_frame / fps
                ax.axvline(
                    t,
                    color=_PHASE_COLORS.get(phase_name, "gray"),
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.7,
                    label=phase_name.replace("_", " ").title(),
                )

        ax.set_ylabel(f"{display_name} (deg)")
        ax.set_ylim(0, 180)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_all_shots(
    landmarks: np.ndarray,
    shots: list[Shot],
    shot_types: list[str],
    fps: float,
    output_dir: str | Path,
    dominant_hand: str = "right",
    reference_yaml_path: Optional[str] = None,
) -> list[Path]:
    """Generate angle plots for every detected shot.

    Args:
        landmarks: Shape (num_frames, 33, 4).
        shots: List of detected shots.
        shot_types: List of shot type strings, one per shot.
        fps: Video frames per second.
        output_dir: Directory to save PNGs.
        dominant_hand: "right" or "left".
        reference_yaml_path: Optional path to reference YAML.

    Returns:
        List of paths to saved PNG files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for i, (shot, shot_type) in enumerate(zip(shots, shot_types)):
        out = output_dir / f"shot_{i:03d}_{shot_type}_angles.png"
        plot_joint_angles(
            landmarks,
            shot,
            shot_type,
            fps,
            out,
            dominant_hand=dominant_hand,
            reference_yaml_path=reference_yaml_path,
        )
        paths.append(out)

    return paths
