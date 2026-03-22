"""Visualize shot detection results as a timeline."""

import matplotlib.pyplot as plt
import numpy as np

from tennis_poc.core.shot_detector import Shot


def plot_shot_timeline(
    shots: list[Shot],
    wrist_velocity: np.ndarray,
    fps: float,
    output_path: str,
    shot_types: list[str] | None = None,
) -> None:
    """Plot shot detection timeline with wrist velocity signal.

    Args:
        shots: Detected shots.
        wrist_velocity: Smoothed wrist velocity signal.
        fps: Frames per second.
        output_path: Path to save the plot.
        shot_types: Optional labels per shot (e.g., "forehand", "backhand").
    """
    time = np.arange(len(wrist_velocity)) / fps

    fig, ax = plt.subplots(figsize=(16, 5))

    # Plot velocity signal
    ax.plot(time, wrist_velocity, color="#2196F3", linewidth=0.8, alpha=0.8,
            label="Wrist velocity")

    # Color map for shot types
    type_colors = {
        "forehand": "#4CAF50",
        "backhand": "#FF9800",
        "serve": "#F44336",
        "volley": "#9C27B0",
        "overhead": "#E91E63",
        None: "#90CAF9",
    }

    # Draw shot regions
    for i, shot in enumerate(shots):
        t_start = shot.start_frame / fps
        t_end = shot.end_frame / fps
        t_peak = shot.peak_frame / fps

        shot_type = shot_types[i] if shot_types else None
        color = type_colors.get(shot_type, "#90CAF9")

        ax.axvspan(t_start, t_end, alpha=0.2, color=color)
        ax.axvline(t_peak, color=color, linestyle="--", alpha=0.5, linewidth=0.8)

        # Label
        label = shot_type or f"Shot {i + 1}"
        ax.text(
            t_peak, wrist_velocity[shot.peak_frame] * 1.05,
            label, ha="center", va="bottom", fontsize=7,
            color=color, fontweight="bold",
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Wrist Velocity")
    ax.set_title(f"Shot Detection Timeline — {len(shots)} shots detected")
    ax.legend(loc="upper right")
    ax.set_xlim(0, time[-1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Shot timeline saved to {output_path}")
